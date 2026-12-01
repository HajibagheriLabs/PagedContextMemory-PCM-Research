"""Code documents (specification, section 5.3): a repository's files in dependency order, each behind a file header,
cut on file boundaries to a target length.

- Module names follow Python's rule: a file's module is its path from the highest directory that is not a package
  (a package is a directory holding an __init__.py), e.g. lib/sqlalchemy/orm/session.py -> sqlalchemy.orm.session.
- Imports (every `import` and `from ... import` statement, relative ones resolved against the importing module) are
  mapped to the repository's own files; an import of a name inside a module counts as an import of that module.
  A module name held by several files resolves to the one whose directory shares the longest prefix with the importer
  (then the smaller path).
- Dependency order: topological over the import graph, dependencies first, ties by path. A cycle is broken by
  releasing the remaining file with the fewest unreleased dependencies (then the smaller path).
- A document is a run of that order starting at a seeded file: files are added in order while the total stays under
  the upper bound; a file that would pass it is skipped, and the run stops once the total reaches the lower bound
  (so the cut is always on a file boundary, and the files keep their relative order).
- Every file is preceded by the header line `# ==== file: <path> ====`; files are separated by one blank line.

The per-repository order and per-file token counts are computed once and cached under data/code/cache/.
"""
from __future__ import annotations

import ast
import heapq
import json
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from pcm.runlog import atomic_write_json


@dataclass
class RepoFile:
    path: str
    text: str
    module: str
    tokens: int = 0                      # tokens of the file's block (header line + text + separator)
    deps: set[str] = field(default_factory=set)


# ---------------------------------------------------------------- modules and imports
def package_dirs(paths: list[str]) -> set[str]:
    """Directories that hold an __init__.py."""
    return {str(PurePosixPath(p).parent) for p in paths if PurePosixPath(p).name == "__init__.py"}


def module_name(path: str, packages: set[str]) -> str:
    p = PurePosixPath(path)
    parts = [] if p.name == "__init__.py" else [p.stem]
    d = p.parent
    while str(d) in packages and str(d) != ".":
        parts.insert(0, d.name)
        d = d.parent
    if not parts:  # an __init__.py whose directory is not inside a package chain (cannot happen) or a top-level one
        parts = [p.parent.name or p.stem]
    return ".".join(parts)


def _imported_modules(tree: ast.AST, module: str, is_package: bool) -> list[str]:
    """Dotted module names a file imports (candidates; resolution to files happens later)."""
    out = []
    pkg = module if is_package else module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.split(".") if pkg else []
                up = node.level - 1
                if up > len(base):
                    continue
                base = base[: len(base) - up] if up else base
                root = ".".join(base + ([node.module] if node.module else []))
            else:
                root = node.module or ""
            if not root:
                continue
            out.append(root)
            out.extend(f"{root}.{a.name}" for a in node.names if a.name != "*")
    return out


def resolve(candidate: str, importer: str, by_module: dict[str, list[str]]) -> str | None:
    """The file a dotted name refers to: the longest prefix of it that is a module of the repository."""
    parts = candidate.split(".")
    for k in range(len(parts), 0, -1):
        files = by_module.get(".".join(parts[:k]))
        if files:
            if len(files) == 1:
                return files[0]
            imp_dir = PurePosixPath(importer).parent.parts
            def score(f):
                d = PurePosixPath(f).parent.parts
                common = 0
                for a, b in zip(imp_dir, d):
                    if a != b:
                        break
                    common += 1
                return (-common, f)
            return min(files, key=score)
    return None


def import_graph(files: dict[str, str]) -> tuple[dict[str, str], dict[str, set[str]]]:
    """(module of every file, files each file imports) for files {path: text}."""
    packages = package_dirs(list(files))
    modules = {p: module_name(p, packages) for p in files}
    by_module: dict[str, list[str]] = {}
    for p, m in modules.items():
        by_module.setdefault(m, []).append(p)
    for v in by_module.values():
        v.sort()
    deps: dict[str, set[str]] = {}
    for p, text in files.items():
        tree = ast.parse(text)
        is_pkg = PurePosixPath(p).name == "__init__.py"
        found = set()
        for cand in _imported_modules(tree, modules[p], is_pkg):
            f = resolve(cand, p, by_module)
            if f is not None and f != p:
                found.add(f)
        deps[p] = found
    return modules, deps


def dependency_order(deps: dict[str, set[str]]) -> list[str]:
    """Topological order, dependencies first, ties by path; cycles broken at the file with the fewest unreleased
    dependencies (then the smaller path)."""
    remaining = {p: len(d) for p, d in deps.items()}
    users: dict[str, list[str]] = {p: [] for p in deps}
    for p, d in deps.items():
        for q in d:
            users[q].append(p)
    heap = [(n, p) for p, n in remaining.items()]
    heapq.heapify(heap)
    done: set[str] = set()
    order: list[str] = []
    while heap:
        n, p = heapq.heappop(heap)
        if p in done or n != remaining[p]:
            continue  # released already, or a stale entry
        done.add(p)
        order.append(p)
        for u in users[p]:
            if u not in done:
                remaining[u] -= 1
                heapq.heappush(heap, (remaining[u], u))
    return order


# ---------------------------------------------------------------- blocks and documents
def file_block(path: str, text: str, header: str) -> str:
    """A file as it stands in a document: header line, the text (ending with a newline), one blank line."""
    body = text if text.endswith("\n") else text + "\n"
    return header.format(path=path) + "\n" + body + "\n"


class Repo:
    """The usable .py files of one pinned archive, in dependency order, with the token count of each file's block."""

    def __init__(self, archive: Path, tokenizer, header: str, cache_dir: Path, name: str = "", commit: str = ""):
        from pcm.tasks.code.repos import iter_python_files
        from pcm.tasks.common import tokenizer_tag

        self.archive = Path(archive)
        self.header, self.name, self.commit = header, name, commit
        # every file ends with a newline, so that a line inserted after the last statement starts a line of its own
        cache = Path(cache_dir) / f"{self.archive.stem}.{tokenizer_tag(tokenizer)}.order.json"
        if cache.is_file():  # the usable files are known: read just those
            meta = json.loads(cache.read_text(encoding="utf-8"))
            texts = read_files(self.archive, meta["order"])
        else:
            texts = {p: (t if t.endswith("\n") else t + "\n") for p, t, s in iter_python_files(self.archive) if s == "ok"}
            modules, deps = import_graph(texts)
            order = dependency_order(deps)
            blocks = [file_block(p, texts[p], header) for p in order]
            counts = []
            for i in range(0, len(blocks), 256):
                counts.extend(len(x) for x in tokenizer(blocks[i:i + 256], add_special_tokens=False)["input_ids"])
            meta = {"archive": self.archive.name, "header": header, "order": order, "tokens": counts,
                    "modules": [modules[p] for p in order], "deps": [sorted(deps[p]) for p in order]}
            atomic_write_json(cache, meta)
        if meta["header"] != header:
            raise ValueError(f"{cache} was built with another file header")
        self.order = meta["order"]
        self.files = [RepoFile(p, texts[p], m, n, set(d))
                      for p, m, n, d in zip(meta["order"], meta["modules"], meta["tokens"], meta["deps"])]
        self.by_path = {f.path: f for f in self.files}
        names: dict[str, int] = {}
        for f in self.files:
            names[f.module] = names.get(f.module, 0) + 1
        self.unique_module = {f.path: names[f.module] == 1 for f in self.files}

    @property
    def total_tokens(self) -> int:
        return sum(f.tokens for f in self.files)

    def fill(self, start: int, lo: int, hi: int) -> list[int] | None:
        """Indices of the files of a run from `start`: add while the total stays <= hi, skip a file that would pass
        it, stop when the total reaches lo. None if the end of the order comes first."""
        total, out = 0, []
        for i in range(start, len(self.files)):
            n = self.files[i].tokens
            if total + n <= hi:
                out.append(i)
                total += n
                if total >= lo:
                    return out
        return None

    def latest_start(self, lo: int) -> int:
        """The last start index from which the rest of the order still holds at least `lo` tokens (-1 if none)."""
        tail = 0
        for i in range(len(self.files) - 1, -1, -1):
            tail += self.files[i].tokens
            if tail >= lo:
                return i
        return -1


def read_files(archive: Path, paths: list[str]) -> dict[str, str]:
    """Texts of the given repository paths, normalised as iter_python_files does, each ending with a newline."""
    import zipfile

    from pcm.tasks.code.repos import _top

    out = {}
    with zipfile.ZipFile(archive) as zf:
        top = _top(zf)
        for p in paths:
            t = zf.read(top + p).decode("utf-8").removeprefix("﻿").replace("\r\n", "\n").replace("\r", "\n")
            out[p] = t if t.endswith("\n") else t + "\n"
    return out


def assemble(files: list[tuple[str, str]], header: str) -> tuple[str, list[dict]]:
    """Document text and the character region of every file: {path, start (header line), text_start, end}."""
    parts, regions, pos = [], [], 0
    for path, text in files:
        block = file_block(path, text, header)
        head = len(header.format(path=path)) + 1
        regions.append({"path": path, "start": pos, "text_start": pos + head, "end": pos + len(block) - 1})
        parts.append(block)
        pos += len(block)
    return "".join(parts), regions


def cache_dir_for(cfg: dict) -> Path:
    from pcm.tasks.common import repo_path

    return repo_path(cfg["documents"]["data_dir"]) / "cache"


def cpu_count() -> int:
    return max(1, (os.cpu_count() or 2) - 1)
