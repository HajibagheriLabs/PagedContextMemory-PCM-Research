"""Injections of the own code tasks CR1-CR4 (specification, section 6.2).

Every injection is a set of line edits on the files of one document, chosen with a seeded generator:

- CR1 lookup: the literal default of one parameter of an existing function becomes a fresh 5-7 digit integer.
- CR2 chain: k new functions in k different files; each returns the next one's value plus a constant, the last one
  a constant; the caller's file gets the import line of the next function.
- CR3 callers: one new helper, and a call to it as the first statement (after the docstring) of k existing
  functions in k other files, each with the helper's import line.
- CR4 count: a marker comment directly above n existing (undecorated) functions.

Edits never touch the same function twice in one document (CR1, CR3 and CR4 use disjoint functions). Fresh names are
made of invented syllables that occur nowhere in the document; fresh integers occur nowhere in it. New definitions go
between two top-level statements; import lines go after the file's leading imports (or after its docstring and
`from __future__` lines). ast gives columns in UTF-8 bytes; they are converted to characters here.
"""
from __future__ import annotations

import ast
import builtins
import re
from dataclasses import dataclass, field

import numpy as np

ONSETS = ["b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "z", "br", "cr", "dr",
          "fr", "gr", "pr", "tr", "bl", "cl", "fl", "gl", "pl", "sl", "st", "sp", "sk", "th", "sh", "ch"]
VOWELS = ["a", "e", "i", "o", "u", "ai", "ea", "io", "ou", "au"]
CODAS = ["", "", "", "n", "r", "l", "s", "x", "m", "nd", "rt", "st"]
CHAIN_VERBS = ["compute", "resolve", "derive", "lookup", "calc", "fetch", "load", "get"]
HELPER_VERBS = ["record", "notify", "track", "register", "emit", "audit", "log"]
BUILTINS = set(dir(builtins))
# Words a CR3 answer may contain as prose; a caller is never named like one (pcm.tasks.code.questions.predicted_names).
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "call", "called", "calls", "calling", "code", "defined", "does",
    "file", "files", "following", "for", "from", "function", "functions", "in", "is", "it", "its", "method", "methods",
    "name", "named", "names", "none", "not", "of", "on", "only", "or", "that", "the", "these", "this", "those", "to",
    "which", "with", "answer", "both", "each", "also", "here", "there", "they", "them", "then", "than", "into",
}


@dataclass
class Edit:
    path: str
    kind: str          # "insert": text (whole lines) before line `line`; "replace": columns col0..col1 of line `line`
    line: int          # 0-based
    text: str
    order: int = 5     # among insertions before the same line: ascending (larger = closer to the line)
    col0: int = 0
    col1: int = 0


def apply_edits(text: str, edits: list[Edit]) -> str:
    lines = text.split("\n")
    for e in sorted((e for e in edits if e.kind == "replace"), key=lambda e: (e.line, e.col0), reverse=True):
        s = lines[e.line]
        lines[e.line] = s[:e.col0] + e.text + s[e.col1:]
    groups: dict[int, list[Edit]] = {}
    for e in edits:
        if e.kind == "insert":
            groups.setdefault(e.line, []).append(e)
    for line in sorted(groups, reverse=True):
        block = "".join(e.text for e in sorted(groups[line], key=lambda e: e.order))
        if not block.endswith("\n"):
            raise ValueError("an inserted block must end with a newline")
        lines[line:line] = block[:-1].split("\n")
    return "\n".join(lines)


def char_col(line: str, byte_col: int) -> int:
    return len(line.encode("utf-8")[:byte_col].decode("utf-8", "replace"))


# ---------------------------------------------------------------- per-file analysis
@dataclass
class Func:
    path: str
    name: str
    qualname: str
    kind: str                   # "function" or "method"
    line: int                   # 0-based line of the `def` keyword
    indent: str                 # leading whitespace of the def line
    decorated: bool
    body_line: int | None       # 0-based line before which a first statement can go (after the docstring); None: one-liner
    body_indent: str
    defaults: list = field(default_factory=list)   # (param, line, col0, col1) of literal defaults


@dataclass
class FileInfo:
    path: str
    text: str
    lines: list[str]
    line_start: list[int]       # character offset of every line in the file text
    funcs: list[Func]
    boundaries: list[int]       # 0-based lines before which a new top-level statement can go
    import_line: int            # 0-based line before which an import line can go


def _literal(node) -> bool:
    if not isinstance(node, ast.Constant):
        return False
    v = node.value
    if isinstance(v, str):
        return "\n" not in v and len(v) <= 40
    return v is None or isinstance(v, (bool, int, float))


def analyse(path: str, text: str) -> FileInfo:
    tree = ast.parse(text)
    lines = text.split("\n")
    starts, pos = [], 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    funcs: list[Func] = []

    def add(node, cls: str | None):
        indent = re.match(r"\s*", lines[node.lineno - 1]).group(0)
        body = node.body
        first = 1 if (body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant)
                      and isinstance(body[0].value.value, str)) else 0
        if body[0].lineno == node.lineno:          # body on the def line: no room for a new first statement
            body_line, body_indent = None, ""
        elif first < len(body):
            nxt = body[first]
            start = min([d.lineno for d in getattr(nxt, "decorator_list", [])] + [nxt.lineno]) - 1
            if lines[start][: nxt.col_offset].strip():   # the statement shares its line with something else
                body_line, body_indent = None, ""
            else:
                body_line, body_indent = start, re.match(r"\s*", lines[start]).group(0)
        else:                                       # docstring only: after it, with its indentation
            body_line = body[0].end_lineno
            body_indent = re.match(r"\s*", lines[body[0].lineno - 1]).group(0)
            if body_line >= len(lines):
                body_line = None
        defaults = []
        a = node.args
        pos_args = a.posonlyargs + a.args
        for arg, d in zip(pos_args[len(pos_args) - len(a.defaults):], a.defaults):
            if _literal(d) and d.lineno == d.end_lineno:
                defaults.append((arg.arg, d.lineno - 1, d.col_offset, d.end_col_offset))
        for arg, d in zip(a.kwonlyargs, a.kw_defaults):
            if d is not None and _literal(d) and d.lineno == d.end_lineno:
                defaults.append((arg.arg, d.lineno - 1, d.col_offset, d.end_col_offset))
        defaults = [(p, ln, char_col(lines[ln], c0), char_col(lines[ln], c1)) for p, ln, c0, c1 in defaults]
        funcs.append(Func(path, node.name, f"{cls}.{node.name}" if cls else node.name, "method" if cls else "function",
                          node.lineno - 1, indent, bool(node.decorator_list), body_line, body_indent, defaults))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node, None)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add(sub, node.name)

    body = tree.body
    first_line = lambda n: min([d.lineno for d in getattr(n, "decorator_list", [])] + [n.lineno]) - 1  # noqa: E731
    lead = 0  # statements that must stay first: the docstring and `from __future__` imports
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        lead = 1
    while lead < len(body) and isinstance(body[lead], ast.ImportFrom) and body[lead].module == "__future__":
        lead += 1
    boundaries = [0] if (body and lead == 0) else []
    for i in range(max(lead - 1, 0), len(body)):
        end = body[i].end_lineno  # 0-based index of the line after the statement
        if i + 1 < len(body) and first_line(body[i + 1]) < end:
            continue  # the next statement starts on the same line
        boundaries.append(min(end, len(lines) - 1))
    if not body:
        boundaries = [len(lines) - 1]
    # import point: after the last leading import (before the first def or class), else after docstring/__future__
    import_line = body[lead - 1].end_lineno if lead else 0
    for node in body[lead:]:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            break
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            import_line = node.end_lineno
    return FileInfo(path, text, lines, starts, funcs, sorted(set(boundaries)), import_line)


# ---------------------------------------------------------------- fresh names and values
def fresh_word(rng: np.random.Generator, taken: set[str], doc_lower: str) -> str:
    for _ in range(1000):
        w = "".join(ONSETS[rng.integers(len(ONSETS))] + VOWELS[rng.integers(len(VOWELS))] + CODAS[rng.integers(len(CODAS))]
                    for _ in range(int(rng.integers(2, 4))))
        if 5 <= len(w) <= 12 and w not in taken and w not in doc_lower:
            taken.add(w)
            return w
    raise RuntimeError("no fresh word found")


def whole_number(value: int) -> re.Pattern:
    return re.compile(rf"(?<![\w.]){value}(?!\w|\.\d)")


def fresh_int(rng: np.random.Generator, lo: int, hi: int, doc: str, taken: set[int]) -> int:
    for _ in range(1000):
        v = int(rng.integers(lo, hi + 1))
        if v not in taken and not whole_number(v).search(doc):
            taken.add(v)
            return v
    raise RuntimeError("no fresh integer found")


def word_count(text: str, word: str) -> int:
    return len(re.findall(rf"(?<![\w]){re.escape(word)}(?![\w])", text))


# ---------------------------------------------------------------- placement
class Doc:
    """The base document of one generation attempt: its files, their analysis and the depth of every line."""

    def __init__(self, files: list[tuple[str, str]], modules: dict[str, str], unique_module: dict[str, bool], header: str,
                 tokens: list[int] | None = None):
        from pcm.tasks.code.build import assemble

        self.files = files
        self.info = {p: analyse(p, t) for p, t in files}
        self.modules, self.unique_module = modules, unique_module
        self.text, regions = assemble(files, header)
        self.region = {r["path"]: r for r in regions}
        self.lower = self.text.lower()
        # Depth in tokens: tokens of each file's block (from the repository cache), spread over the block's characters.
        # Without them, depth falls back to characters.
        self.tok_before, self.tok_of, total = {}, {}, 0
        for (p, _), r, n in zip(files, regions, tokens or [None] * len(files)):
            self.tok_before[p], self.tok_of[p] = total, n
            total += n or 0
        self.n_tokens = total if tokens else None
        self.n_chars = len(self.text)
        self.def_names: dict[str, int] = {}
        for inf in self.info.values():
            for m in re.finditer(r"^[ \t]*(?:async[ \t]+)?def[ \t]+(\w+)", inf.text, re.M):
                self.def_names[m.group(1)] = self.def_names.get(m.group(1), 0) + 1

    def depth(self, path: str, line: int) -> float:
        inf = self.info[path]
        r = self.region[path]
        char = r["text_start"] + inf.line_start[min(line, len(inf.line_start) - 1)]
        if not self.n_tokens:
            return char / self.n_chars
        share = (char - r["start"]) / max(1, r["end"] + 1 - r["start"])
        return (self.tok_before[path] + share * self.tok_of[path]) / self.n_tokens

    @staticmethod
    def in_decile(depth: float, decile: int | None, margin: float) -> bool:
        if decile is None:
            return True
        return decile / 10 + margin <= depth <= (decile + 1) / 10 - margin


def choose(rng: np.random.Generator, items: list):
    if not items:
        return None
    return items[int(rng.integers(len(items)))]


def inject_cr1(doc: Doc, rng, decile, margin, digits, touched: set, taken_ints: set) -> dict | None:
    cands = []
    for p, inf in doc.info.items():
        quals: dict[str, int] = {}
        for f in inf.funcs:
            quals[f.qualname] = quals.get(f.qualname, 0) + 1
        for f in inf.funcs:
            if quals[f.qualname] != 1 or (p, f.line) in touched or not f.defaults:
                continue
            if f.name.startswith("__") and f.name.endswith("__") and f.name != "__init__":
                continue
            for d in f.defaults:
                if doc.in_decile(doc.depth(p, d[1]), decile, margin):
                    cands.append((f, d))
    pick = choose(rng, cands)
    if pick is None:
        return None
    f, (param, line, c0, c1) = pick
    nd = int(rng.integers(digits[0], digits[1] + 1))
    value = fresh_int(rng, 10 ** (nd - 1), 10 ** nd - 1, doc.text, taken_ints)
    touched.add((f.path, f.line))
    old = doc.info[f.path].lines[line][c0:c1]
    return {"edits": [Edit(f.path, "replace", line, str(value), col0=c0, col1=c1)],
            "params": {"path": f.path, "param": param, "kind": f.kind, "qualname": f.qualname, "value": value,
                       "replaced": old, "def_line": f.line, "value_line": line},
            "answers": [str(value)]}


def inject_cr2(doc: Doc, rng, decile, margin, k, last_range, step_range, words: set, taken_ints: set) -> dict | None:
    files = [p for p, inf in doc.info.items() if inf.boundaries]
    first = [(p, b) for p in files for b in doc.info[p].boundaries if doc.in_decile(doc.depth(p, b), decile, margin)]
    pick = choose(rng, first)
    if pick is None:
        return None
    others = [p for p in files if p != pick[0] and doc.unique_module.get(p)]
    if len(others) < k - 1:
        return None
    idx = rng.choice(len(others), size=k - 1, replace=False)
    hops = [pick] + [(others[i], choose(rng, doc.info[others[i]].boundaries)) for i in idx]
    names = [f"{CHAIN_VERBS[int(rng.integers(len(CHAIN_VERBS)))]}_{fresh_word(rng, words, doc.lower)}_{fresh_word(rng, words, doc.lower)}"
             for _ in range(k)]
    last = int(rng.integers(last_range[0], last_range[1] + 1))
    steps = [int(rng.integers(step_range[0], step_range[1] + 1)) for _ in range(k - 1)]
    answer = last + sum(steps)
    if answer in taken_ints or whole_number(answer).search(doc.text):
        return None
    taken_ints.add(answer)
    edits = []
    for i, ((p, b), name) in enumerate(zip(hops, names)):
        body = f"    return {names[i + 1]}() + {steps[i]}\n" if i < k - 1 else f"    return {last}\n"
        edits.append(Edit(p, "insert", b, f"\n\ndef {name}():\n{body}", order=5))
        if i < k - 1:
            q = hops[i + 1][0]
            edits.append(Edit(p, "insert", doc.info[p].import_line, f"from {doc.modules[q]} import {names[i + 1]}\n", order=0))
    return {"edits": edits, "params": {"k": k, "names": names, "files": [p for p, _ in hops], "steps": steps,
                                       "last": last, "path": hops[0][0], "name": names[0]},
            "answers": [str(answer)]}


def inject_cr3(doc: Doc, rng, decile, margin, k, words: set, touched: set) -> dict | None:
    hosts = [p for p, inf in doc.info.items() if inf.boundaries and doc.unique_module.get(p)]
    host = choose(rng, hosts)
    if host is None:
        return None

    def ok(f: Func) -> bool:
        return (f.body_line is not None and f.path != host and (f.path, f.line) not in touched
                and doc.def_names.get(f.name) == 1 and not f.name.startswith("__") and f.name not in BUILTINS
                and len(f.name) >= 4 and f.name.lower() not in STOP_WORDS)

    pool = [f for inf in doc.info.values() for f in inf.funcs if ok(f)]
    first = [f for f in pool if doc.in_decile(doc.depth(f.path, f.line), decile, margin)]
    f0 = choose(rng, first)
    if f0 is None:
        return None
    callers = [f0]
    rest = [f for f in pool if f.path != f0.path]
    order = rng.permutation(len(rest))
    used_files = {f0.path}
    for i in order:
        f = rest[int(i)]
        if f.path not in used_files:
            callers.append(f)
            used_files.add(f.path)
            if len(callers) == k:
                break
    if len(callers) < k:
        return None
    helper = f"{HELPER_VERBS[int(rng.integers(len(HELPER_VERBS)))]}_{fresh_word(rng, words, doc.lower)}_{fresh_word(rng, words, doc.lower)}"
    edits = [Edit(host, "insert", choose(rng, doc.info[host].boundaries), f"\n\ndef {helper}(*args, **kwargs):\n    return None\n", order=6)]
    for f in callers:
        touched.add((f.path, f.line))
        edits.append(Edit(f.path, "insert", f.body_line, f"{f.body_indent}{helper}()\n", order=7))
        edits.append(Edit(f.path, "insert", doc.info[f.path].import_line, f"from {doc.modules[host]} import {helper}\n", order=1))
    names = [f.name for f in callers]
    return {"edits": edits, "params": {"k": k, "name": helper, "path": host, "callers": names,
                                       "caller_files": [f.path for f in callers], "caller_lines": [f.line for f in callers]},
            "answers": sorted(names)}


def inject_cr4(doc: Doc, rng, n_range, words: set, touched: set) -> dict | None:
    pool = [f for inf in doc.info.values() for f in inf.funcs if not f.decorated and (f.path, f.line) not in touched]
    n = int(rng.integers(n_range[0], n_range[1] + 1))
    if len(pool) < n:
        return None
    marker = f"{fresh_word(rng, words, doc.lower)}-{fresh_word(rng, words, doc.lower)}"
    picks = [pool[int(i)] for i in rng.choice(len(pool), size=n, replace=False)]
    edits = []
    for f in picks:
        touched.add((f.path, f.line))
        edits.append(Edit(f.path, "insert", f.line, f"{f.indent}# {marker}\n", order=9))
    return {"edits": edits, "params": {"n": n, "marker": marker, "functions": [[f.path, f.qualname] for f in picks]},
            "answers": [str(n)]}
