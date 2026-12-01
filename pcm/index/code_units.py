"""Code-aware index units, pages, headers and gap markers; identifier-split BM25 terms (specification, section 5.3).

Files. A code document is split into files by its file header lines: `# ==== file: <path> ====` (the own suite) or
`[start of <path>]` (LongCodeBench); a document without such lines is one file. Units never cross a file start.

Units. Within a file, from a boundary b the next boundary aims at b + unit (128 tokens):
- a line that starts a `def` or `class` within +-snap (32) tokens of the aim wins (the nearest; the earlier on a tie);
- else the line start nearest to the aim among those in (b, aim + snap] (the earlier on a tie);
- else no line starts in reach: the line is longer than unit + snap tokens and is split at the aim.
A rest of at most unit + snap tokens is the file's last unit; a last piece shorter than snap tokens joins the unit
before it. A boundary is a token that starts a line (the character before it is a newline). Every unit records its
file and its line range in that file (line 1 = the first line after the file's header line; 0 = the header line).

Pages. Up to `per_page` (4) consecutive units of one file, counted from the file's first unit.

Expansion. Kept units are merged into contiguous runs in document order. Every run is preceded by the header
`# file: <path> (lines a-b)` (its file and line range); runs that do not touch are separated by the gap marker
`# [...]` (on a line of its own). Header and marker tokens count against the budget (cost()).

BM25 terms. Identifiers are indexed whole and split (snake_case and camelCase parts), lower-cased: `getUserName`
gives getusername, get, user, name.
"""
from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

import numpy as np

FILE_HEADER = re.compile(r"^(?:# ==== file: (?P<a>.+) ====|\[start of (?P<b>.+)\])$", re.M)
DEF_LINE = re.compile(r"^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]", re.M)
HEADER = "# file: {path} (lines {a}-{b})\n"
GAP = "# [...]\n"


# ---------------------------------------------------------------- BM25 terms
_IDENT = re.compile(r"\w+")
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def split_identifier(word: str) -> list[str]:
    parts: list[str] = []
    for piece in word.split("_"):
        parts.extend(_PART.findall(piece))
    return [p.lower() for p in parts if p]


def code_terms(text: str) -> list[str]:
    out = []
    for m in _IDENT.finditer(text):
        w = m.group(0)
        out.append(w.lower())
        parts = split_identifier(w)
        if len(parts) > 1:
            out.extend(parts)
    return out


# ---------------------------------------------------------------- files and lines
def file_regions(text: str) -> list[tuple[str, int, int]]:
    """(path, first character of the header line, first character after the file) for every file; one region
    named "<document>" when the text has no header line."""
    marks = [(m.group("a") or m.group("b"), m.start()) for m in FILE_HEADER.finditer(text)]
    if not marks:
        return [("<document>", 0, len(text))]
    out = []
    if marks[0][1] > 0:
        out.append(("<preamble>", 0, marks[0][1]))
    for i, (path, start) in enumerate(marks):
        out.append((path, start, marks[i + 1][1] if i + 1 < len(marks) else len(text)))
    return out


def line_start_tokens(text: str, starts: np.ndarray) -> np.ndarray:
    """Tokens that start a line: token 0, and every token whose first character follows a newline."""
    s = np.asarray(starts, dtype=np.int64)
    prev = np.zeros(len(s), dtype=bool)
    idx = s > 0
    chars = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32) if text else np.zeros(0, dtype=np.uint32)
    prev[idx] = chars[s[idx] - 1] == ord("\n")
    prev[:1] = True
    return np.flatnonzero(prev)


def _tok_at(starts: np.ndarray, char: int) -> int:
    """The first token that starts at or after `char`."""
    return int(np.searchsorted(starts, char, side="left"))


def code_unit_bounds(n_tokens: int, line_starts: np.ndarray, def_starts: np.ndarray, file_starts: list[int],
                     unit: int = 128, snap: int = 32) -> np.ndarray:
    """Unit boundaries in tokens, [0, ..., n_tokens] (see the module text)."""
    if unit <= 2 * snap:
        raise ValueError("need unit > 2 x snap")
    ls = np.asarray(line_starts, dtype=np.int64)
    ds = np.asarray(def_starts, dtype=np.int64)
    fstarts = sorted(set(int(f) for f in file_starts if 0 <= f < n_tokens) | {0})
    ends = fstarts[1:] + [n_tokens]
    bounds: list[int] = []
    for fs, fe in zip(fstarts, ends):
        bounds.append(fs)
        b = fs
        while fe - b > unit + snap:
            aim = b + unit
            cand = ds[np.searchsorted(ds, aim - snap, "left"): np.searchsorted(ds, aim + snap, "right")]
            cand = cand[(cand > b) & (cand < fe)]
            if not cand.size:
                cand = ls[np.searchsorted(ls, b, "right"): np.searchsorted(ls, aim + snap, "right")]
                cand = cand[cand < fe]
            e = int(cand[np.argmin(np.abs(cand - aim))]) if cand.size else aim
            bounds.append(e)
            b = e
        if len(bounds) > 1 and bounds[-1] != fs and fe - bounds[-1] < snap:
            bounds.pop()  # a last piece shorter than snap joins the unit before it
    bounds.append(n_tokens)
    return np.asarray(bounds, dtype=np.int64)


@dataclass
class CodeUnits:
    """A tokenized code document, its units, the file and line range of every unit, and its pages."""

    ids: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    bounds: np.ndarray
    unit_file: np.ndarray           # file index of every unit
    unit_lines: np.ndarray          # [n_units, 2]: first and last line of every unit in its file
    files: list[tuple[str, int, int]]   # (path, header char, end char)
    page_of: np.ndarray = field(default=None)  # page index of every unit

    @property
    def n_units(self) -> int:
        return len(self.bounds) - 1

    @property
    def n_tokens(self) -> int:
        return int(self.bounds[-1])

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self.bounds)

    @property
    def n_pages(self) -> int:
        return int(self.page_of.max()) + 1 if self.n_units else 0

    def char_span(self, i: int) -> tuple[int, int]:
        return int(self.starts[self.bounds[i]]), int(self.ends[self.bounds[i + 1] - 1])

    def texts(self, context: str) -> list[str]:
        return [context[a:b] for a, b in (self.char_span(i) for i in range(self.n_units))]

    def units_of_page(self, p: int) -> np.ndarray:
        return np.flatnonzero(self.page_of == p)


def code_pages(unit_file: np.ndarray, per_page: int) -> np.ndarray:
    """Page of every unit: runs of `per_page` units counted from each file's first unit."""
    out = np.zeros(len(unit_file), dtype=np.int64)
    page, k, prev = -1, 0, None
    for i, f in enumerate(unit_file):
        if f != prev or k == per_page:
            page += 1
            k = 0
        out[i] = page
        k += 1
        prev = f
    return out


def cut_code(tokenizer, context: str, unit: int = 128, snap: int = 32, per_page: int = 4) -> CodeUnits:
    from pcm.tasks.common import tokenize_with_offsets

    ids, starts, ends = tokenize_with_offsets(tokenizer, context)
    starts_a, ends_a = np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64)
    n = len(ids)
    files = file_regions(context)
    file_tok = [_tok_at(starts_a, a) for _, a, _ in files]
    ls = line_start_tokens(context, starts_a)
    ds = np.asarray(sorted({_tok_at(starts_a, m.start()) for m in DEF_LINE.finditer(context)}), dtype=np.int64)
    ds = ds[np.isin(ds, ls)]
    bounds = code_unit_bounds(n, ls, ds, file_tok, unit, snap)
    # file and line range of every unit
    nl = np.flatnonzero(np.frombuffer(context.encode("utf-32-le"), dtype=np.uint32) == ord("\n")) if context else np.zeros(0, np.int64)
    head_nl = [int(nl[np.searchsorted(nl, a)]) if np.searchsorted(nl, a) < len(nl) else len(context) for _, a, _ in files]
    file_char = np.asarray([a for _, a, _ in files], dtype=np.int64)
    n_units = len(bounds) - 1
    unit_file = np.zeros(n_units, dtype=np.int64)
    unit_lines = np.zeros((n_units, 2), dtype=np.int64)
    for i in range(n_units):
        c0 = int(starts_a[bounds[i]])
        c1 = int(ends_a[bounds[i + 1] - 1]) - 1
        f = int(np.searchsorted(file_char, c0, side="right") - 1) if len(file_char) else 0
        f = max(f, 0)
        unit_file[i] = f
        h = head_nl[f]  # the newline that ends the file's header line: line 1 starts after it
        has_header = files[f][0] not in ("<document>", "<preamble>")

        def line_of(c: int) -> int:
            if not has_header:
                return int(np.searchsorted(nl, c, side="left") - np.searchsorted(nl, file_char[f], side="left")) + 1
            if c <= h:
                return 0
            return int(np.searchsorted(nl, c, side="left") - np.searchsorted(nl, h, side="left"))

        unit_lines[i] = (line_of(c0), line_of(max(c0, c1)))
    cu = CodeUnits(np.asarray(ids, dtype=np.int32), starts_a, ends_a, bounds, unit_file, unit_lines, files)
    cu.page_of = code_pages(unit_file, per_page)
    return cu


# ---------------------------------------------------------------- runs, cost, expansion
def runs_of(units: np.ndarray | list[int], cu: CodeUnits) -> list[tuple[int, int]]:
    """Kept units as runs (first unit, last unit) of consecutive units in document order."""
    out: list[list[int]] = []
    for u in sorted(set(int(x) for x in units)):
        if out and u == out[-1][1] + 1:
            out[-1][1] = u
        else:
            out.append([u, u])
    return [(a, b) for a, b in out]


class Expander:
    """Token ids of headers and gap markers (cached), the cost of a set of kept units, and the expansion."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self._cache: dict[str, list[int]] = {}

    def ids(self, text: str) -> list[int]:
        if text not in self._cache:
            self._cache[text] = self.tok(text, add_special_tokens=False)["input_ids"]
        return self._cache[text]

    def header(self, cu: CodeUnits, a: int, b: int) -> str:
        f = int(cu.unit_file[a])
        last = b if int(cu.unit_file[b]) == f else int(np.flatnonzero(cu.unit_file[a:b + 1] == f)[-1]) + a
        return HEADER.format(path=cu.files[f][0], a=int(cu.unit_lines[a, 0]), b=int(cu.unit_lines[last, 1]))

    def gap(self, cu: CodeUnits, context: str, prev_last_unit: int) -> str:
        end_char = int(cu.ends[cu.bounds[prev_last_unit + 1] - 1])
        return GAP if context[end_char - 1: end_char] == "\n" else "\n" + GAP

    def pieces(self, units, cu: CodeUnits, context: str) -> list[tuple[str, object]]:
        """[("text", str) for headers and markers, ("span", (a, b)) for token ranges], in order."""
        out: list[tuple[str, object]] = []
        prev = None
        for a, b in runs_of(units, cu):
            if prev is not None:
                out.append(("text", self.gap(cu, context, prev)))
            out.append(("text", self.header(cu, a, b)))
            out.append(("span", (int(cu.bounds[a]), int(cu.bounds[b + 1]))))
            prev = b
        return out

    def cost(self, units, cu: CodeUnits, context: str) -> int:
        """Tokens of the expansion: kept units, headers and gap markers."""
        total = 0
        for kind, v in self.pieces(units, cu, context):
            total += len(self.ids(v)) if kind == "text" else v[1] - v[0]
        return total

    def expand(self, units, cu: CodeUnits, context: str) -> tuple[np.ndarray, int, list[list[int]], int]:
        """(token ids, number of gap markers, token spans kept, tokens of headers and markers)."""
        parts, spans, gaps, extra = [], [], 0, 0
        for kind, v in self.pieces(units, cu, context):
            if kind == "text":
                ids = self.ids(v)
                parts.append(np.asarray(ids, dtype=np.int64))
                extra += len(ids)
                gaps += v.endswith(GAP) and v.strip() == GAP.strip()
            else:
                parts.append(cu.ids[v[0]:v[1]].astype(np.int64))
                spans.append([v[0], v[1]])
        ids = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        return ids, int(gaps), spans, extra


def fill_pages_tokens(page_rank, units_of_page, budget: int, cost, start_units=()) -> tuple[list[int], list[int]]:
    """Pages in rank order added to `start_units` while cost(kept units) stays within the budget; the first page that
    does not fit ends the fill (Phase A's prefix rule). units_of_page(p) gives a page's units. Returns (kept units
    sorted, pages added)."""
    kept = set(int(u) for u in start_units)
    added = []
    for p in page_rank:
        new = [int(u) for u in units_of_page(int(p)) if int(u) not in kept]
        if new:
            if cost(sorted(kept | set(new))) > budget:
                break
            kept.update(new)
        added.append(int(p))
    return sorted(kept), added


def page_rank_of(unit_order: np.ndarray, page_of: np.ndarray) -> np.ndarray:
    """Pages ranked by their best unit."""
    pages = np.asarray(page_of)[np.asarray(unit_order, dtype=np.int64)]
    _, first = np.unique(pages, return_index=True)
    return pages[np.sort(first)]
