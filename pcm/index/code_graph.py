"""Code structure graph over index units (specification, section 5.3). Built and cached at ingest; no method uses it
before D7.

Per file (Python's `ast` on the text after the file's header line; files that do not parse are left out and counted):

- definitions: module-level functions and classes, functions defined in module-level classes, and the names bound by
  module-level and class-level assignments; each at the unit holding its first line;
- uses: names read (ast.Name in load context), attribute names (ast.Attribute), so call targets are included; each
  at the unit holding it.

An identifier I gives edges from every unit that uses it to every unit that defines it (no self-loops) when I is
defined in at most `max_defs` (3) places, is not a builtin, and occurs (used or defined) in at most `max_share`
(5%) of the units. IDF of I = log(units / units holding I).

Traversals (for D7):
- def_hops: from the top seed units (8), follow identifiers used in the selected units and defined outside them,
  h in {1, 2, 3} hops; at each hop the identifiers are taken in the order (named in the question first, then IDF),
  and their definition units are added in that order. The ranking is the seeds, the added units, then every other
  unit in base order.
- callers: units that use an identifier named in the question (def -> use).
- ppr_scores: personalised PageRank over the edges (both directions, weight IDF), from the seeds; fused with the
  base ranking by RRF, as in Phase A (pcm/index/graph.py).
"""
from __future__ import annotations

import ast
import builtins
import math
import re
from dataclasses import dataclass

import numpy as np

BUILTINS = set(dir(builtins))
CACHE_NAME = "code-d3-s5"     # graph files: <index cache>/graph/<name>/<hh>/<doc hash>.npz


@dataclass
class CodeGraph:
    n_units: int
    idents: list[str]                 # identifiers that pass the edge rule
    idf: np.ndarray                   # per identifier
    def_ptr: np.ndarray               # CSR identifier -> definition units
    def_units: np.ndarray
    use_ptr: np.ndarray               # CSR unit -> identifiers used there (qualifying identifiers only)
    use_idents: np.ndarray
    rows: np.ndarray                  # edges use-unit -> def-unit
    cols: np.ndarray
    edge_ident: np.ndarray
    stats: dict

    def defs_of(self, i: int) -> np.ndarray:
        return self.def_units[self.def_ptr[i]:self.def_ptr[i + 1]]

    def uses_in(self, u: int) -> np.ndarray:
        return self.use_idents[self.use_ptr[u]:self.use_ptr[u + 1]]

    def ident_index(self) -> dict[str, int]:
        return {w: i for i, w in enumerate(self.idents)}

    def pack(self) -> dict:
        return {"n_units": np.asarray([self.n_units]), "idents": np.asarray(self.idents, dtype=str), "idf": self.idf,
                "def_ptr": self.def_ptr, "def_units": self.def_units, "use_ptr": self.use_ptr, "use_idents": self.use_idents,
                "rows": self.rows, "cols": self.cols, "edge_ident": self.edge_ident,
                "stats": np.asarray([self.stats[k] for k in STAT_KEYS], dtype=np.int64)}

    @classmethod
    def unpack(cls, z: dict) -> "CodeGraph":
        return cls(int(z["n_units"][0]), [str(x) for x in z["idents"]], z["idf"], z["def_ptr"], z["def_units"], z["use_ptr"],
                   z["use_idents"], z["rows"], z["cols"], z["edge_ident"], dict(zip(STAT_KEYS, (int(x) for x in z["stats"]))))


STAT_KEYS = ("files", "files_unparsed", "definitions", "uses", "identifiers_defined", "identifiers_kept", "edges")


def _positions(cu, context: str):
    """Map (file index, 1-based line, character column) in a file's text to a unit index."""
    starts = cu.starts
    bounds = cu.bounds
    unit_of_token = np.repeat(np.arange(cu.n_units), np.diff(bounds))

    def unit_at(char: int) -> int:
        t = min(int(np.searchsorted(starts, char, side="right")) - 1, len(unit_of_token) - 1)
        return int(unit_of_token[max(t, 0)])
    return unit_at


def build(cu, context: str, max_defs: int = 3, max_share: float = 0.05) -> CodeGraph:
    unit_at = _positions(cu, context)
    defs: dict[str, set[int]] = {}
    def_sites: dict[str, int] = {}
    uses: dict[str, set[int]] = {}
    use_pairs: list[tuple[int, str]] = []
    n_files = n_bad = n_defs = n_uses = 0
    for path, a, end in cu.files:
        if path in ("<preamble>",):
            continue
        if path != "<document>":
            nl = context.find("\n", a, end)
            if nl < 0:
                continue
            base = nl + 1
        else:
            base = a
        text = context[base:end]
        if path not in ("<document>",) and not path.endswith(".py"):
            continue
        n_files += 1
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            n_bad += 1
            continue
        line_start = [0]
        for m in re.finditer("\n", text):
            line_start.append(m.end())

        def at(lineno: int, col: int = 0) -> int:
            ln = min(lineno - 1, len(line_start) - 1)
            line = text[line_start[ln]: line_start[ln + 1] if ln + 1 < len(line_start) else len(text)]
            c = len(line.encode("utf-8")[:col].decode("utf-8", "replace"))
            return unit_at(base + line_start[ln] + c)

        def add_def(name: str, node):
            nonlocal n_defs
            u = at(node.lineno, getattr(node, "col_offset", 0))
            defs.setdefault(name, set()).add(u)
            def_sites[name] = def_sites.get(name, 0) + 1
            n_defs += 1

        def assigned(node):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        yield n

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                add_def(node.name, node)
                if isinstance(node, ast.ClassDef):
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            add_def(sub.name, sub)
                        elif isinstance(sub, (ast.Assign, ast.AnnAssign)):
                            for n in assigned(sub):
                                add_def(n.id, n)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for n in assigned(node):
                    add_def(n.id, n)
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                name, u = n.id, at(n.lineno, n.col_offset)
            elif isinstance(n, ast.Attribute):
                name, u = n.attr, at(n.end_lineno, max(0, n.end_col_offset - len(n.attr.encode("utf-8"))))
            else:
                continue
            uses.setdefault(name, set()).add(u)
            use_pairs.append((u, name))
            n_uses += 1
    n_units = cu.n_units
    kept = []
    for name, d in defs.items():
        holding = len(d | uses.get(name, set()))
        if def_sites[name] <= max_defs and name not in BUILTINS and holding <= max_share * n_units:
            kept.append(name)
    kept.sort()
    index = {w: i for i, w in enumerate(kept)}
    idf = np.asarray([math.log(n_units / max(1, len(defs[w] | uses.get(w, set())))) for w in kept], dtype=np.float64)
    def_ptr = np.zeros(len(kept) + 1, dtype=np.int64)
    def_list = []
    for i, w in enumerate(kept):
        us = sorted(defs[w])
        def_list.extend(us)
        def_ptr[i + 1] = def_ptr[i] + len(us)
    per_unit: list[set[int]] = [set() for _ in range(n_units)]
    for u, name in use_pairs:
        i = index.get(name)
        if i is not None:
            per_unit[u].add(i)
    use_ptr = np.zeros(n_units + 1, dtype=np.int64)
    use_list = []
    for u in range(n_units):
        s = sorted(per_unit[u])
        use_list.extend(s)
        use_ptr[u + 1] = use_ptr[u] + len(s)
    rows, cols, eid = [], [], []
    for u in range(n_units):
        for i in sorted(per_unit[u]):
            for d in def_list[def_ptr[i]:def_ptr[i + 1]]:
                if d != u:
                    rows.append(u)
                    cols.append(d)
                    eid.append(i)
    stats = {"files": n_files, "files_unparsed": n_bad, "definitions": n_defs, "uses": n_uses,
             "identifiers_defined": len(defs), "identifiers_kept": len(kept), "edges": len(rows)}
    return CodeGraph(n_units, kept, idf, def_ptr, np.asarray(def_list, dtype=np.int64), use_ptr,
                     np.asarray(use_list, dtype=np.int64), np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64),
                     np.asarray(eid, dtype=np.int64), stats)


def question_identifiers(question: str, g: CodeGraph) -> list[int]:
    idx = g.ident_index()
    return sorted({idx[w] for w in re.findall(r"\w+", question) if w in idx})


def def_hops(base_order: np.ndarray, g: CodeGraph, q_idents, hops: int, seeds: int = 8) -> tuple[np.ndarray, list[int]]:
    """Ranking after h definition hops (see the module text). Returns (ranking, units added per hop)."""
    base_order = np.asarray(base_order, dtype=np.int64)
    chosen = [int(u) for u in base_order[:seeds]]
    inside = np.zeros(g.n_units, dtype=bool)
    inside[chosen] = True
    frontier = list(chosen)
    q = set(int(i) for i in q_idents)
    added = []
    for _ in range(int(hops)):
        idents = set()
        for u in frontier:
            idents.update(int(i) for i in g.uses_in(u))
        ranked = sorted(idents, key=lambda i: (i not in q, -g.idf[i], i))
        new = []
        for i in ranked:
            for d in g.defs_of(i):
                d = int(d)
                if not inside[d]:
                    inside[d] = True
                    new.append(d)
        chosen.extend(new)
        frontier = new
        added.append(len(new))
    rest = base_order[~inside[base_order]]
    return np.concatenate([np.asarray(chosen, dtype=np.int64), rest]), added


def callers(g: CodeGraph, q_idents) -> list[int]:
    """Units that use an identifier named in the question, in document order."""
    q = set(int(i) for i in q_idents)
    return [u for u in range(g.n_units) if q & set(int(i) for i in g.uses_in(u))]


def transition(g: CodeGraph):
    """Row-stochastic transition matrix over the edges in both directions, weighted by the identifier's IDF."""
    from scipy.sparse import csr_matrix, diags

    w = g.idf[g.edge_ident] if len(g.edge_ident) else np.zeros(0)
    r = np.concatenate([g.rows, g.cols])
    c = np.concatenate([g.cols, g.rows])
    m = csr_matrix((np.concatenate([w, w]), (r, c)), shape=(g.n_units, g.n_units))
    s = np.asarray(m.sum(axis=1)).ravel()
    return (diags(np.where(s > 0, 1.0 / np.where(s > 0, s, 1.0), 0.0)) @ m).tocsr()


def ppr_scores(g: CodeGraph, seeds, restart: float = 0.5, iterations: int = 10) -> np.ndarray:
    from pcm.index.graph import ppr

    return ppr(transition(g), seeds, restart, iterations)


def load_or_build(cache, key: str, cu, context: str) -> tuple[CodeGraph, bool]:
    """The document's graph from the graph cache (pcm.index.graph.GraphCache), or built now and stored."""
    z = cache.load(CACHE_NAME, key)
    if z is not None:
        return CodeGraph.unpack(z), False
    g = build(cu, context)
    cache.save(CACHE_NAME, key, g.pack())
    return g, True


VARIANTS = ('none', 'def1', 'def2', 'def3', 'callers', 'ppr-code')


def rerank(variant, base, fused, graph, question, k=60):
    """D-076. Only query and document features may affect ranking."""
    from pcm.index import select as S

    if variant == 'none':
        return base
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant == 'ppr-code':
        scores = ppr_scores(graph, base[:8], restart=.5, iterations=10)
        return S.order_by_score(S.rrf([fused, scores], k))
    named = question_identifiers(question, graph)
    if variant == 'callers':
        return np.asarray(list(dict.fromkeys([*base[:8], *callers(graph, named), *base[8:]])), dtype=np.int64)
    return def_hops(base, graph, named, hops=int(variant[-1]), seeds=8)[0]
