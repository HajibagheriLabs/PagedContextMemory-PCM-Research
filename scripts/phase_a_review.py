"""Phase A review: accuracy against prompt length with all evidence present (finding F1).

Reproduces, from Phase A's raw rows, the table of finding F1 in section 1.2 of the
specification (version 2.0), as its Appendix D prescribes. Exploratory: it adds no claim to
Phase A's reports.

Rows used: status "ok", one (experiment, method, commit prefix) per label:

    E0_floor      native-1.7B                          db85c90  native
    E3o_oracle    m3-oracle-tight-1.7B                 ff31198  tight-oracle
    E3o_oracle    m3-oracle-1.7B                       ff31198  oracle-28K
    E2_dense      m1-yarn-1.7B                         ff31198  dense-yarn
    E6_kv         pcm-text                             40712b2  pcm-T-8K
    E4_pages      pcm-p512-b16384, pcm-p128-b16384     68fdc99  pcm-16K
    E3_retrieval  m2-hybrid-1.7B                       ff31198  hybrid-28K

Groups: S2 = synth:S2_multikey and synth:S2_multivalue, rows pooled; BABILong qa1-qa5 = the
unweighted mean of the five tasks' cells (accuracy, mean prompt tokens and complete-recall
share are each averaged over the five task cells; n is the sum).

Per cell (group, label, length): n, accuracy (mean score, in points), mean prompt_tokens, and
the share of rows with evidence_recall >= 0.999.

Slope: weighted least squares of accuracy on log2(mean prompt tokens) over the cells whose
complete-recall share is at least 0.99, leaving out dense YaRN; weights = n.

Output: results/PhaseA_review/summary.json (every cell) and tables.md.

Usage: python scripts/phase_a_review.py
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pcm.runlog import atomic_write_json, atomic_write_text  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS / "PhaseA_review"

SOURCES = [
    ("E0_floor", ("native-1.7B",), "db85c90", "native"),
    ("E3o_oracle", ("m3-oracle-tight-1.7B",), "ff31198", "tight-oracle"),
    ("E3o_oracle", ("m3-oracle-1.7B",), "ff31198", "oracle-28K"),
    ("E2_dense", ("m1-yarn-1.7B",), "ff31198", "dense-yarn"),
    ("E6_kv", ("pcm-text",), "40712b2", "pcm-T-8K"),
    ("E4_pages", ("pcm-p512-b16384", "pcm-p128-b16384"), "68fdc99", "pcm-16K"),
    ("E3_retrieval", ("m2-hybrid-1.7B",), "ff31198", "hybrid-28K"),
]
S2_TASKS = ("synth:S2_multikey", "synth:S2_multivalue")
BAB_TASKS = tuple(f"babilong:qa{i}" for i in range(1, 6))
LENGTH_ORDER = ["0k", "1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k", "256k"]
COMPLETE = 0.999
SLOPE_MIN_SHARE = 0.99


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def load_rows() -> dict[tuple[str, str, str], list[dict]]:
    """(label, task, length) -> rows."""
    cells: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for exp, methods, commit, label in SOURCES:
        path = RESULTS / exp / "runs.jsonl"
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("method") not in methods or r.get("status") != "ok":
                    continue
                if not str(r.get("git_commit", "")).startswith(commit):
                    continue
                if r["task"] not in S2_TASKS and r["task"] not in BAB_TASKS:
                    continue
                if r.get("score") is None:
                    continue
                cells[(label, r["task"], r["length"])].append(r)
    return cells


def stats(rows: list[dict]) -> dict:
    n = len(rows)
    rec = [r.get("evidence_recall") for r in rows]
    return {
        "n": n,
        "accuracy": 100.0 * sum(float(r["score"]) for r in rows) / n,
        "prompt_tokens": sum(float(r["prompt_tokens"]) for r in rows) / n,
        "complete_recall_share": sum(1 for v in rec if v is not None and v >= COMPLETE) / n,
    }


def group_cells(cells) -> list[dict]:
    out = []
    labels = [s[3] for s in SOURCES]
    lengths = sorted({k[2] for k in cells}, key=LENGTH_ORDER.index)
    for label in labels:
        for L in lengths:
            s2 = [r for t in S2_TASKS for r in cells.get((label, t, L), [])]
            if s2:
                st = stats(s2)
                st.update(group="S2", label=label, length=L,
                          per_task={t: stats(cells[(label, t, L)]) for t in S2_TASKS if cells.get((label, t, L))})
                out.append(st)
            per = {t: stats(cells[(label, t, L)]) for t in BAB_TASKS if cells.get((label, t, L))}
            if per:
                if len(per) != len(BAB_TASKS):
                    raise SystemExit(f"BABILong cell {label} {L} has {len(per)} of 5 tasks")
                m = lambda key: sum(p[key] for p in per.values()) / len(per)  # noqa: E731
                out.append({"group": "BABILong qa1-qa5", "label": label, "length": L,
                            "n": sum(p["n"] for p in per.values()), "accuracy": m("accuracy"),
                            "prompt_tokens": m("prompt_tokens"), "complete_recall_share": m("complete_recall_share"),
                            "per_task": per})
    return out


def wls_slope(points: list[tuple[float, float, float]]) -> dict:
    """Weighted least squares y = a + b x; points are (x, y, w)."""
    sw = sum(w for _, _, w in points)
    mx = sum(w * x for x, _, w in points) / sw
    my = sum(w * y for _, y, w in points) / sw
    sxx = sum(w * (x - mx) ** 2 for x, _, w in points)
    sxy = sum(w * (x - mx) * (y - my) for x, y, w in points)
    b = sxy / sxx
    return {"slope_points_per_doubling": b, "intercept": my - b * mx, "n_cells": len(points)}


def slopes(rows: list[dict]) -> dict:
    out = {}
    for g in ("BABILong qa1-qa5", "S2"):
        pts = [(math.log2(c["prompt_tokens"]), c["accuracy"], c["n"]) for c in rows
               if c["group"] == g and c["label"] != "dense-yarn" and c["complete_recall_share"] >= SLOPE_MIN_SHARE]
        used = [f'{c["label"]}@{c["length"]}' for c in rows
                if c["group"] == g and c["label"] != "dense-yarn" and c["complete_recall_share"] >= SLOPE_MIN_SHARE]
        res = wls_slope(pts)
        res["cells"] = used
        out[g] = res
    return out


def fmt_tables(rows: list[dict], sl: dict, commits: dict) -> str:
    lines = ["# Phase A review: accuracy against prompt length (finding F1)", "",
             "Exploratory. Written by `scripts/phase_a_review.py` from Phase A's raw rows; adds no claim to Phase A's reports.",
             "Accuracy in points; BABILong qa1-qa5 = unweighted mean of the five task cells (n is the sum); S2 = multi-key and",
             "multi-value rows pooled. `complete` = share of rows whose evidence recall is at least 0.999.", ""]
    for g in ("BABILong qa1-qa5", "S2"):
        lines += [f"## {g}", "", "| Label | Length | n | Accuracy | Mean prompt tokens | Complete recall |",
                  "|---|---|---|---|---|---|"]
        for c in rows:
            if c["group"] != g:
                continue
            lines.append(f'| {c["label"]} | {c["length"]} | {c["n"]} | {c["accuracy"]:.1f} | '
                         f'{c["prompt_tokens"]:,.0f} | {c["complete_recall_share"]:.3f} |')
        s = sl[g]
        lines += ["", f'Slope (weighted least squares on log2 of mean prompt tokens, cells with complete recall >= '
                      f'{SLOPE_MIN_SHARE}, dense YaRN left out, weights n): **{s["slope_points_per_doubling"]:.2f} points '
                      f'per doubling** over {s["n_cells"]} cells.', ""]
    lines += ["## Rows used", "", "| Label | Experiment | Methods | Commit prefix | Rows |", "|---|---|---|---|---|"]
    for exp, methods, commit, label in SOURCES:
        lines.append(f'| {label} | {exp} | {", ".join(methods)} | {commit} | {commits[label]} |')
    return "\n".join(lines) + "\n"


def main() -> None:
    cells = load_rows()
    rows = group_cells(cells)
    sl = slopes(rows)
    counts = defaultdict(int)
    for (label, _, _), rs in cells.items():
        counts[label] += len(rs)
    summary = {
        "script": "scripts/phase_a_review.py",
        "git_commit": git_head(),
        "sources": [{"exp": e, "methods": list(m), "commit_prefix": c, "label": lab, "rows": counts[lab]}
                    for e, m, c, lab in SOURCES],
        "cells": rows,
        "slopes": sl,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(OUT / "summary.json", summary)
    atomic_write_text(OUT / "tables.md", fmt_tables(rows, sl, counts))
    print((OUT / "tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
