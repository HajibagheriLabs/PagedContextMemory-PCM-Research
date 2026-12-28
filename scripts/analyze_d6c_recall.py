"""Offline stratified recall analysis for D6c (E30, Gemma 3 12B IT, P-T).

Reads results/E30_native/runs.jsonl and results/E30_native/manifest.json without
GPU access or modifying any historical output. Computes exact Wilson 95%
confidence intervals for P(correct | all annotated spans retained) and
P(correct | at least one annotated span missing) separately at k=128 (primary)
and k=64 (secondary descriptive). Never pools 64K and 128K together.

Outputs:
  - paper/tables/d6c_recall_by_task.csv
  - reports/D6c_recall_stratified.md
"""
from __future__ import annotations

import collections
import csv
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "results" / "E30_native" / "manifest.json"
RUNS_PATH = ROOT / "results" / "E30_native" / "runs.jsonl"
E20_RUNS_PATH = ROOT / "results" / "E20_grid" / "runs.jsonl"
CSV_OUT = ROOT / "paper" / "tables" / "d6c_recall_by_task.csv"
MD_OUT = ROOT / "reports" / "D6c_recall_stratified.md"

Z_95 = 1.959963984540054
TASK_ORDER = [
    "synth:S2_multikey",
    "synth:S2_multivalue",
    "babilong:qa1",
    "babilong:qa2",
    "babilong:qa3",
    "babilong:qa4",
    "babilong:qa5",
    "code:CR1",
    "code:CR2@a2",
]
FAMILY_MAP = [
    ("family:S2", ["synth:S2_multikey", "synth:S2_multivalue"]),
    ("family:BABILong", ["babilong:qa1", "babilong:qa2", "babilong:qa3", "babilong:qa4", "babilong:qa5"]),
    ("family:CR1", ["code:CR1"]),
    ("family:CR2", ["code:CR2@a2"]),
]


def wilson_95(correct: int, n: int) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = correct / n
    z2 = Z_95 * Z_95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (Z_95 * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def summarize_group(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "correct": 0,
            "accuracy": None,
            "wilson_lo_95": None,
            "wilson_hi_95": None,
            "mean_evidence_span_recall": None,
        }
    correct = sum(1 for r in rows if float(r["score"]) == 1.0)
    ci = wilson_95(correct, n)
    mean_recall = sum(float(r["recall"]) for r in rows) / n
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n,
        "wilson_lo_95": ci[0],
        "wilson_hi_95": ci[1],
        "mean_evidence_span_recall": mean_recall,
    }


def validate_slice(all_rows: list[dict], manifest: dict, k: int) -> list[dict]:
    manifest_rows = [r for r in manifest["rows"] if int(r["k"]) == k]
    manifest_ids = [r["id"] for r in manifest_rows]
    if len(manifest_ids) != 360 or len(set(manifest_ids)) != 360:
        raise ValueError(f"k={k}: manifest expected 360 unique rows, found {len(manifest_ids)} ({len(set(manifest_ids))} unique)")

    pt_rows = [r for r in all_rows if r.get("arm") == "pt" and int(r.get("k")) == k]
    if len(pt_rows) != 360:
        raise ValueError(f"k={k}: expected 360 pt rows, found {len(pt_rows)}")

    pt_ids = [r["example"] for r in pt_rows]
    if len(set(pt_ids)) != 360:
        dups = [eid for eid, cnt in collections.Counter(pt_ids).items() if cnt > 1]
        raise ValueError(f"k={k}: duplicate example IDs in pt rows: {dups[:10]}")

    if set(pt_ids) != set(manifest_ids):
        missing = sorted(set(manifest_ids) - set(pt_ids))
        extra = sorted(set(pt_ids) - set(manifest_ids))
        raise ValueError(f"k={k}: ID mismatch vs manifest.json (missing={len(missing)}, extra={len(extra)})")

    task_counts = collections.Counter(r["task"] for r in pt_rows)
    if set(task_counts.keys()) != set(TASK_ORDER) or any(task_counts[t] != 40 for t in TASK_ORDER):
        raise ValueError(f"k={k}: expected 9 tasks x 40, got {dict(task_counts)}")

    for r in pt_rows:
        if r.get("status") != "ok":
            raise ValueError(f"k={k}: non-ok status for {r['example']}: {r.get('status')}")
        hits = r.get("hits")
        if not isinstance(hits, list) or len(hits) == 0:
            raise ValueError(f"k={k}: missing hits list for {r['example']}")
        expected_all_hit = all(bool(h) for h in hits)
        if bool(r["all_hit"]) != expected_all_hit:
            raise ValueError(f"k={k}: all_hit mismatch for {r['example']}")
        expected_recall = sum(1 for h in hits if h) / len(hits)
        if abs(float(r["recall"]) - expected_recall) > 1e-12:
            raise ValueError(f"k={k}: recall mismatch for {r['example']}")
        if float(r["score"]) not in (0.0, 1.0):
            raise ValueError(f"k={k}: non-binary score for {r['example']}: {r['score']}")

    return pt_rows


def check_babilong_overlap(manifest: dict) -> tuple[int, int]:
    babi_rows = [r for r in manifest["rows"] if str(r["task"]).startswith("babilong:")]
    if not E20_RUNS_PATH.is_file():
        return -1, len(babi_rows)
    e20_ids = set()
    with E20_RUNS_PATH.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if str(r.get("task", "")).startswith("babilong:"):
                eid = r.get("example_id") or r.get("id")
                if eid:
                    e20_ids.add(eid)
    overlap = 0
    for r in babi_rows:
        short_task = r["task"].split(":", 1)[1]
        cand = f"babilong-{short_task}-{r['k']}k-{int(r['index']):03d}"
        if cand in e20_ids:
            overlap += 1
    return overlap, len(babi_rows)


def compute_table_rows(pt_rows: list[dict], k: int) -> list[dict]:
    records = []

    def add_group(level: str, group: str, group_rows: list[dict]) -> None:
        all_hit_rows = [r for r in group_rows if bool(r["all_hit"])]
        miss_rows = [r for r in group_rows if not bool(r["all_hit"])]
        for stratum, s_rows in (("all_hit", all_hit_rows), ("miss", miss_rows), ("all", group_rows)):
            stats = summarize_group(s_rows)
            records.append({"k": k, "level": level, "group": group, "stratum": stratum, **stats})

    for task in TASK_ORDER:
        add_group("task", task, [r for r in pt_rows if r["task"] == task])
    for fam_name, members in FAMILY_MAP:
        add_group("family", fam_name, [r for r in pt_rows if r["task"] in members])
    add_group("pooled", f"pooled_{k}k", pt_rows)
    return records


def fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{100.0 * val:.2f}%"


def fmt_ci(lo: float | None, hi: float | None) -> str:
    return "—" if lo is None or hi is None else f"[{100.0 * lo:.2f}%, {100.0 * hi:.2f}%]"


def fmt_recall(val: float | None) -> str:
    return "—" if val is None else f"{val:.4f}"


def fmt_csv_num(val: float | None) -> str:
    return "" if val is None else f"{val:.6f}"


def render_md_table(records: list[dict], k: int, level_filter: tuple[str, ...]) -> list[str]:
    subset = [r for r in records if r["k"] == k and r["level"] in level_filter]
    by_group: dict[str, dict[str, dict]] = {}
    order = []
    for r in subset:
        g = r["group"]
        if g not in by_group:
            by_group[g] = {}
            order.append(g)
        by_group[g][r["stratum"]] = r

    lines = [
        "| Group | All retained (`all_hit`): k/n | Accuracy | 95% Wilson CI | Mean recall | Missing >=1 span (`miss`): k/n | Accuracy | 95% Wilson CI | Mean recall |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for g in order:
        hit = by_group[g]["all_hit"]
        miss = by_group[g]["miss"]
        lines.append(
            f"| `{g}` | {hit['correct']}/{hit['n']} | {fmt_pct(hit['accuracy'])} | "
            f"{fmt_ci(hit['wilson_lo_95'], hit['wilson_hi_95'])} | {fmt_recall(hit['mean_evidence_span_recall'])} | "
            f"{miss['correct']}/{miss['n']} | {fmt_pct(miss['accuracy'])} | "
            f"{fmt_ci(miss['wilson_lo_95'], miss['wilson_hi_95'])} | {fmt_recall(miss['mean_evidence_span_recall'])} |"
        )
    return lines


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    with RUNS_PATH.open(encoding="utf-8") as f:
        all_rows = [json.loads(line) for line in f]

    pt_128 = validate_slice(all_rows, manifest, 128)
    pt_64 = validate_slice(all_rows, manifest, 64)

    rec_128 = compute_table_rows(pt_128, 128)
    rec_64 = compute_table_rows(pt_64, 64)
    all_records = rec_128 + rec_64

    # Verify pooled 128K check explicitly against expected totals
    p128_hit = next(r for r in rec_128 if r["level"] == "pooled" and r["stratum"] == "all_hit")
    p128_miss = next(r for r in rec_128 if r["level"] == "pooled" and r["stratum"] == "miss")
    if (p128_hit["correct"], p128_hit["n"]) != (129, 177):
        raise ValueError(f"128K pooled all_hit mismatch: got {p128_hit['correct']}/{p128_hit['n']}, expected 129/177")
    if (p128_miss["correct"], p128_miss["n"]) != (73, 183):
        raise ValueError(f"128K pooled miss mismatch: got {p128_miss['correct']}/{p128_miss['n']}, expected 73/183")

    p64_hit = next(r for r in rec_64 if r["level"] == "pooled" and r["stratum"] == "all_hit")
    p64_miss = next(r for r in rec_64 if r["level"] == "pooled" and r["stratum"] == "miss")
    if (p64_hit["correct"], p64_hit["n"]) != (146, 200):
        raise ValueError(f"64K pooled all_hit mismatch: got {p64_hit['correct']}/{p64_hit['n']}, expected 146/200")
    if (p64_miss["correct"], p64_miss["n"]) != (71, 160):
        raise ValueError(f"64K pooled miss mismatch: got {p64_miss['correct']}/{p64_miss['n']}, expected 71/160")

    babi_overlap, babi_total = check_babilong_overlap(manifest)

    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "k",
        "level",
        "group",
        "stratum",
        "n",
        "correct",
        "accuracy",
        "wilson_lo_95",
        "wilson_hi_95",
        "mean_evidence_span_recall",
    ]
    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_records:
            writer.writerow(
                {
                    "k": r["k"],
                    "level": r["level"],
                    "group": r["group"],
                    "stratum": r["stratum"],
                    "n": r["n"],
                    "correct": r["correct"],
                    "accuracy": fmt_csv_num(r["accuracy"]),
                    "wilson_lo_95": fmt_csv_num(r["wilson_lo_95"]),
                    "wilson_hi_95": fmt_csv_num(r["wilson_hi_95"]),
                    "mean_evidence_span_recall": fmt_csv_num(r["mean_evidence_span_recall"]),
                }
            )

    md_lines = [
        "# D6c · Stratified Evidence-Recall Analysis (Offline)",
        "",
        "This report stratifies the `P-T` (B = 16,384) answers from **E30 / D6c** (Gemma 3 12B IT, Q6_K weights, Q8_0 KV, native local/global attention) by whether every annotated evidence span was retained in the selected prompt (`all_hit`: `all(hits) == True`) versus missing at least one annotated span (`miss`: `all(hits) == False`). No GPU inference was run and no historical output was modified.",
        "",
        "> **Observational / non-causal interpretation.** Every association below is strictly **observational and descriptive**, not causal. Even *within* a single task, question and document difficulty remain confounded with retrieval success (harder questions, deeper evidence, or denser distractors may simultaneously lower span recall and reader accuracy). Pooled rows additionally mix tasks with different baselines and recall rates (for example, `S2` and `CR1` retain nearly all spans while `qa2` and `qa3` have zero `all_hit` questions at 128K). This stratification cannot identify the causal effect of retaining missing spans.",
        "",
        f"> **BABILong ID overlap disclosure.** Of the {babi_total} BABILong question IDs in `results/E30_native/manifest.json` (200 at 64K and 200 at 128K), **{babi_overlap}/{babi_total}** overlap with `results/E20_grid/runs.jsonl` (Qwen3-8B P-T/M0). The Gemma 3 12B IT reader and the paired full-context native comparison (`N0-G` vs. `P-T`) are independent of E20, but BABILong inputs are not fresh unseen questions.",
        "",
        "## Validation checks",
        "",
        "- **Source files:** `results/E30_native/runs.jsonl` and `results/E30_native/manifest.json`.",
        "- **128K slice (`arm == \"pt\"`, `k == 128`):** 360 questions verified (9 tasks × 40 each), 0 duplicate IDs, exact ID-set match to `manifest.json`, 100% `status == \"ok\"`, `all_hit == all(hits)` and `recall == mean(hits)` on all 360 rows.",
        "- **64K slice (`arm == \"pt\"`, `k == 64`):** 360 questions verified (9 tasks × 40 each), 0 duplicate IDs, exact ID-set match to `manifest.json`, 100% `status == \"ok\"`, `all_hit == all(hits)` and `recall == mean(hits)` on all 360 rows.",
        "- **Separation:** 64K and 128K are analyzed strictly separately and are never pooled together.",
        "- **Intervals:** 95% Wilson score intervals (`z = 1.959964`) are descriptive per stratum (unadjusted for multiplicity; `—` denotes empty stratum with `n = 0`).",
        "- **CSV output:** [d6c_recall_by_task.csv](../paper/tables/d6c_recall_by_task.csv).",
        "",
        "## Primary analysis: 128K (`k == 128`, N = 360)",
        "",
        f"Pooled 128K verification check: **`all_hit` {p128_hit['correct']}/{p128_hit['n']} ({fmt_pct(p128_hit['accuracy'])}, 95% Wilson CI {fmt_ci(p128_hit['wilson_lo_95'], p128_hit['wilson_hi_95'])})** versus **`miss` {p128_miss['correct']}/{p128_miss['n']} ({fmt_pct(p128_miss['accuracy'])}, 95% Wilson CI {fmt_ci(p128_miss['wilson_lo_95'], p128_miss['wilson_hi_95'])})**. Overall 128K P-T: {p128_hit['correct'] + p128_miss['correct']}/360 ({fmt_pct((p128_hit['correct'] + p128_miss['correct']) / 360.0)}).",
        "",
        "### By task (128K)",
        "",
        *render_md_table(all_records, 128, ("task",)),
        "",
        "### By task family and pooled (128K)",
        "",
        *render_md_table(all_records, 128, ("family", "pooled")),
        "",
        "## Secondary descriptive analysis: 64K (`k == 64`, N = 360)",
        "",
        f"Pooled 64K check: **`all_hit` {p64_hit['correct']}/{p64_hit['n']} ({fmt_pct(p64_hit['accuracy'])}, 95% Wilson CI {fmt_ci(p64_hit['wilson_lo_95'], p64_hit['wilson_hi_95'])})** versus **`miss` {p64_miss['correct']}/{p64_miss['n']} ({fmt_pct(p64_miss['accuracy'])}, 95% Wilson CI {fmt_ci(p64_miss['wilson_lo_95'], p64_miss['wilson_hi_95'])})**. Overall 64K P-T: {p64_hit['correct'] + p64_miss['correct']}/360 ({fmt_pct((p64_hit['correct'] + p64_miss['correct']) / 360.0)}).",
        "",
        "### By task (64K)",
        "",
        *render_md_table(all_records, 64, ("task",)),
        "",
        "### By task family and pooled (64K)",
        "",
        *render_md_table(all_records, 64, ("family", "pooled")),
        "",
        "## Key descriptive patterns",
        "",
        "- **Pooled gap is heavily confounded by task composition.** `synth:S2_multikey`, `synth:S2_multivalue`, and `code:CR1` account for 117/177 `all_hit` cases at 128K (and 120/200 at 64K), whereas `babilong:qa2` and `babilong:qa3` contribute 0 `all_hit` cases at 128K (and 1/80 at 64K).",
        "- **Within-task contrasts diverge sharply by task.** At 128K, `code:CR2@a2` shows a large observational separation (12/17 = 70.59% with all spans retained vs. 0/23 = 0.00% when missing at least one span), and `code:CR1` scores 37/37 (100.00%) vs. 1/3 (33.33%). By contrast, on BABILong tasks where annotated spans include every story fact rather than minimal supporting facts (`qa1`, `qa4`), small `all_hit` counts do not outperform `miss` rows (`qa1`: 2/6 vs. 20/34; `qa4`: 19/35 vs. 5/5). These small strata have wide Wilson intervals and cannot separate recall from item difficulty or annotation granularity.",
        "- **Unconfounded causal testing** would require a controlled intervention (such as forced-recall vs. standard selection on matched IDs, as run separately in D4/D6b for Qwen3-8B and GLM-4-9B-0414) rather than post-hoc stratification.",
        "",
        "## Reproduction",
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe scripts/analyze_d6c_recall.py",
        "```",
        "",
        "Related reports: [D6c native comparison](D6c_native.md) · [D7 code structure graph](D7_code_graph.md) · [D9 integrated summary](D9_local.md).",
        "",
    ]

    MD_OUT.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"OK: wrote {CSV_OUT.relative_to(ROOT)} ({len(all_records)} rows) and {MD_OUT.relative_to(ROOT)}")
    print(f"128K pooled: all_hit={p128_hit['correct']}/{p128_hit['n']}, miss={p128_miss['correct']}/{p128_miss['n']}")
    print(f"64K  pooled: all_hit={p64_hit['correct']}/{p64_hit['n']}, miss={p64_miss['correct']}/{p64_miss['n']}")
    print(f"BABILong E20 overlap: {babi_overlap}/{babi_total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
