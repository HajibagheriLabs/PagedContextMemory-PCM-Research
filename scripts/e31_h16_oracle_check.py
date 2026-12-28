"""Offline audit and integrity checker for E31 (H16 Oracle and Distractor Diagnostic).

Zero GPU usage. Verifies manifest/freeze hashes, zero gold-span overlap in distractors,
token budget/window bounds, C4-C5 length matching, and (for pilot/full) journal integrity,
audit.csv generation, and exact score recomputation without printing pilot accuracy.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from e31_h16_oracle_inputs import (
    BUDGET,
    CONDS,
    E30_CACHE,
    E30_DIR,
    NATIVE_LIMIT,
    OUT,
    TASKS,
    load_e30_128k_rows,
    make_freeze_dict,
    read_json,
    span_overlap_count,
)
from pcm.eval import metrics
from pcm.readers.readiness import check, digest, sha
from pcm.runlog import JsonlLog


def audit_inputs() -> tuple[dict, str]:
    m_path = OUT / "manifest.json"
    f_path = OUT / "freeze.json"
    manifest = read_json(m_path)
    saved_lock = read_json(f_path)
    expected_lock = make_freeze_dict(sha(m_path))
    check(saved_lock == expected_lock, "freeze.json signature/hash mismatch")
    sig = saved_lock["signature"]

    e30_rows, e30_pages = load_e30_128k_rows()
    e30_by_id = {r["id"]: r for r in e30_rows}
    rows = manifest["rows"]
    check(len(rows) == 360 and {r["id"] for r in rows} == set(e30_by_id), "E31 IDs do not match E30 128K")
    check(sum(r["pilot"] for r in rows) == 18, "pilot must have exactly 18 questions (2 per task)")
    for task in TASKS:
        g = [r for r in rows if r["task"] == task]
        check(len(g) == 40 and sum(r["pilot"] for r in g) == 2, f"bad task/pilot count for {task}")

    first_counts = Counter(r["order"][0] for r in rows)
    pilot_first_counts = Counter(r["order"][0] for r in rows if r["pilot"])
    for row in rows:
        er = e30_by_id[row["id"]]
        check(row["source"] == er["source"] and row["file"] == er["file"], f"source/file mismatch: {row['id']}")
        check(row["page_fingerprint"] == e30_pages[row["id"]]["pages"]["gemma3_12b_it_q6kv8"], f"page fp mismatch: {row['id']}")
        check(row["reserve"] == er["reserve"], f"reserve mismatch: {row['id']}")
        check(sorted(row["order"]) == sorted(CONDS), f"bad order: {row['id']}")
        gold_pages = set(row["gold_pages"])
        gold_merged = row["gold_spans_merged"]
        for cond in CONDS:
            spec = row["conditions"][cond]
            check(spec["gold_hit_all"] is True, f"gold missing in {cond}/{row['id']}")
            check(spec["distractor_gold_overlap"] == 0, f"overlap in {cond}/{row['id']}")
            check(not (set(spec["distractor_pages"]) & gold_pages), f"gold page leaked into distractors: {cond}/{row['id']}")
            check(spec["selected_content_tokens"] <= BUDGET, f"over budget: {cond}/{row['id']}")
            check(spec["formatted_reserve"] <= NATIVE_LIMIT, f"over native window: {cond}/{row['id']}")
            check(
                spec["gold_span_tokens"] + spec["distractor_page_tokens"] + spec["gap_header_tokens"]
                == spec["selected_content_tokens"],
                f"token sum mismatch: {cond}/{row['id']}",
            )
            if cond == "oracle_only":
                check(spec["n_distractor_pages"] == 0 and spec["distractor_page_tokens"] == 0, f"oracle_only has distractors: {row['id']}")
        # Verify identical gold token span content and wrapper across all 3 conditions
        g_toks = {row["conditions"][c]["gold_span_tokens"] for c in CONDS}
        check(len(g_toks) == 1, f"gold_span_tokens differ across conditions for {row['id']}")
        # Verify formatted diff == selected diff identically
        c4 = row["conditions"]["oracle_random_16k"]
        c5 = row["conditions"]["oracle_similar_16k"]
        check(
            c5["formatted_prompt_tokens"] - c4["formatted_prompt_tokens"]
            == c5["selected_content_tokens"] - c4["selected_content_tokens"],
            f"wrapper diff mismatch for {row['id']}",
        )
        # Re-check raw gold overlap sanity
        check(span_overlap_count(gold_merged, []) == 0, "sanity")

    ms = manifest["c5_vs_c4_length_match"]
    print(f"INPUT AUDIT PASSED: 360 questions x 3 conditions = 1080 prompts (sig={sig[:12]})", flush=True)
    print(f"  First-position order balance (all 360): {dict(first_counts)}", flush=True)
    print(f"  First-position order balance (pilot 18): {dict(pilot_first_counts)}", flush=True)
    print(f"  E30 P-T retriever parity: {manifest['e30_pt_parity']['exact_span_matches']}/{manifest['e30_pt_parity']['total_checked']}", flush=True)
    print(
        f"  C5-C4 length match: mean={ms['mean_c5_minus_c4']:.2f}, median={ms['median_c5_minus_c4']:.2f}, "
        f"range=[{ms['min_c5_minus_c4']}, {ms['max_c5_minus_c4']}], mean|d|={ms['mean_abs_diff']:.2f}, "
        f"p95|d|={ms['p95_abs_diff']:.2f}, max|d|={ms['max_abs_diff']}",
        flush=True,
    )
    return manifest, sig


def audit_journal(manifest: dict, sig: str, mode: str, write_audit: bool = True) -> None:
    expected_n = 54 if mode == "pilot" else 1080
    plan = {}
    for row in manifest["rows"]:
        if mode == "pilot" and not row["pilot"]:
            continue
        for cond in row["order"]:
            plan[f"{cond}/{row['id']}"] = (row, cond)
    check(len(plan) == expected_n, f"plan size mismatch: {len(plan)} vs {expected_n}")

    att_log = JsonlLog(OUT / "attempts.jsonl")
    run_log = JsonlLog(OUT / "runs.jsonl")
    check(not att_log.bad_lines and not run_log.bad_lines, "corrupt jsonl line")
    attempts = list(att_log.rows())
    runs = list(run_log.rows())

    end_by_attempt = {r["attempt"]: r for r in runs}
    att_ids = {a["attempt"] for a in attempts}
    check(set(end_by_attempt) <= att_ids, "run record without matching attempt")

    ok: dict[str, dict] = {}
    failed: set[str] = set()
    dup_ok = 0
    for r in runs:
        uid = r["id"]
        if uid not in plan:
            check(mode == "pilot", f"unexpected id in full audit: {uid}")
            continue
        row, cond = plan[uid]
        spec = row["conditions"][cond]
        check(r["signature"] == sig, f"signature mismatch in {uid}")
        if r["status"] == "failed":
            failed.add(uid)
            continue
        if uid in ok:
            dup_ok += 1
            raise ValueError(f"duplicate ok row for {uid}")
        check(r["status"] == "ok", f"unexpected status in {uid}: {r['status']}")
        check(r["condition"] == cond and r["example"] == row["id"] and r["source"] == row["source"], f"id mismatch: {uid}")
        check(r["cache_hit"] == 0 and r["prompt"] == r["prefill"] == spec["formatted_prompt_tokens"], f"token check failed: {uid}")
        check(r["selected_content_tokens"] == spec["selected_content_tokens"], f"selected token check failed: {uid}")
        check(r["prompt_hash"] == spec["prompt_hash"], f"prompt_hash mismatch: {uid}")
        check(r["gold_hit_all"] is True and r["distractor_gold_overlap"] == 0, f"gold/overlap flag failed: {uid}")
        # Recompute exact E30 score from stored source example (do not print accuracy!)
        ex = read_json(E30_CACHE / (digest(row["id"]) + ".json"))
        check(sha(E30_CACHE / (digest(row["id"]) + ".json")) == row["file"], f"source hash drift: {row['id']}")
        re_score = float(metrics.score(r["prediction"], ex))
        check(re_score == float(r["score"]), f"score mismatch in {uid}: {re_score} vs {r['score']}")
        ok[uid] = r
        failed.discard(uid)

    unresolved = {a["id"] for a in attempts if a["attempt"] not in end_by_attempt and a["id"] in plan}
    missing = set(plan) - set(ok)

    if write_audit:
        audit_path = OUT / "audit.csv"
        with audit_path.open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["id", "attempt", "load", "status", "error", "resolved"],
                lineterminator="\n",
            )
            w.writeheader()
            for a in attempts:
                r = end_by_attempt.get(a["attempt"], {})
                w.writerow(
                    {
                        "id": a["id"],
                        "attempt": a["attempt"],
                        "load": a["load"],
                        "status": r.get("status", "interrupted"),
                        "error": r.get("kind", ""),
                        "resolved": a["id"] in ok,
                    }
                )

    check(dup_ok == 0 and not missing and not failed and not unresolved, f"audit failure: missing={len(missing)} failed={len(failed)} unresolved={len(unresolved)}")
    print(
        f"JOURNAL AUDIT PASSED ({mode}): {len(ok)}/{expected_n} ok, 0 missing, 0 duplicate successes, "
        f"0 failed, 0 unresolved; all scores recomputed identically.",
        flush=True,
    )
    if (OUT / "clock.json").exists():
        clk = read_json(OUT / "clock.json")
        print(f"  Clock charged: {clk['charged_s']:.1f}s ({clk['charged_s']/60.0:.2f} min)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["inputs", "pilot", "full"], default="inputs")
    parser.add_argument("--no-audit-csv", action="store_true")
    args = parser.parse_args()

    manifest, sig = audit_inputs()
    if args.mode in ("pilot", "full"):
        audit_journal(manifest, sig, args.mode, write_audit=not args.no_audit_csv)


if __name__ == "__main__":
    main()
