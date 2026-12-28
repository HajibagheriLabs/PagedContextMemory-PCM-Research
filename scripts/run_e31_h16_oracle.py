"""Recoverable cold-only runner for E31 (H16 Oracle and Distractor Diagnostic).

Pilot mode runs 18 questions (ordinal < 2, 2 per task) x 3 conditions = 54 outputs
and records throughput/VRAM/ETA in pilot_profile.json without printing pilot accuracy.
All 54 pilot outputs stay in runs.jsonl so full mode resumes cleanly with 1,026 remaining.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import psutil
import torch
from d6b_adapter import completion, wrapper
from d6b_pages import fingerprint
from e31_h16_oracle_inputs import (
    CFG,
    CONDS,
    E28_HOME,
    E30_CACHE,
    KEY,
    NATIVE_LIMIT,
    OUT,
    PER_PAGE,
    READER,
    SNAP,
    TASKS,
    UNIT,
    assemble_body,
    make_code_meta,
    make_freeze_dict,
    read_json,
)
from pcm.chunking import cut_document
from pcm.eval import metrics
from pcm.health import EXIT_GPU_LOST, GpuTelemetry, classify_failure, interruption_record, preflight
from pcm.index.code_units import cut_code
from pcm.readers.readiness import answer, check, digest, inventory, layout, render, server, sha, tokenizer
from pcm.runlog import JsonlLog, atomic_write_json


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


class Clock:
    def __init__(self):
        self.p = OUT / "clock.json"
        self.old = float(read_json(self.p)["charged_s"]) if self.p.exists() else 0.0
        self.start = time.monotonic()

    def save(self, reserve: float = 0.0):
        elapsed = self.old + (time.monotonic() - self.start)
        check(0 <= reserve and elapsed + reserve < 3600.0 * float(CFG["cap_gpu_hours"]), "E31 GPU-hour cap exceeded")
        atomic_write_json(self.p, {"charged_s": elapsed + reserve, "elapsed_s": elapsed})


def verify_freeze() -> tuple[dict, dict, str]:
    m_path = OUT / "manifest.json"
    f_path = OUT / "freeze.json"
    check(m_path.exists() and f_path.exists(), "missing E31 manifest.json or freeze.json")
    manifest = read_json(m_path)
    saved_lock = read_json(f_path)
    expected_lock = make_freeze_dict(sha(m_path))
    check(saved_lock == expected_lock, "E31 freeze signature drift")
    return manifest, saved_lock, saved_lock["signature"]


def build_plan(manifest: dict) -> dict[str, tuple[dict, str]]:
    rows = sorted(manifest["rows"], key=lambda x: (x["ordinal"], TASKS.index(x["task"])))
    check(len(rows) == 360, f"expected 360 rows in E31 manifest, got {len(rows)}")
    plan: dict[str, tuple[dict, str]] = {}
    for row in rows:
        check(sorted(row["order"]) == sorted(CONDS), f"bad condition order in {row['id']}")
        for cond in row["order"]:
            uid = f"{cond}/{row['id']}"
            plan[uid] = (row, cond)
    check(len(plan) == 1080, f"expected 1080 cells, got {len(plan)}")
    return plan


def reconcile(plan: dict, sig: str, journal: JsonlLog) -> tuple[dict, set]:
    ok: dict[str, dict] = {}
    failed: set[str] = set()
    for y in journal.rows():
        uid = y["id"]
        check(uid in plan and uid not in ok and y["signature"] == sig, f"duplicate or bad-sig row: {uid}")
        row, cond = plan[uid]
        check(
            y["condition"] == cond
            and y["example"] == row["id"]
            and y["task"] == row["task"]
            and y["source"] == row["source"]
            and y["pilot"] == row["pilot"],
            f"identity mismatch in {uid}",
        )
        if y["status"] == "failed":
            failed.add(uid)
            continue
        spec = row["conditions"][cond]
        check(
            y["status"] == "ok"
            and y["cache_hit"] == 0
            and y["prompt"] == y["prefill"] == spec["formatted_prompt_tokens"]
            and y["selected_content_tokens"] == spec["selected_content_tokens"]
            and y["prompt_hash"] == spec["prompt_hash"]
            and 0 < y["new"] <= row["reserve"]
            and y["prompt"] + row["reserve"] <= NATIVE_LIMIT,
            f"invalid ok row: {uid}",
        )
        ok[uid] = y
        failed.discard(uid)
    check(not journal.bad_lines, "damaged E31 runs.jsonl")
    return ok, failed


def fixture(s, tok, r) -> dict:
    _, ids = render(tok, r, "Reply with the single number 619. No explanation.")
    cold = answer(s, tok, r, ids, 32, cache=False)
    stream = completion(s, tok, r, ids, 32, reuse=False)
    check(stream["output_hash"] == cold["output_hash"] and stream["stop"] == cold["stop"], "stream fixture mismatch")
    return {"cold": cold, "stream": stream, "matched": True}


def write_pilot_profile(plan: dict, ok: dict) -> dict:
    pilot_rows = [y for uid, y in ok.items() if plan[uid][0]["pilot"]]
    check(len(pilot_rows) == 54, f"expected 54 pilot rows, got {len(pilot_rows)}")
    loads = list(JsonlLog(OUT / "loads.jsonl").rows())
    load_s = max(float(x["startup_s"]) for x in loads)
    cond_stats = {}
    rem_s = 0.0
    remaining_per_cond = {}
    for cond in CONDS:
        g = [y for y in pilot_rows if y["condition"] == cond]
        check(len(g) == 18, f"expected 18 pilot rows for {cond}, got {len(g)}")
        rem_n = sum(1 for uid, (_, c) in plan.items() if c == cond and uid not in ok)
        remaining_per_cond[cond] = rem_n
        mean_wall = float(statistics.mean(y["wall"] for y in g))
        rem_s += mean_wall * rem_n
        cond_stats[cond] = {
            "pilot_n": len(g),
            "remaining_n": rem_n,
            "mean_selected_tokens": float(statistics.mean(y["selected_content_tokens"] for y in g)),
            "mean_formatted_tokens": float(statistics.mean(y["formatted_prompt_tokens"] for y in g)),
            "mean_prefill_s": float(statistics.mean(y["prefill_s"] for y in g)),
            "mean_decode_s": float(statistics.mean(y["decode_s"] for y in g)),
            "mean_wall_s": mean_wall,
            "median_wall_s": float(statistics.median(y["wall"] for y in g)),
            "max_wall_s": float(max(y["wall"] for y in g)),
            "peak_vram_gib": float(max(y["peak"] for y in g)),
        }
    total_rem_s = rem_s + (load_s if sum(remaining_per_cond.values()) > 0 else 0.0)
    profile = {
        "pilot_total_outputs": len(pilot_rows),
        "remaining_outputs": sum(remaining_per_cond.values()),
        "load_s": load_s,
        "peak_vram_gib": float(max(y["peak"] for y in pilot_rows)),
        "mean_host_gib": float(statistics.mean(y["host"] / (1024**3) for y in pilot_rows)),
        "charged_s": float(read_json(OUT / "clock.json")["charged_s"]),
        "projected_remaining_s": total_rem_s,
        "projected_remaining_min": total_rem_s / 60.0,
        "projected_remaining_hours": total_rem_s / 3600.0,
        "per_condition": cond_stats,
    }
    atomic_write_json(OUT / "pilot_profile.json", profile)
    print(
        f"PILOT PROFILE (no accuracy tuned/printed): peak_vram={profile['peak_vram_gib']:.2f} GiB "
        f"remaining={profile['remaining_outputs']} ETA={profile['projected_remaining_min']:.1f} min "
        f"({profile['projected_remaining_hours']:.2f} h)",
        flush=True,
    )
    for cond in CONDS:
        c = cond_stats[cond]
        print(
            f"  {cond:20s} mean_tok={c['mean_formatted_tokens']:.1f} "
            f"prefill={c['mean_prefill_s']:.2f}s decode={c['mean_decode_s']:.2f}s "
            f"wall={c['mean_wall_s']:.2f}s peak={c['peak_vram_gib']:.2f} GiB rem={c['remaining_n']}",
            flush=True,
        )
    return profile


def run(args):
    manifest, lock, sig = verify_freeze()
    plan = build_plan(manifest)
    journal = JsonlLog(OUT / "runs.jsonl")
    attempts = JsonlLog(OUT / "attempts.jsonl")
    ok, failed = reconcile(plan, sig, journal)
    pending = {a["attempt"]: a["id"] for a in attempts.rows()}
    for r_row in journal.rows():
        pending.pop(r_row["attempt"], None)
    failed.update(set(pending.values()) - set(ok))

    print(f"E31 {len(ok)} done, {len(failed)} failed/unresolved, {len(plan) - len(ok)} remaining (sig={sig[:12]})", flush=True)
    check(not git("status", "--porcelain", "--", "pcm", "scripts", "configs", "tests", "DEVIATIONS.md", "paper/protocols"), "dirty source tree")
    rev = git("rev-parse", "HEAD")
    check(not failed or args.retry_failed, f"failed/unresolved IDs require --retry-failed: {sorted(failed)[:5]}")

    target = {uid for uid, (row, _) in plan.items() if args.stage == "full" or row["pilot"]}
    todo = [uid for uid in plan if uid in target and uid not in ok]
    if not todo:
        if args.stage == "pilot":
            write_pilot_profile(plan, ok)
        print(f"E31 {args.stage} already complete ({len(target)}/{len(target)})", flush=True)
        return

    clock = Clock()
    if args.stage == "full":
        check((OUT / "pilot_profile.json").exists(), "run pilot first before full")
        proj = read_json(OUT / "pilot_profile.json")
        check(clock.old / 3600.0 + proj["projected_remaining_hours"] <= float(CFG["cap_gpu_hours"]), "projected full run exceeds cap")

    preflight(min_free_vram_gib=20, min_free_ram_gib=4, min_free_disk_gib=3, disk_path=OUT)
    identity = read_json(E28_HOME / (KEY + ".json"))
    check(inventory(READER) == identity, "Gemma reader inventory drift")
    tok = tokenizer(READER)
    tok.model_max_length = 10**12
    gap_ids = manifest["gap_marker_ids"]

    doc_cache: dict[str, tuple] = {}
    clock.save(600)
    try:
        with server(READER) as s:
            cfg = layout(s, READER)
            fix = fixture(s, tok, READER)
            gpu_csv = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version,power.limit,memory.total", "--format=csv"],
                text=True,
            ).strip()
            load_rec = {
                "id": str(time.time_ns()),
                "startup_s": time.monotonic() - clock.start,
                "reader": KEY,
                "stage": args.stage,
                "git_commit": rev,
                "signature": sig,
                "loading_s": s.ready_s,
                "layout": cfg,
                "fixture": fix,
                "device": torch.cuda.get_device_name(),
                "torch": str(torch.__version__),
                "python": sys.version,
                "platform": platform.platform(),
                "gpu_info": gpu_csv,
            }
            JsonlLog(OUT / "loads.jsonl").append(load_rec)
            print(f"Loaded {KEY} for {args.stage} ({len(todo)} outputs); fixture matched={fix['matched']}", flush=True)

            for i, uid in enumerate(todo, 1):
                clock.save(600)
                row, cond = plan[uid]
                spec = row["conditions"][cond]
                meta = {
                    "id": uid,
                    "attempt": str(time.time_ns()),
                    "load": load_rec["id"],
                    "condition": cond,
                    "example": row["id"],
                    "document": row["document"],
                    "source": row["source"],
                    "task": row["task"],
                    "k": row["k"],
                    "ordinal": row["ordinal"],
                    "pilot": row["pilot"],
                    "first": cond == row["order"][0],
                    "signature": sig,
                    "git_commit": rev,
                    "git_dirty": False,
                }
                attempts.append({**meta, "status": "started"})
                try:
                    t_wall = time.perf_counter()
                    rid = row["id"]
                    if rid not in doc_cache:
                        src_path = E30_CACHE / (digest(rid) + ".json")
                        check(sha(src_path) == row["file"], f"source file drift: {rid}")
                        ex = read_json(src_path)
                        ctx = ex["context"]
                        check(ex["id"] == rid and digest(ctx) == row["source"], f"identity drift: {rid}")
                        is_code = bool(row["is_code"])
                        units = cut_code(tok, ctx, UNIT, SNAP, PER_PAGE) if is_code else cut_document(tok, ctx, UNIT, SNAP)
                        check(units.n_tokens == row["n_tokens"], f"n_tokens drift: {rid}")
                        check(fingerprint(units) == row["page_fingerprint"], f"page fingerprint drift: {rid}")
                        cm = make_code_meta(ctx, units) if is_code else None
                        pre, post = wrapper(tok, READER, ex)
                        doc_cache.clear()  # keep memory bounded; plan iterates all 3 conditions of each question together
                        doc_cache[rid] = (ex, ctx, units, cm, pre, post, is_code)
                    ex, ctx, units, cm, pre, post, is_code = doc_cache[rid]

                    body_ids, gaps, gap_tok, merged = assemble_body(
                        tok, ctx, units, spec["merged_spans"], is_code, gap_ids, cm
                    )
                    check(gaps == spec["gaps"] and gap_tok == spec["gap_header_tokens"], f"marker drift: {uid}")
                    check(len(body_ids) == spec["selected_content_tokens"], f"selected len drift: {uid}")
                    check(digest(str(body_ids)) == spec["body_hash"], f"body hash drift: {uid}")
                    ids = pre + body_ids + post
                    check(len(ids) == spec["formatted_prompt_tokens"], f"prompt len drift: {uid}")
                    check(digest(str(ids)) == spec["prompt_hash"], f"prompt hash drift: {uid}")
                    check(len(ids) + row["reserve"] == spec["formatted_reserve"] <= NATIVE_LIMIT, f"overflow: {uid}")
                    check([v for v in ids if v in READER["controls"]] == READER["controls"], f"controls: {uid}")

                    torch.cuda.synchronize()
                    s.vram.reset()
                    y = completion(s, tok, READER, ids, row["reserve"], reuse=False)
                    torch.cuda.synchronize()
                    peak = float(s.vram.report()["peak_device_used_gib"])
                    host = int(psutil.virtual_memory().used)
                    wall = time.perf_counter() - t_wall
                    score = float(metrics.score(y["prediction"], ex))

                    journal.append(
                        {
                            **meta,
                            "status": "ok",
                            "prompt_hash": spec["prompt_hash"],
                            "selected_content_tokens": spec["selected_content_tokens"],
                            "formatted_prompt_tokens": spec["formatted_prompt_tokens"],
                            "formatted_reserve": spec["formatted_reserve"],
                            "gold_span_tokens": spec["gold_span_tokens"],
                            "distractor_page_tokens": spec["distractor_page_tokens"],
                            "gap_header_tokens": spec["gap_header_tokens"],
                            "gold_hit_all": spec["gold_hit_all"],
                            "distractor_gold_overlap": spec["distractor_gold_overlap"],
                            "n_distractor_pages": spec["n_distractor_pages"],
                            "gaps": spec["gaps"],
                            **y,
                            "wall": wall,
                            "peak": peak,
                            "host": host,
                            "score": score,
                        }
                    )
                    print(
                        f"{i}/{len(todo)} {uid} tok={spec['formatted_prompt_tokens']} "
                        f"pref={y['prefill_s']:.2f}s dec={y['decode_s']:.2f}s wall={wall:.2f}s peak={peak:.2f}GiB",
                        flush=True,
                    )
                except Exception as exc:
                    kind = classify_failure(exc)
                    if kind != "gpu_lost":
                        journal.append({**meta, "status": "failed", "kind": kind, "error": repr(exc)[:800]})
                    raise
    finally:
        clock.save()

    ok, failed = reconcile(plan, sig, journal)
    check(not failed and target <= ok.keys(), f"incomplete {args.stage}: ok={len(ok)} failed={len(failed)}")
    if args.stage == "pilot":
        write_pilot_profile(plan, ok)
    print(f"E31 {args.stage} complete ({len(target)}/{len(target)})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["pilot", "full"], required=True)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    with FileLock(str(ROOT / "logs/e31.lock"), timeout=0):
        try:
            with GpuTelemetry(ROOT / "logs/E31_h16_oracle/gpu_telemetry.csv"):
                run(args)
        except Exception as exc:
            if classify_failure(exc) != "gpu_lost":
                raise
            atomic_write_json(OUT / f"interrupted_{time.time_ns()}.json", interruption_record(exc))
            raise SystemExit(EXIT_GPU_LOST) from exc
