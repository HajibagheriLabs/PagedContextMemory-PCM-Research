"""Run D3 (configs/d3_readers.yaml): E17, the weights control on Qwen3-8B (Gate G5), and E18, floors, native curves and
the code suite's validity (Gates G6, G7). Resumable. Every rule: DEVIATIONS.md D-065.

    python scripts/run_d3.py --stage e17s1 --pilot          # pilot every cell (5 examples), project, run nothing else
    python scripts/run_d3.py --stage e17s1 --max-hours 6    # pilot what is missing, then every pending example
    python scripts/run_d3.py --stage e17s2 --max-hours 5    # needs Gate G5 read and passed
    python scripts/run_d3.py --stage e18 --max-hours 12     # needs G5; stops after the 8K floors if G6 fails
    python scripts/run_d3.py --stage e18 --part floors      # one part of E18 (floors, curves, validity, ctx_check)

Gates are read by scripts/d3_summary.py, the rules the report uses. A stage that follows a failed gate refuses to run;
--past-gate G5 (or G6) records that the owner decided to go on regardless (section 6.6: the owner decides).
Pilots run whatever the gates say: they measure time and memory and check the machinery.

Each invocation pilots its missing cells first, compares the pilot's prompt throughput with the D0 reference (rule
5.5.4: more than 3x slower stops the run, a CPU fallback), prints the projected hours and peak memory, and refuses to
go on above --max-hours. A lost GPU exits with status 75: rerun the same command once the GPU is back.
Output also goes to logs/D3/<stage>.log.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import d3_summary as D  # noqa: E402
from pcm.eval import runner as R  # noqa: E402
from pcm.runlog import JsonlLog, atomic_write_json  # noqa: E402
from pcm.tasks.common import load_task_config  # noqa: E402
from run_a4 import Session, read_rows  # noqa: E402

EXIT_TOO_LONG, EXIT_SLOW, EXIT_GATE = 3, 4, 5
_LOG_FILE = None


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if _LOG_FILE is not None:
        with _LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d ") + line + "\n")


# ---------------------------------------------------------------- rows, projection
def rows_by_cell(exp: str) -> dict:
    out: dict = defaultdict(list)
    for r in read_rows(REPO_ROOT / "results" / exp):
        out[(r["method_hash"], r["task"], r["length"])].append(r)
    return out


def cell_rows(c: dict, by_exp: dict) -> list[dict]:
    if c["exp"] not in by_exp:
        by_exp[c["exp"]] = rows_by_cell(c["exp"])
    return by_exp[c["exp"]].get((D.method_hash(c["mcfg"]), c["task"], c["length"]), [])


def cell_stats(rows: list[dict]) -> dict:
    s = {"done": len(rows), "ok": 0, "failed": 0, "seconds": []}
    for r in rows:
        if r["status"] == "ok":
            s["ok"] += 1
            t = r.get("timings") or {}
            s["seconds"].append(max(t.get("total_s", 0.0), t.get("prepare_s", 0.0)))
        elif r["status"] == "failed":
            s["failed"] += 1
    return s


def project(todo: list[dict]) -> dict:
    by_exp: dict = {}
    total, per_cell, unmeasured = 0.0, [], []
    for c in todo:
        s = cell_stats(cell_rows(c, by_exp))
        if not s["done"]:
            unmeasured.append(f"{c['label']} {c['task']} {c['length']}")
            continue
        sec = sum(s["seconds"]) / len(s["seconds"]) if s["seconds"] else 0.0
        rem = sec * max(0, c["n"] - s["done"])
        total += rem
        per_cell.append({"label": c["label"], "method": c["mcfg"]["name"], "task": c["task"], "length": c["length"],
                         "done": s["done"], "failed": s["failed"], "seconds_per_example": round(sec, 3),
                         "remaining_s": round(rem, 1)})
    return {"remaining_s": total, "remaining_h": total / 3600, "cells": per_cell, "unmeasured": unmeasured}


# ---------------------------------------------------------------- rule 5.5.4
def throughput_check(c: dict, cfg: dict, by_exp: dict) -> dict | None:
    """Median prompt tokens/s of the cell's answered rows against D0's reference at the nearest prompt length.
    None when the cell's prompts are too short to measure throughput (overhead dominates)."""
    from pcm.readers import reader_entry

    rows = [r for r in cell_rows(c, by_exp) if r["status"] == "ok" and not r.get("reused_from")]
    tps = [(r.get("timings") or {}).get("prompt_tok_per_s") for r in rows]
    toks = [r.get("prompt_tokens") or 0 for r in rows]
    tps = [x for x in tps if x]
    if not tps or statistics.median(toks) < int(cfg["throughput"]["min_prompt_tokens"]):
        return None
    ref_doc = json.loads((REPO_ROOT / cfg["throughput"]["reference"]).read_text(encoding="utf-8"))
    entry = reader_entry(cfg["readers"][c["reader"]])
    ref_key = entry.get("base", entry["key"])
    ref_cells = ref_doc["readers"][ref_key]["cells"]
    med_tok = statistics.median(toks)
    near = min(ref_cells, key=lambda k: abs(int(k) - med_tok))
    ref = float(ref_cells[near]["prompt_tok_per_s"])
    med = float(statistics.median(tps))
    return {"median_prompt_tok_per_s": med, "reference": ref, "reference_reader": ref_key, "reference_cell": int(near),
            "ratio": ref / med if med else float("inf"), "slow": med * float(cfg["throughput"]["stop_ratio"]) < ref}


# ---------------------------------------------------------------- running
def requirement_met(c: dict, cfg: dict, tcfg: dict, ccfg: dict) -> bool | None:
    if not c.get("requires"):
        return True
    return D.retained(cfg, D.Pool(cfg), c["requires"]["reader"], c["requires"]["family"], tcfg, ccfg)


def run_cells(todo: list[dict], cfg: dict, tcfg: dict, ccfg: dict, session: Session, pilot: bool,
              retry_failed: bool, checks: dict) -> int:
    """Run (or pilot) the cells in order. Returns 0, or EXIT_SLOW when a pilot fails the throughput rule."""
    for c in todo:
        met = requirement_met(c, cfg, tcfg, ccfg)
        if met is not True:
            why = "not retained" if met is False else "retention not readable yet (8K rows incomplete)"
            key = f"{c['label']} {c['task']} {c['length']}"
            if key not in checks.setdefault("skipped_requirements", {}):
                log(f"skip {key}: {c['requires']['family']} {why} for {c['requires']['reader']}")
            checks["skipped_requirements"][key] = why
            continue
        by_exp: dict = {}
        s = cell_stats(cell_rows(c, by_exp))
        done = s["done"] - (s["failed"] if retry_failed else 0)
        if done >= (cfg["pilot_n"] if pilot else c["n"]):
            continue
        examples = R.load_examples(c["task"], c["length"], c["n"], cfg["seed"], tcfg)
        inst = session.method_for(c["mcfg"])
        R.run(c["mcfg"], c["task"], c["length"], None, seed=cfg["seed"], exp=c["exp"], pilot=pilot,
              pilot_n=max(0, cfg["pilot_n"] - done) if pilot else cfg["pilot_n"], retry_failed=retry_failed,
              examples=examples, method=inst, cfg=tcfg, log=log)
        engine = getattr(inst, "engine", None)
        if engine is not None and hasattr(engine, "vram"):
            v = engine.vram()
            key = f"{c['mcfg']['name']}"
            checks.setdefault("vram", {})[key] = max(v.get("peak_device_used_gib") or 0.0,
                                                     checks.get("vram", {}).get(key, 0.0))
        if pilot:
            tp = throughput_check(c, cfg, {})
            if tp is not None:
                checks.setdefault("throughput", {})[f"{c['mcfg']['name']} {c['task']} {c['length']}"] = tp
                if tp["slow"]:
                    log(f"STOP (rule 5.5.4): {c['mcfg']['name']} {c['task']} {c['length']}: {tp['median_prompt_tok_per_s']:.0f} "
                        f"prompt tok/s against {tp['reference']:.0f} in D0 ({tp['reference_reader']}, {tp['reference_cell']}): "
                        f"more than {cfg['throughput']['stop_ratio']}x slower, a CPU fallback")
                    return EXIT_SLOW
        inst = examples = None
        session.current = None
    return 0


def gate_allows(name: str, args, cfg: dict, tcfg: dict, ccfg: dict) -> bool:
    """A gate read and passed, or the owner's decision to go on (--past-gate)."""
    if name in (args.past_gate or []):
        log(f"{name}: going on by the owner's decision (--past-gate {name})")
        return True
    pool = D.Pool(cfg)
    g = D.gate_g5(cfg, pool) if name == "G5" else D.gate_g6(cfg, pool, tcfg, ccfg)
    if not g.get("read"):
        log(f"{name} cannot be read yet: {g.get('missing') or g.get('incomplete')}")
        return False
    if g["passes"]:
        log(f"{name} passes" + (f": {100 * g['diff']:+.2f} [{100 * g['lo']:+.2f}, {100 * g['hi']:+.2f}] points" if name == "G5"
                                else f": {g['n_passing']} families pass ({', '.join(g['passing'])})"))
        return True
    log(f"{name} FAILS: " + (f"{100 * g['diff']:+.2f} [{100 * g['lo']:+.2f}, {100 * g['hi']:+.2f}] points" if name == "G5"
                             else f"{g['n_passing']} families pass ({', '.join(g['passing'])})")
        + ". Stop: the owner decides (section 6.6); rerun with --past-gate " + name + " only on the owner's word")
    return False


def stage_cells(name: str, cfg: dict, part: str | None) -> list[dict]:
    if name == "e17s1":
        return D.cells_e17(cfg, "stage1")
    if name == "e17s2":
        return D.cells_e17(cfg, "stage2")
    return D.cells_e18(cfg, part)


def stage(name: str, args, cfg: dict, tcfg: dict, ccfg: dict) -> int:
    t0 = time.perf_counter()
    if not args.pilot and name in ("e17s2", "e18") and not gate_allows("G5", args, cfg, tcfg, ccfg):
        return EXIT_GATE
    todo = stage_cells(name, cfg, args.part)
    if args.tasks:
        todo = [c for c in todo if c["task"] in args.tasks]
    if args.readers:
        todo = [c for c in todo if c["reader"] in args.readers]
    exp = todo[0]["exp"] if todo else cfg["e18"]["exp"]
    log(f"stage {name}{'/' + args.part if args.part else ''} ({exp}): {len(todo)} cells{' (pilot only)' if args.pilot else ''}")
    session, checks = Session(), {}
    code = run_cells(todo, cfg, tcfg, ccfg, session, True, False, checks)
    proj = project([c for c in todo if requirement_met(c, cfg, tcfg, ccfg) is not False])
    proj.update({"stage": name, "part": args.part, "pilot_elapsed_s": round(time.perf_counter() - t0, 1), **checks})
    tag = name + (f"_{args.part}" if args.part else "") + ("_partial" if (args.tasks or args.readers) else "")
    atomic_write_json(REPO_ROOT / "results" / exp / f"projection_{tag}.json", proj)
    # every invocation is also appended: a later invocation whose pilot runs nothing must not erase a pilot's record
    JsonlLog(REPO_ROOT / "results" / exp / "projections.jsonl", id_field="timestamp_utc").append(
        {**proj, "tag": tag, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%S")})
    peak = max((checks.get("vram") or {}).values(), default=None)
    log(f"stage {name}: projected {proj['remaining_h']:.2f} h for what is left; peak device memory in the pilot "
        f"{peak if peak is None else round(peak, 2)} GiB" + (f"; not measured: {proj['unmeasured']}" if proj["unmeasured"] else ""))
    if code:
        R.release_readers()
        return code
    if args.pilot:
        R.release_readers()
        return 0
    limit = args.max_hours if args.max_hours is not None else float(cfg["ask_above_hours"])
    if proj["remaining_h"] > limit:
        log(f"stage {name} is projected at {proj['remaining_h']:.2f} h, above the {limit:.2f} h allowed: rerun with a larger --max-hours")
        R.release_readers()
        return EXIT_TOO_LONG
    if name == "e18" and args.part is None:
        floors = [c for c in todo if c["stage"] == "floors"]
        rest = [c for c in todo if c["stage"] != "floors"]
        code = run_cells(floors, cfg, tcfg, ccfg, session, False, args.retry_failed, checks)
        if code:
            R.release_readers()
            return code
        if rest and not gate_allows("G6", args, cfg, tcfg, ccfg):
            R.release_readers()
            return EXIT_GATE
        code = run_cells(rest, cfg, tcfg, ccfg, session, False, args.retry_failed, checks)
    else:
        if name == "e18" and args.part in ("curves", "validity", "ctx_check") and not gate_allows("G6", args, cfg, tcfg, ccfg):
            R.release_readers()
            return EXIT_GATE
        code = run_cells(todo, cfg, tcfg, ccfg, session, False, args.retry_failed, checks)
    R.release_readers()
    log(f"stage {name} done in {(time.perf_counter() - t0) / 3600:.2f} h")
    return code


def main(argv=None) -> int:
    global _LOG_FILE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("e17s1", "e17s2", "e18"), required=True)
    ap.add_argument("--part", choices=("floors", "curves", "validity", "ctx_check"), default=None, help="e18 only")
    ap.add_argument("--pilot", action="store_true", help="pilot every cell and project; run nothing else")
    ap.add_argument("--max-hours", type=float, default=None, help="refuse a stage projected above this")
    ap.add_argument("--tasks", nargs="*", help="only these tasks (checks)")
    ap.add_argument("--readers", nargs="*", help="only these readers (short names of the config)")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--past-gate", action="append", choices=("G5", "G6"),
                    help="the owner decided to go on after this gate failed (section 6.6)")
    args = ap.parse_args(argv)
    if args.part and args.stage != "e18":
        ap.error("--part is for --stage e18")
    (REPO_ROOT / "logs" / "D3").mkdir(parents=True, exist_ok=True)
    _LOG_FILE = REPO_ROOT / "logs" / "D3" / f"{args.stage}.log"
    from pcm.tasks.code.questions import load_code_config

    return stage(args.stage, args, D.load_config(), load_task_config(), load_code_config())


if __name__ == "__main__":
    sys.exit(main())
