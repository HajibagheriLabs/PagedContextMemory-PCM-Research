"""Run D1 (configs/d1_bridge.yaml): E15, the engine bridge (Gate G4), and E16, the vendor YaRN recipe. Resumable.

    python scripts/run_d1.py --stage e15 --pilot             # 5 examples per cell, projected hours for the rest
    python scripts/run_d1.py --stage e15 --max-hours 3       # pilot where missing, then every pending example
    python scripts/run_d1.py --stage e16 --max-hours 7
    python scripts/run_d1.py --stage all --max-hours 10      # e15, then e16

E15: Qwen3-1.7B through llama.cpp (BF16 GGUF converted from Phase A's snapshot, and its Q8_0) on the prompts of Phase
A's native 8K rows (E0) and P-T 128K rows (E6), built by the same code; each row records the prompt hash Phase A's HF
path computes for the same prompt (hf_prompt_sha), so the summary pairs it with the Phase A row of the identical prompt.
E16: Phase A's dense YaRN (HF stack, factor 4) at 128K with original_max_position_embeddings = 32,768, the first 40
examples per task, paired with E2.

A run projected above --max-hours (default: the config's ask_above_hours) stops after the pilot. A lost GPU stops the
run with exit status 75; rerun the same command once the GPU is back. Output also goes to logs/D1/<stage>.log.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from pcm.eval import runner as R  # noqa: E402
from pcm.runlog import atomic_write_json  # noqa: E402
from pcm.tasks.common import config_hash, load_task_config  # noqa: E402
from run_a4 import Session, read_rows  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "d1_bridge.yaml"
_LOG_FILE = None


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if _LOG_FILE is not None:
        with _LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d ") + line + "\n")


def load_config(path: Path = CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for name, pa in cfg["phase_a"].items():
        h = config_hash(pa["config"])
        if h != pa["hash"]:
            raise SystemExit(f"Phase A configuration {name} hashes to {h}, not {pa['hash']}: it is not the configuration "
                             f"of the rows it is paired with")
    return cfg


def e15_methods(cfg: dict) -> dict:
    """(condition, engine) -> method configuration: Phase A's, with a new name and the llama.cpp backend block."""
    out = {}
    for cond, spec in cfg["e15"]["conditions"].items():
        base = cfg["phase_a"][spec["phase_a"]]["config"]
        for engine, reader in cfg["e15"]["engines"].items():
            m = copy.deepcopy(base)
            m["name"] = f"{base['name']}-llamacpp-{engine}"
            m["backend"] = {**cfg["e15"]["backend"], "reader": reader}
            out[(cond, engine)] = m
    return out


def e16_method(cfg: dict) -> dict:
    e = cfg["e16"]
    m = copy.deepcopy(cfg["phase_a"][e["phase_a"]]["config"])
    m.update({"name": e["name"], "yarn_original": int(e["yarn_original"]), "window": int(e["window"]),
              "min_free_vram_gib": float(e["min_free_vram_gib"])})
    return m


def cells(cfg: dict, stage: str) -> list[dict]:
    out = []
    if stage == "e15":
        ms = e15_methods(cfg)
        for engine in cfg["e15"]["engines"]:  # one server per engine, both conditions on it
            for cond, spec in cfg["e15"]["conditions"].items():
                for task in cfg["tasks"]:
                    out.append({"exp": cfg["e15"]["exp"], "label": f"{cond}/{engine}", "mcfg": ms[(cond, engine)],
                                "task": task, "length": spec["length"], "n": int(cfg["e15"]["n"])})
    else:
        m = e16_method(cfg)
        for task in cfg["tasks"]:
            out.append({"exp": cfg["e16"]["exp"], "label": "e16", "mcfg": m, "task": task, "length": cfg["e16"]["length"],
                        "n": int(cfg["e16"]["n"])})
    return out


def rows_by_cell(exp: str) -> dict:
    out: dict = defaultdict(list)
    for r in read_rows(REPO_ROOT / "results" / exp):
        out[(r["method_hash"], r["task"], r["length"])].append(r)
    return out


def cell_stats(c: dict, by_cell: dict) -> dict:
    s = {"done": 0, "ok": 0, "failed": 0, "seconds": []}
    for r in by_cell.get((R.method_hash(c["mcfg"]), c["task"], c["length"]), []):
        s["done"] += 1
        if r["status"] == "ok":
            s["ok"] += 1
            t = r.get("timings") or {}
            s["seconds"].append(max(t.get("total_s", 0.0), t.get("prepare_s", 0.0)))
        elif r["status"] == "failed":
            s["failed"] += 1
    return s


def project(todo: list[dict], by_cell: dict) -> dict:
    total, per_cell, unmeasured = 0.0, [], []
    for c in todo:
        s = cell_stats(c, by_cell)
        if not s["done"]:
            unmeasured.append(f"{c['label']} {c['task']} {c['length']}")
            continue
        sec = sum(s["seconds"]) / len(s["seconds"]) if s["seconds"] else 0.0
        rem = sec * max(0, c["n"] - s["done"])
        total += rem
        per_cell.append({"label": c["label"], "task": c["task"], "length": c["length"], "done": s["done"],
                         "seconds_per_example": round(sec, 3), "remaining_s": round(rem, 1)})
    return {"remaining_s": total, "remaining_h": total / 3600, "cells": per_cell, "unmeasured": unmeasured}


def release_cached_memory() -> None:
    """Return to the driver the memory PyTorch keeps reserved from the previous cell (a dense 128K cell leaves about
    14 GiB of KV cache in the caching allocator). The runner's preflight measures the device's free memory, which does
    not count this process's reserved-but-unused blocks; without this the next cell's check fails (as run_a4 does)."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - housekeeping only
        pass


def run_cells(todo, cfg, tcfg, session, pilot: bool, retry_failed: bool = False) -> list[dict]:
    summaries = []
    for c in todo:
        by_cell = rows_by_cell(c["exp"])
        s = cell_stats(c, by_cell)
        done = s["done"] - (s["failed"] if retry_failed else 0)
        if done >= (cfg["pilot_n"] if pilot else c["n"]):
            continue
        examples = R.load_examples(c["task"], c["length"], c["n"], cfg["seed"], tcfg)
        inst = session.method_for(c["mcfg"])
        release_cached_memory()
        summaries.append(R.run(c["mcfg"], c["task"], c["length"], None, seed=cfg["seed"], exp=c["exp"], pilot=pilot,
                               pilot_n=max(0, cfg["pilot_n"] - done) if pilot else cfg["pilot_n"],
                               retry_failed=retry_failed, examples=examples, method=inst, cfg=tcfg, log=log))
        inst = examples = None
        session.current = None
    return summaries


def stage(name: str, args, cfg: dict, tcfg: dict, hours_left: float | None) -> tuple[int, float]:
    t0 = time.perf_counter()
    todo = cells(cfg, name)
    if args.tasks:
        todo = [c for c in todo if c["task"] in args.tasks]
    exp = todo[0]["exp"]
    log(f"stage {name} ({exp}): {len(todo)} cells{' (pilot only)' if args.pilot else ''}")
    session = Session()
    run_cells(todo, cfg, tcfg, session, True)
    proj = project(todo, rows_by_cell(exp))
    proj.update({"stage": name, "pilot_elapsed_s": round(time.perf_counter() - t0, 1)})
    atomic_write_json(REPO_ROOT / "results" / exp / ("projection_partial.json" if args.tasks else "projection.json"), proj)
    log(f"stage {name}: projected {proj['remaining_h']:.2f} h for what is left"
        + (f"; not measured yet: {proj['unmeasured']}" if proj["unmeasured"] else ""))
    if args.pilot:
        R.release_readers()
        return 0, (time.perf_counter() - t0) / 3600
    limit = hours_left if hours_left is not None else float(cfg["ask_above_hours"])
    if proj["remaining_h"] > limit:
        log(f"stage {name} is projected at {proj['remaining_h']:.2f} h, above the {limit:.2f} h allowed: "
            f"rerun with a larger --max-hours")
        R.release_readers()
        return 3, (time.perf_counter() - t0) / 3600
    summaries = run_cells(todo, cfg, tcfg, session, False, args.retry_failed)
    R.release_readers()
    log(f"stage {name} done: {sum(s['ok'] for s in summaries)} ok, {sum(s['failed'] for s in summaries)} failed, "
        f"{sum(s['skipped'] for s in summaries)} skipped in this session")
    return 0, (time.perf_counter() - t0) / 3600


def main(argv=None) -> int:
    global _LOG_FILE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("e15", "e16", "all"), required=True)
    ap.add_argument("--pilot", action="store_true", help="pilot every cell and project; run nothing else")
    ap.add_argument("--max-hours", type=float, default=None, help="refuse a stage projected above this")
    ap.add_argument("--tasks", nargs="*", help="only these tasks (for checks)")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args(argv)
    (REPO_ROOT / "logs" / "D1").mkdir(parents=True, exist_ok=True)
    _LOG_FILE = REPO_ROOT / "logs" / "D1" / f"{args.stage}.log"
    cfg, tcfg = load_config(), load_task_config()
    hours_left = args.max_hours
    for name in (("e15", "e16") if args.stage == "all" else (args.stage,)):
        code, used = stage(name, args, cfg, tcfg, hours_left)
        if code:
            return code
        if hours_left is not None:
            hours_left = max(0.0, hours_left - used)
    return 0


if __name__ == "__main__":
    sys.exit(main())
