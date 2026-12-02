"""Run D4 (configs/d4_extension_8b.yaml) on Qwen3-8B Q8_0: the test of the reworded code tasks (D-068), E19 (budget
decomposition at 128K), the theta tuning on train data, P-A on E19's examples, and E20 (the final grid to 1M).
Resumable. Every rule: DEVIATIONS.md D-068 and D-069.

    python scripts/run_d4.py --stage wording --part train      # D-068's choice on the train split
    python scripts/run_d4.py --stage all --pilot                # pilot every cell that can be built now, project
    python scripts/run_d4.py --stage all --max-hours 60         # everything, in order
    python scripts/run_d4.py --stage e20 --max-hours 40         # one stage (wording, e19, tune, e19pa, e20)

Order and what each stage needs: wording (train, then test of the adopted wordings) -> e19 (needs the core set, i.e.
the wording test) -> tune (needs B* and L_eff from E19) -> e19pa (needs theta) -> e20 (needs all of them). Every derived
setting comes from scripts/d4_summary.py by the written rules; derived.json and the two derived method configurations
are written to results/E19_decomposition/ before E20 starts (configs/ would make the tree dirty mid-run).

Each stage pilots its missing cells (5 examples each), compares the pilot's prompt throughput with the D0 reference
(rule 5.5.4: more than 3x slower stops the run), projects its remaining hours and refuses to go on above what is left
of --max-hours. With --pilot, a stage whose settings are not derived yet is piloted with provisional settings
(B* 8,192, theta 0, maximum 24,576, every reworded task assumed retained), to project it; --representative pilots only
S2 multi-key, qa1, the code tasks and the external tasks and projects the rest from them.
A lost GPU exits with status 75: rerun the same command once the GPU is back. Output also goes to logs/D4/<stage>.log.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import d4_summary as D  # noqa: E402
from pcm.eval import runner as R  # noqa: E402
from pcm.runlog import JsonlLog, atomic_write_json, atomic_write_text  # noqa: E402
from pcm.tasks.common import load_task_config  # noqa: E402
from run_a4 import Session  # noqa: E402

EXIT_TOO_LONG, EXIT_SLOW, EXIT_WAIT = 3, 4, 6
STAGES = ("wording", "e19", "tune", "e19pa", "e20")
PROVISIONAL = {"bstar": 8192, "theta": 0.0, "max_budget": 24576}
REPRESENTATIVE = ("synth:S2_multikey", "babilong:qa1")   # with every code task and the external tasks
_LOG_FILE = None


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if _LOG_FILE is not None:
        with _LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d ") + line + "\n")


# ---------------------------------------------------------------- rows
class Rows:
    """Rows per experiment, by (method hash, task, length, split); re-read after each cell."""

    def __init__(self):
        self.cache: dict = {}

    def cell(self, c: dict, fresh: bool = False) -> list[dict]:
        if fresh or c["exp"] not in self.cache:
            by: dict = defaultdict(dict)
            for r in JsonlLog(REPO_ROOT / "results" / c["exp"] / "runs.jsonl").rows():
                by[(r["method_hash"], r["task"], r["length"], D.split_of(r))][r["id"]] = r
            self.cache[c["exp"]] = by
        return list(self.cache[c["exp"]].get((D.method_hash(c["mcfg"]), c["task"], c["length"], c["split"]), {}).values())


def stats(rows: list[dict]) -> dict:
    s = {"done": len(rows), "ok": 0, "failed": 0, "seconds": []}
    for r in rows:
        if r["status"] == "ok":
            s["ok"] += 1
            t = r.get("timings") or {}
            s["seconds"].append(max(t.get("total_s", 0.0), t.get("prepare_s", 0.0)))
        elif r["status"] == "failed":
            s["failed"] += 1
    return s


def bench_of(task: str) -> str:
    """Timing group of a task: synthetic and BABILong tasks share one per benchmark; a code task is its own group (the
    reworded tasks answer at length); an external task is its own group."""
    if task in D.EXTERNAL or task.startswith("code:"):
        return task
    return task.split(":")[0]


def group_of(c: dict) -> tuple:
    return (c["kind"], bench_of(c["task"]), c["length"], c["split"], tuple(sorted(c["params"].items())))


def representative(c: dict) -> bool:
    return c["task"] in REPRESENTATIVE or c["task"].startswith("code:") or c["task"] in D.EXTERNAL


def project(cells: list[dict], rows: Rows) -> dict:
    """Remaining seconds: a cell's own mean seconds per example, else the mean of the measured cells of the same kind,
    benchmark and length (a representative pilot), else unmeasured."""
    own, by_group = {}, defaultdict(list)
    for c in cells:
        s = stats(rows.cell(c))
        if s["seconds"]:
            sec = sum(s["seconds"]) / len(s["seconds"])
            own[id(c)] = (s, sec)
            by_group[group_of(c)].append(sec)
    total, per, unmeasured = 0.0, [], []
    for c in cells:
        s = stats(rows.cell(c))
        if id(c) in own:
            sec = own[id(c)][1]
            how = "own"
        else:
            g = by_group.get(group_of(c))
            if not g:
                unmeasured.append(f"{c['label']} {c['task']} {c['length']}")
                continue
            sec, how = sum(g) / len(g), "group"
        rem = sec * max(0, c["n"] - s["done"])
        total += rem
        per.append({"label": c["label"], "task": c["task"], "length": c["length"], "split": c["split"], "n": c["n"],
                    "done": s["done"], "failed": s["failed"], "seconds_per_example": round(sec, 3), "from": how,
                    "remaining_s": round(rem, 1)})
    return {"remaining_s": total, "remaining_h": total / 3600, "cells": per, "unmeasured": unmeasured}


def throughput_check(c: dict, cfg: dict, rows: Rows) -> dict | None:
    """Rule 5.5.4, as D3 (scripts/run_d3.throughput_check)."""
    from pcm.readers import reader_entry

    ok = [r for r in rows.cell(c) if r["status"] == "ok" and not r.get("reused_from")]
    tps = [x for x in ((r.get("timings") or {}).get("prompt_tok_per_s") for r in ok) if x]
    toks = [r.get("prompt_tokens") or 0 for r in ok]
    if not tps or statistics.median(toks) < int(cfg["throughput"]["min_prompt_tokens"]):
        return None
    ref_doc = json.loads((REPO_ROOT / cfg["throughput"]["reference"]).read_text(encoding="utf-8"))
    entry = reader_entry(cfg["_d3"]["readers"][cfg["reader"]])
    ref_key = entry.get("base", entry["key"])
    cells = ref_doc["readers"][ref_key]["cells"]
    med_tok = statistics.median(toks)
    near = min(cells, key=lambda k: abs(int(k) - med_tok))
    ref, med = float(cells[near]["prompt_tok_per_s"]), float(statistics.median(tps))
    return {"median_prompt_tok_per_s": med, "reference": ref, "reference_cell": int(near),
            "ratio": ref / med if med else float("inf"), "slow": med * float(cfg["throughput"]["stop_ratio"]) < ref}


# ---------------------------------------------------------------- running
def examples_of(c: dict, n: int, tcfg: dict) -> list[dict]:
    return R.load_examples(c["task"], c["length"], n, c["seed"], tcfg, split=c["split"])


def run_cells(cells: list[dict], cfg: dict, tcfg: dict, session: Session, rows: Rows, pilot: bool, retry_failed: bool,
              checks: dict) -> int:
    for c in cells:
        s = stats(rows.cell(c))
        done = s["done"] - (s["failed"] if retry_failed else 0)
        want = min(cfg["pilot_n"], c["n"]) if pilot else c["n"]
        if done >= want:
            continue
        examples = examples_of(c, want if pilot else c["n"], tcfg)  # a pilot reads only the examples it may run
        inst = session.method_for(c["mcfg"])
        R.run(c["mcfg"], c["task"], c["length"], None, seed=c["seed"], exp=c["exp"], pilot=pilot,
              pilot_n=max(0, want - done) if pilot else cfg["pilot_n"], retry_failed=retry_failed, examples=examples,
              method=inst, cfg=tcfg, log=log, answer_from=[e for e in D.exps(cfg)[2:] if e != c["exp"]])
        rows.cell(c, fresh=True)
        engine = getattr(inst, "engine", None)
        if engine is not None and hasattr(engine, "vram"):
            v = engine.vram()
            key = c["mcfg"]["name"]
            checks.setdefault("vram", {})[key] = max(v.get("peak_device_used_gib") or 0.0, checks.get("vram", {}).get(key, 0.0))
        if pilot:
            tp = throughput_check(c, cfg, rows)
            if tp is not None:
                checks.setdefault("throughput", {})[f"{c['mcfg']['name']} {c['task']} {c['length']}"] = tp
                if tp["slow"]:
                    log(f"STOP (rule 5.5.4): {c['mcfg']['name']} {c['task']} {c['length']}: {tp['median_prompt_tok_per_s']:.0f} "
                        f"prompt tok/s against {tp['reference']:.0f} in D0: more than {cfg['throughput']['stop_ratio']}x "
                        "slower, a CPU fallback")
                    return EXIT_SLOW
        inst = examples = None
        session.current = None
    return 0


# ---------------------------------------------------------------- stages
def contexts(cfg: dict) -> tuple[dict, dict]:
    from pcm.tasks.code.questions import load_code_config

    return load_task_config(), load_code_config()


def stage_cells(name: str, cfg: dict, args, provisional: bool) -> tuple[list[dict] | None, str]:
    """(cells, why none) for a stage, from the rows on disk; provisional settings stand in for missing ones in a pilot."""
    tcfg, ccfg = contexts(cfg)
    pool = D.Pool(cfg)
    if name == "wording":
        cells = []
        if args.part in (None, "train"):
            cells += D.cells_wording_train(cfg)
        if args.part in (None, "test"):
            test = D.cells_wording_test(cfg, pool)
            if not test and args.part == "test":
                return None, "no wording adopted yet (the train cells are incomplete or adopt nothing)"
            cells += test
        return cells, ""
    core = D.core_tasks(cfg, pool, tcfg, ccfg)
    if core is None:
        if not provisional:
            return None, "the core set is not readable yet: run the wording stage first"
        core = provisional_tasks(cfg, pool, cfg["core"])
    if name == "e19":
        return D.cells_e19(cfg, pool, core), ""
    le, bst = D.leff(cfg, pool, core), D.bstar(cfg, pool, core)
    if (le is None or bst is None) and not provisional:
        return None, "E19 is incomplete: B* and L_eff are not derived yet"
    b = bst["bstar"] if bst else PROVISIONAL["bstar"]
    mx = D.pa_max_budget(cfg, le) if le else PROVISIONAL["max_budget"]
    if name == "tune":
        return D.cells_tune(cfg, core, b, mx), ""
    th = D.theta_choice(cfg, pool, core, b, mx) if (le and bst) else None
    if th is None and not provisional:
        return None, "theta is not chosen yet: run the tune stage first"
    theta = th["theta"] if th else PROVISIONAL["theta"]
    if name == "e19pa":
        return D.cells_e19_pa(cfg, core, theta, mx), ""
    tasks = D.retained_list(cfg, pool, tcfg, ccfg)
    if tasks is None:
        tasks = provisional_tasks(cfg, pool, cfg["retained_candidates"])
    return D.cells_e20(cfg, pool, tasks, b, theta, mx), ""


def provisional_tasks(cfg: dict, pool, tasks: list[str]) -> list[str]:
    """For a pilot only: a reworded task in the adopted wording (else its first candidate), assumed retained."""
    out = []
    choice = D.wording_choice(cfg, pool)
    for t in tasks:
        if t in choice:
            out.append(choice[t].get("adopted") or f"{t}@{cfg['wording']['candidates'][0]}")
        else:
            out.append(t)
    return out


def write_derived(cfg: dict) -> dict:
    """results/E19_decomposition/derived.json and the two derived method configurations (copied to configs/ with the
    report; a test checks they are identical)."""
    tcfg, ccfg = contexts(cfg)
    d = D.derived(cfg, D.Pool(cfg), tcfg, ccfg)
    out = REPO_ROOT / "results" / cfg["e19"]["exp"]
    atomic_write_json(out / "derived.json", d)
    if d.get("bstar") and d.get("theta"):
        b = d["bstar"]["bstar"]
        th, mx = d["theta"]["theta"], d["pa_max_budget"]
        head = "# Derived by scripts/d4_summary.py from E19 and E19_tune rows (DEVIATIONS.md D-069); text form.\n"
        atomic_write_text(out / "configs" / "pcm_text_8b.yaml",
                          head + yaml.safe_dump(D.pt_config_8b(cfg, b), sort_keys=False, allow_unicode=True))
        atomic_write_text(out / "configs" / "pcm_adaptive_8b.yaml",
                          head + yaml.safe_dump(D.pa_config_8b(cfg, th, mx), sort_keys=False, allow_unicode=True))
    return d


def stage(name: str, args, cfg: dict, t_start: float) -> int:
    t0 = time.perf_counter()
    cells, why = stage_cells(name, cfg, args, provisional=args.pilot)
    if cells is None:
        log(f"stage {name}: {why}")
        return EXIT_WAIT
    if args.tasks:
        cells = [c for c in cells if c["task"] in args.tasks or D.base_task(c["task"]) in args.tasks]
    tcfg, _ = contexts(cfg)
    log(f"stage {name}{'/' + args.part if args.part else ''}: {len(cells)} cells{' (pilot only)' if args.pilot else ''}")
    session, checks, rows = Session(), {}, Rows()
    pilot_cells = [c for c in cells if representative(c)] if (args.pilot and args.representative) else cells
    code = run_cells(pilot_cells, cfg, tcfg, session, rows, True, False, checks)
    proj = project(cells, rows)
    proj.update({"stage": name, "part": args.part, "pilot_elapsed_s": round(time.perf_counter() - t0, 1), **checks})
    exp = cells[0]["exp"] if cells else cfg["e20"]["exp"]
    tag = name + (f"_{args.part}" if args.part else "") + ("_partial" if args.tasks else "") + ("_pilot" if args.pilot else "")
    JsonlLog(REPO_ROOT / "results" / exp / "projections.jsonl", id_field="timestamp_utc").append(
        {**proj, "tag": tag, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%S")})
    peak = max((checks.get("vram") or {}).values(), default=None)
    log(f"stage {name}: projected {proj['remaining_h']:.2f} h for what is left; peak device memory in the pilot "
        f"{peak if peak is None else round(peak, 2)} GiB" + (f"; not measured: {len(proj['unmeasured'])} cells" if proj["unmeasured"] else ""))
    if code or args.pilot:
        R.release_readers()
        return code
    limit = args.max_hours if args.max_hours is not None else float(cfg["ask_above_hours"])
    left = limit - (time.perf_counter() - t_start) / 3600
    if proj["remaining_h"] > left:
        log(f"stage {name} is projected at {proj['remaining_h']:.2f} h, above the {left:.2f} h left of --max-hours: "
            "rerun with a larger --max-hours")
        R.release_readers()
        return EXIT_TOO_LONG
    code = run_cells(cells, cfg, tcfg, session, rows, False, args.retry_failed, checks)
    R.release_readers()
    log(f"stage {name} done in {(time.perf_counter() - t0) / 3600:.2f} h")
    return code


def main(argv=None) -> int:
    global _LOG_FILE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES + ("all",), required=True)
    ap.add_argument("--part", choices=("train", "test"), default=None, help="wording only")
    ap.add_argument("--pilot", action="store_true", help="pilot every cell and project; run nothing else")
    ap.add_argument("--representative", action="store_true",
                    help="with --pilot: pilot only S2 multi-key, qa1, the code tasks and the external tasks; the other "
                         "cells are projected from the same kind, benchmark, length and settings")
    ap.add_argument("--max-hours", type=float, default=None, help="refuse what is projected above this (all stages)")
    ap.add_argument("--tasks", nargs="*", help="only these tasks (checks)")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args(argv)
    if args.part and args.stage != "wording":
        ap.error("--part is for --stage wording")
    (REPO_ROOT / "logs" / "D4").mkdir(parents=True, exist_ok=True)
    _LOG_FILE = REPO_ROOT / "logs" / "D4" / f"{args.stage}.log"
    cfg = D.load_config()
    t_start = time.perf_counter()
    for name in (STAGES if args.stage == "all" else (args.stage,)):
        if name == "e20" and not args.pilot:
            d = write_derived(cfg)
            log(f"derived: core {d.get('core')}, B* {(d.get('bstar') or {}).get('bstar')}, L_eff (reader) "
                f"{((d.get('leff') or {}).get('reader') or {}).get('leff')}, theta {(d.get('theta') or {}).get('theta')}")
        code = stage(name, args, cfg, t_start)
        if code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
