"""D1 diagnostic after Gate G4 (D-062; exploratory, decides nothing).

E15 compares llama.cpp (BF16 weights, activations in float32, f16 KV cache) with Phase A's HF stack (bfloat16 weights
and activations). Where their answers differ, which one does the model's float32 computation side with? For every
BF16 E15 pair whose answers differ, and every `control_every`-th identical pair, the same prompts are answered again on
the HF stack: (1) with Phase A's configuration unchanged (bf16: does Phase A still reproduce?), (2) with the reader in
float32 (`reader_dtype`; the embedder and so the page selection unchanged).

    python scripts/d1_diagnose.py            # run (resumable), then write results/D1_bridge/diagnostic.json
    python scripts/d1_diagnose.py --report   # only the summary of rows already written
"""
from __future__ import annotations

import argparse
import copy
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from pcm.eval import metrics  # noqa: E402
from pcm.eval import runner as R  # noqa: E402
from pcm.runlog import atomic_write_json  # noqa: E402
from pcm.tasks.common import load_task_config  # noqa: E402
from run_a4 import Session, read_rows  # noqa: E402
import run_d1  # noqa: E402


def selection(cfg: dict) -> dict:
    """(condition, task) -> sorted example indices: every discordant BF16 pair, and every k-th identical one."""
    ms = run_d1.e15_methods(cfg)
    k = int(cfg["diagnostic"]["control_every"])
    out = {}
    for cond, spec in cfg["e15"]["conditions"].items():
        pa = cfg["phase_a"][spec["phase_a"]]
        ref = {r["example_id"]: r for r in read_rows(REPO_ROOT / "results" / pa["exp"])
               if r["method_hash"] == pa["hash"] and r["length"] == spec["length"]}
        new = [r for r in read_rows(REPO_ROOT / "results" / cfg["e15"]["exp"])
               if r["method_hash"] == R.method_hash(ms[(cond, "bf16")]) and r["status"] == "ok"]
        by_task = defaultdict(list)
        for r in sorted(new, key=lambda r: (r["task"], r["index"])):
            by_task[r["task"]].append((r["index"], r["prediction"] != ref[r["example_id"]]["prediction"]))
        for task, items in by_task.items():
            same = [i for i, d in items if not d]
            out[(cond, task)] = sorted({i for i, d in items if d} | set(same[::k]))
    return out


def methods(cfg: dict) -> dict:
    out = {}
    for cond, spec in cfg["e15"]["conditions"].items():
        base = cfg["phase_a"][spec["phase_a"]]["config"]
        fp32 = copy.deepcopy(base)
        fp32["name"] = f"{base['name']}-hf-{cfg['diagnostic']['reader_dtype']}"
        fp32["reader_dtype"] = cfg["diagnostic"]["reader_dtype"]
        out[(cond, "hf_bf16")] = copy.deepcopy(base)
        out[(cond, "hf_fp32")] = fp32
    return out


def run(cfg: dict, tcfg: dict) -> None:
    sel = selection(cfg)
    exp = cfg["diagnostic"]["exp"]
    session = Session()
    for variant in ("hf_bf16", "hf_fp32"):
        for cond, spec in cfg["e15"]["conditions"].items():
            m = methods(cfg)[(cond, variant)]
            inst = session.method_for(m)
            for task in cfg["tasks"]:
                idx = sel.get((cond, task), [])
                if not idx:
                    continue
                examples = R.load_examples(task, spec["length"], int(cfg["e15"]["n"]), cfg["seed"], tcfg)
                R.run(m, task, spec["length"], None, seed=cfg["seed"], exp=exp, examples=examples, indices=idx,
                      method=inst, cfg=tcfg, log=run_d1.log)
            inst = None
            session.current = None
    R.release_readers()


def report(cfg: dict, tcfg: dict) -> dict:
    sel = selection(cfg)
    ms15 = run_d1.e15_methods(cfg)
    md = methods(cfg)
    exp = cfg["diagnostic"]["exp"]
    diag = read_rows(REPO_ROOT / "results" / exp)
    out = {"groups": {}, "commits": dict(Counter(f"{r['git_commit'][:7]}{'-dirty' if r['git_dirty'] else ''}" for r in diag))}
    rows = []
    for cond, spec in cfg["e15"]["conditions"].items():
        pa = cfg["phase_a"][spec["phase_a"]]
        L = spec["length"]
        src = {
            "phase_a": {r["example_id"]: r for r in read_rows(REPO_ROOT / "results" / pa["exp"]) if r["method_hash"] == pa["hash"] and r["length"] == L},
            "llamacpp": {r["example_id"]: r for r in read_rows(REPO_ROOT / "results" / cfg["e15"]["exp"]) if r["method_hash"] == R.method_hash(ms15[(cond, "bf16")])},
            "hf_bf16": {r["example_id"]: r for r in diag if r["method_hash"] == R.method_hash(md[(cond, "hf_bf16")]) and r["length"] == L},
            "hf_fp32": {r["example_id"]: r for r in diag if r["method_hash"] == R.method_hash(md[(cond, "hf_fp32")]) and r["length"] == L},
        }
        for task in cfg["tasks"]:
            exs = {e["index"]: e for e in R.load_examples(task, L, int(cfg["e15"]["n"]), cfg["seed"], tcfg)}
            for i in sel.get((cond, task), []):
                ex = exs[i]
                got = {k: v.get(ex["id"]) for k, v in src.items()}
                if any(g is None or g.get("status") != "ok" for g in got.values()):
                    continue
                p = {k: g["prediction"] for k, g in got.items()}
                rows.append({"condition": cond, "task": task, "family": run_d1_family(cfg, task), "id": ex["id"],
                             "discordant": p["phase_a"] != p["llamacpp"], **{f"pred_{k}": v for k, v in p.items()},
                             **{f"score_{k}": metrics.score(v, ex) for k, v in p.items()},
                             "same_prompt": got["hf_fp32"].get("hf_prompt_sha") == got["hf_bf16"].get("hf_prompt_sha")})
    for disc in (True, False):
        for fam in list(cfg["families"]) + ["all"]:
            g = [r for r in rows if r["discordant"] == disc and (fam == "all" or r["family"] == fam)]
            if not g:
                continue
            c = Counter()
            for r in g:
                c["hf_bf16_reproduces_phase_a"] += r["pred_hf_bf16"] == r["pred_phase_a"]
                c["fp32_equals_llamacpp"] += r["pred_hf_fp32"] == r["pred_llamacpp"]
                c["fp32_equals_phase_a"] += r["pred_hf_fp32"] == r["pred_phase_a"]
                c["fp32_equals_neither"] += r["pred_hf_fp32"] not in (r["pred_llamacpp"], r["pred_phase_a"])
            acc = {k: sum(r[f"score_{k}"] for r in g) / len(g) for k in ("phase_a", "llamacpp", "hf_bf16", "hf_fp32")}
            out["groups"][f"{'discordant' if disc else 'identical_control'}|{fam}"] = {"n": len(g), **dict(c), "accuracy": acc,
                                                                                     "same_prompt": sum(r["same_prompt"] for r in g)}
    out["examples"] = [r for r in rows if r["discordant"]][:40]
    atomic_write_json(REPO_ROOT / "results" / "D1_bridge" / "diagnostic.json", out)
    return out


def run_d1_family(cfg: dict, task: str) -> str:
    return next(f for f, ts in cfg["families"].items() if task in ts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    cfg, tcfg = run_d1.load_config(), load_task_config()
    if not args.report:
        run(cfg, tcfg)
    out = report(cfg, tcfg)
    for k, v in out["groups"].items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "accuracy"},
              {kk: round(vv, 3) for kk, vv in v["accuracy"].items()})
    print(out["commits"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
