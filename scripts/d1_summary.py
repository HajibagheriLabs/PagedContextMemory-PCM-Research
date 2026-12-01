"""D1 summary: E15 (engine bridge, Gate G4) and E16 (vendor YaRN recipe), read as D-061 fixes.

Reads results/E15_bridge, results/E16_vendor_yarn and Phase A's rows (E0_floor, E6_kv, E2_dense), re-scores every
prediction with the current scorer, and writes results/D1_bridge/summary.json and tables.md.

Usage: python scripts/d1_summary.py
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from pcm.eval import metrics  # noqa: E402
from pcm.eval.runner import load_examples, make_method, method_hash  # noqa: E402
from pcm.runlog import atomic_write_json, atomic_write_text  # noqa: E402
from pcm.tasks.common import load_task_config  # noqa: E402
from run_a4 import read_rows  # noqa: E402
import run_d1  # noqa: E402

OUT = REPO_ROOT / "results" / "D1_bridge"
N_RESAMPLES, SEED = 10_000, 0


def by_example(exp: str, mhash: str, length: str) -> dict:
    return {r["example_id"]: r for r in read_rows(REPO_ROOT / "results" / exp)
            if r["method_hash"] == mhash and r["length"] == length}


def family_of(cfg: dict, task: str) -> str:
    return next(f for f, ts in cfg["families"].items() if task in ts)


def pct(x):
    return None if x is None else round(100 * x, 1)


def diff_stats(pairs: list[dict]) -> dict:
    a = [p["score_new"] for p in pairs]
    b = [p["score_ref"] for p in pairs]
    d = metrics.paired_bootstrap(a, b, N_RESAMPLES, SEED)
    ident = sum(p["identical"] for p in pairs)
    return {"n": len(pairs), "identical": ident, "identical_rate": ident / len(pairs) if pairs else None,
            "acc_new": sum(a) / len(a) if a else None, "acc_ref": sum(b) / len(b) if b else None,
            "diff": d["diff"], "lo": d["lo"], "hi": d["hi"], "ci_contains_0": None if d["lo"] is None else d["lo"] <= 0 <= d["hi"]}


def examples_for(task: str, length: str, n: int, tcfg: dict, cache: dict) -> dict:
    key = (task, length, n)
    if key not in cache:
        cache[key] = {e["id"]: e for e in load_examples(task, length, n, 0, tcfg)}
    return cache[key]


def e15(cfg: dict, tcfg: dict, ex_cache: dict) -> dict:
    ms = run_d1.e15_methods(cfg)
    n = int(cfg["e15"]["n"])
    out = {"engines": {}}
    rescore_mismatch = Counter()
    for engine in cfg["e15"]["engines"]:
        pairs, unmatched, missing = [], Counter(), Counter()
        for cond, spec in cfg["e15"]["conditions"].items():
            pa = cfg["phase_a"][spec["phase_a"]]
            L = spec["length"]
            ref = by_example(pa["exp"], pa["hash"], L)
            new = by_example(cfg["e15"]["exp"], method_hash(ms[(cond, engine)]), L)
            for task in cfg["tasks"]:
                exs = examples_for(task, L, n, tcfg, ex_cache)
                fam = family_of(cfg, task)
                for eid, ex in exs.items():
                    r, p = new.get(eid), ref.get(eid)
                    if r is None or p is None or p.get("status") != "ok":
                        missing[fam] += 1
                        continue
                    if r["status"] == "ok":
                        match = (r.get("hf_prompt_sha") == p.get("prompt_sha")) if spec["phase_a"] == "pcm_text" \
                            else (r["prompt_tokens"] == p["prompt_tokens"])
                        if not match:
                            unmatched[fam] += 1
                            continue
                    s_ref = metrics.score(p["prediction"], ex)
                    if p.get("score") is not None and float(p["score"]) != s_ref:
                        rescore_mismatch[f"{pa['exp']}:{task}"] += 1
                    ok = r["status"] == "ok"
                    pairs.append({"family": fam, "condition": cond, "task": task, "id": eid, "status": r["status"],
                                  "identical": ok and r["prediction"] == p["prediction"],
                                  "score_new": metrics.score(r["prediction"], ex) if ok else 0.0, "score_ref": s_ref,
                                  "pred_new": r.get("prediction"), "pred_ref": p["prediction"],
                                  "seconds": (r.get("timings") or {}).get("total_s")})
        fams = {}
        for fam in cfg["families"]:
            fp = [p for p in pairs if p["family"] == fam]
            n_rows = len(fp) + unmatched[fam]
            fams[fam] = {**diff_stats(fp), "unmatched_prompts": unmatched[fam], "missing": missing[fam],
                         "unmatched_share": unmatched[fam] / n_rows if n_rows else None,
                         "by_condition": {c: diff_stats([p for p in fp if p["condition"] == c]) for c in cfg["e15"]["conditions"]},
                         "disagreements": [{k: p[k] for k in ("condition", "task", "id", "score_ref", "score_new", "pred_ref", "pred_new")}
                                           for p in sorted((p for p in fp if not p["identical"]), key=lambda p: (p["condition"], p["id"]))][:20]}
        tasks = {f"{c}|{t}": diff_stats([p for p in pairs if p["condition"] == c and p["task"] == t])
                 for c in cfg["e15"]["conditions"] for t in cfg["tasks"]}
        secs = [p["seconds"] for p in pairs if p["seconds"]]
        out["engines"][engine] = {"reader": cfg["e15"]["engines"][engine], "families": fams, "tasks": tasks,
                                  "failed": sum(p["status"] != "ok" for p in pairs),
                                  "seconds_per_example": sum(secs) / len(secs) if secs else None}
    b = out["engines"]["bf16"]["families"]
    readable = all((f["unmatched_share"] or 0) <= 0.01 for f in b.values())
    passes = readable and all(f["ci_contains_0"] and f["identical_rate"] >= 0.85 for f in b.values())
    out["gate_g4"] = {"readable": readable, "passes": passes if readable else None,
                      "rule": "BF16; per family (S2, BABILong; both conditions pooled): paired-difference interval contains 0 "
                              "and identical-answer rate >= 0.85 (D-061)"}
    out["phase_a_rescore_mismatches"] = dict(rescore_mismatch)
    return out


def e16(cfg: dict, tcfg: dict, ex_cache: dict) -> dict:
    e = cfg["e16"]
    m_new = run_d1.e16_method(cfg)
    m_ref = cfg["phase_a"][e["phase_a"]]
    L, n = e["length"], int(e["n"])
    new = by_example(e["exp"], method_hash(m_new), L)
    ref = by_example(m_ref["exp"], m_ref["hash"], L)
    pt = by_example("E6_kv", cfg["phase_a"]["pcm_text"]["hash"], L)
    inst = make_method(m_new)
    pairs, over, unmatched, missing = [], [], 0, 0
    for task in cfg["tasks"]:
        exs = examples_for(task, L, n, tcfg, ex_cache)
        for eid, ex in exs.items():
            r, p, q = new.get(eid), ref.get(eid), pt.get(eid)
            if r is None or p is None:
                missing += 1
                continue
            if r["status"] == "ok" and r["prompt_tokens"] != p["prompt_tokens"]:
                unmatched += 1
                continue
            budget = inst.max_new(ex)
            if r["prompt_tokens"] and r["prompt_tokens"] + budget > int(e["validated_tokens"]):
                over.append(r["prompt_tokens"] + budget - int(e["validated_tokens"]))
            ok = r["status"] == "ok"
            pairs.append({"family": family_of(cfg, task), "task": task, "id": eid, "status": r["status"],
                          "identical": ok and r["prediction"] == p["prediction"],
                          "score_new": metrics.score(r["prediction"], ex) if ok else 0.0,
                          "score_ref": metrics.score(p["prediction"], ex),
                          "score_pt": None if q is None else metrics.score(q["prediction"], ex),
                          "pred_new": r.get("prediction"), "pred_ref": p["prediction"],
                          "seconds": (r.get("timings") or {}).get("total_s"), "peak_reserved": r.get("peak_reserved_gib"),
                          "peak_alloc": r.get("peak_vram_gib")})
    fams = {}
    for fam in cfg["families"]:
        fp = [p for p in pairs if p["family"] == fam]
        both = [p for p in fp if p["score_pt"] is not None]
        pt_vs_e2 = metrics.paired_bootstrap([p["score_pt"] for p in both], [p["score_ref"] for p in both], N_RESAMPLES, SEED)
        pt_vs_e16 = metrics.paired_bootstrap([p["score_pt"] for p in both], [p["score_new"] for p in both], N_RESAMPLES, SEED)
        changed = (pt_vs_e2["diff"] is not None and pt_vs_e16["diff"] is not None
                   and ((pt_vs_e2["diff"] > 0) != (pt_vs_e16["diff"] > 0) or pt_vs_e2["excludes_0"] != pt_vs_e16["excludes_0"]))
        fams[fam] = {**diff_stats(fp), "pt_minus_m1_e2": pt_vs_e2, "pt_minus_m1_e16": pt_vs_e16,
                     "acc_pt": sum(p["score_pt"] for p in both) / len(both) if both else None,
                     "h1_reading_changes": changed,
                     "examples": [{k: p[k] for k in ("task", "id", "score_ref", "score_new", "pred_ref", "pred_new")}
                                  for p in fp if not p["identical"]][:10]}
    tasks = {t: diff_stats([p for p in pairs if p["task"] == t]) for t in cfg["tasks"]}
    secs = [p["seconds"] for p in pairs if p["seconds"]]
    peaks = [p["peak_reserved"] for p in pairs if p["peak_reserved"]]
    alloc = [p["peak_alloc"] for p in pairs if p["peak_alloc"]]
    a8 = __import__("json").loads((REPO_ROOT / "results" / "A8_local" / "summary.json").read_text(encoding="utf-8"))
    ecl = {f: {"a8_ecl": a8["ecl90"][f"M1|{f}"]["ecl"], "stopped_at": a8["ecl90"][f"M1|{f}"]["stopped_at"],
               "can_change": False, "why": "M1's curve stops at or below 32K, where it is the native run; E16 changes 128K only"}
           for f in ("S2", "BABILong")}
    for f in ecl:
        stop = (ecl[f]["stopped_at"] or {}).get("length")
        ecl[f]["can_change"] = stop in ("64k", "128k", None)
    return {"pairs": len(pairs), "unmatched_prompts": unmatched, "missing": missing,
            "failed": sum(p["status"] != "ok" for p in pairs),
            "over_validated": {"count": len(over), "max_tokens_over": max(over) if over else 0},
            "families": fams, "tasks": tasks, "ecl90_m1": ecl,
            "seconds_per_example": sum(secs) / len(secs) if secs else None,
            "peak_reserved_gib": max(peaks) if peaks else None, "peak_allocated_gib": max(alloc) if alloc else None}


def tables(s: dict) -> str:
    L = ["# D1 summary (E15 engine bridge, E16 vendor YaRN)", ""]
    g = s["e15"]["gate_g4"]
    L += [f"Gate G4: {'PASS' if g['passes'] else ('FAIL' if g['passes'] is False else 'not readable')} ({g['rule']})", ""]
    for engine, e in s["e15"]["engines"].items():
        L += [f"## E15, {engine} ({e['reader']})", "",
              "| Family | Pairs | Identical | Acc. Phase A | Acc. llama.cpp | Difference [95% CI] | Unmatched prompts |",
              "|---|---|---|---|---|---|---|"]
        for fam, f in e["families"].items():
            L.append(f"| {fam} | {f['n']} | {f['identical']} ({pct(f['identical_rate'])}%) | {pct(f['acc_ref'])} | {pct(f['acc_new'])} | "
                     f"{pct(f['diff']):+.1f} [{pct(f['lo']):+.1f}, {pct(f['hi']):+.1f}] | {f['unmatched_prompts']} |")
        L += ["", "| Condition / task | Pairs | Identical | Acc. Phase A | Acc. llama.cpp | Difference [95% CI] |", "|---|---|---|---|---|---|"]
        for k, t in e["tasks"].items():
            if t["n"]:
                L.append(f"| {k} | {t['n']} | {t['identical']} | {pct(t['acc_ref'])} | {pct(t['acc_new'])} | "
                         f"{pct(t['diff']):+.1f} [{pct(t['lo']):+.1f}, {pct(t['hi']):+.1f}] |")
        L.append("")
    if s.get("e16") and s["e16"]["pairs"]:
        e = s["e16"]
        L += ["## E16 (M1 at 128K, original 32,768) against E2 (original 40,960)", "",
              "| Family | Pairs | Acc. E2 | Acc. E16 | E16 - E2 [95% CI] | P-T - M1 with E2 | P-T - M1 with E16 | H1 reading changes |",
              "|---|---|---|---|---|---|---|---|"]
        for fam, f in e["families"].items():
            a, b = f["pt_minus_m1_e2"], f["pt_minus_m1_e16"]
            L.append(f"| {fam} | {f['n']} | {pct(f['acc_ref'])} | {pct(f['acc_new'])} | {pct(f['diff']):+.1f} [{pct(f['lo']):+.1f}, {pct(f['hi']):+.1f}] | "
                     f"{pct(a['diff']):+.1f} [{pct(a['lo']):+.1f}, {pct(a['hi']):+.1f}] | {pct(b['diff']):+.1f} [{pct(b['lo']):+.1f}, {pct(b['hi']):+.1f}] | "
                     f"{'yes' if f['h1_reading_changes'] else 'no'} |")
        L += ["", f"Prompts plus answers above 131,072 tokens: {e['over_validated']['count']} (max {e['over_validated']['max_tokens_over']} over).", ""]
    return "\n".join(L) + "\n"


def main() -> None:
    from pcm.env import collect_env

    cfg, tcfg = run_d1.load_config(), load_task_config()
    ex_cache: dict = {}
    s = {"env": collect_env(), "e15": e15(cfg, tcfg, ex_cache)}
    s["e16"] = e16(cfg, tcfg, ex_cache)
    commits = defaultdict(Counter)
    for exp in (cfg["e15"]["exp"], cfg["e16"]["exp"]):
        d = REPO_ROOT / "results" / exp
        if d.is_dir():
            for r in read_rows(d):
                commits[exp][f"{r['git_commit'][:7]}{'-dirty' if r['git_dirty'] else ''}|{r['status']}"] += 1
    s["commits"] = {k: dict(v) for k, v in commits.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(OUT / "summary.json", s)
    atomic_write_text(OUT / "tables.md", tables(s))
    print(tables(s))
    print(s["commits"])


if __name__ == "__main__":
    main()
