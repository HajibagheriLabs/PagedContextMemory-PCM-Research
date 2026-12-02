"""How D3 is read (configs/d3_readers.yaml; DEVIATIONS.md D-065): method configurations, cells, pairing, floors,
Gates G5, G6 and G7, the consumer-hardware variant; and the summary of E17 and E18.

    python scripts/d3_summary.py        # results/D3_readers/summary.json and tables.md

scripts/run_d3.py builds its methods and reads its stopping gates through this module, so the rules that stop a run
are the rules the report reads. Every number of reports/D3_readers.md comes from summary.json.
"""
from __future__ import annotations

import copy
import sys
from collections import defaultdict
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pcm.eval import metrics as M  # noqa: E402
from pcm.runlog import JsonlLog, atomic_write_json, atomic_write_text  # noqa: E402
from pcm.tasks.common import load_task_config  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "d3_readers.yaml"
OUT = REPO_ROOT / "results" / "D3_readers"
EPS = 1e-9  # accuracies are k/n: compare with a float tolerance (metrics.ECL_EPS in Phase A)


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- methods and cells
def kind_name(kind: str, task: str) -> str:
    """'pt' and 'oracle' have a text and a code form; the task decides."""
    code = task.startswith("code:")
    if kind == "pt":
        return "pt_code" if code else "pt_text"
    if kind == "oracle":
        return "oracle_code" if code else "oracle_text"
    return kind


def method_config(cfg: dict, kind: str, reader: str, ctx: str, task: str) -> dict:
    """The method configuration of a cell: common block, the kind's block, the reader, window = server context."""
    block = copy.deepcopy(cfg["kinds"][kind_name(kind, task)])
    prefix = block.pop("prefix")
    size = int(cfg["contexts"][ctx])
    key = cfg["readers"][reader]
    m = copy.deepcopy(cfg["common"])
    m.update(block)
    m.update({"name": f"{prefix}-{reader}-c{size // 1024}k", "reader": key, "window": size,
              "backend": {**cfg["backend"], "reader": key, "ctx_size": size}})
    return m


def method_hash(mcfg: dict) -> str:
    from pcm.eval.runner import method_hash as h

    return h(mcfg)


def tasks_of(cfg: dict, spec) -> list[str]:
    return list(cfg["task_sets"][spec]) if isinstance(spec, str) else list(spec)


def _cell(cfg, exp, stage, reader, kind, task, length, ctx, n, requires=None) -> dict:
    return {"exp": exp, "stage": stage, "reader": reader, "kind": kind, "task": task, "length": length, "ctx": ctx,
            "n": int(n), "requires": requires, "mcfg": method_config(cfg, kind, reader, ctx, task),
            "label": f"{stage}/{kind}/{reader}"}


def family_of(cfg: dict, task: str) -> str:
    return next(f for f, ts in cfg["gates"]["families"].items() if task in ts)


def with_retained(cfg: dict, tasks: list[str], spec, reader: str, only_retained: bool = False) -> list[tuple[str, dict | None]]:
    """(task, requirement): the core set and its text part add S3 3-hop for a reader whose S3 family passes its floor.
    only_retained (D-066, after G6 failed): every task runs only for a reader whose family of the task passes its floor."""
    out = [(t, {"family": family_of(cfg, t), "reader": reader} if only_retained else None) for t in tasks]
    if spec in ("core", "core_text"):
        for t, fam in (cfg.get("retained_only") or {}).items():
            if t not in tasks:
                out.append((t, {"family": fam, "reader": reader}))
    return out


def cells_e17(cfg: dict, stage: str) -> list[dict]:
    st, exp = cfg["e17"][stage], cfg["e17"]["exp"]
    return [_cell(cfg, exp, f"e17s{stage[-1]}", reader, c["kind"], task, c["length"], c["ctx"], cfg["n"])
            for reader in st["readers"] for c in st["cells"] for task in tasks_of(cfg, c["tasks"])]


def cells_e18(cfg: dict, part: str | None = None) -> list[dict]:
    """E18 cells in run order: floors (8K), curves (16K, 32K), validity (128K), the context check."""
    e, exp = cfg["e18"], cfg["e18"]["exp"]
    out = []
    if part in (None, "floors"):
        f = e["floors"]
        for reader in f["readers"]:
            skip = set(tasks_of(cfg, f["from_e17"][reader])) if reader in (f.get("from_e17") or {}) else set()
            out += [_cell(cfg, exp, "floors", reader, "native", t, f["length"], f["ctx"], cfg["n"])
                    for t in tasks_of(cfg, f["tasks"]) if t not in skip]
    if part in (None, "curves"):
        c = e["curves"]
        for reader in c["readers"]:
            for length in c["lengths"]:
                out += [_cell(cfg, exp, "curves", reader, "native", t, length, c["ctx"], cfg["n"], req)
                        for t, req in with_retained(cfg, tasks_of(cfg, c["tasks"]), c["tasks"], reader,
                                                    bool(c.get("only_retained")))]
    if part in (None, "validity"):
        v = e["validity"]
        for c in v["cells"]:
            out += [_cell(cfg, exp, "validity", v["reader"], c["kind"], t, v["length"], c["ctx"], cfg["n"], req)
                    for t, req in with_retained(cfg, tasks_of(cfg, c["tasks"]), c["tasks"], v["reader"])]
    if part in (None, "ctx_check"):
        k = e["ctx_check"]
        out += [_cell(cfg, exp, "ctx_check", k["reader"], "native", t, k["length"], k["ctx"], k["n"])
                for t in k["tasks"]]
    return out


def floor_cell_source(cfg: dict, reader: str, task: str) -> str:
    """Experiment that holds a reader's native 8K rows of a task (the 8B's E17 tasks live in E17)."""
    f = cfg["e18"]["floors"]
    if reader in (f.get("from_e17") or {}) and task in tasks_of(cfg, f["from_e17"][reader]):
        return cfg["e17"]["exp"]
    return cfg["e18"]["exp"]


# ---------------------------------------------------------------- rows
class Pool:
    """Last row per id of the D3 experiments, indexed by (method hash, task, length) -> {example_id: row}."""

    def __init__(self, cfg: dict, exps: list[str] | None = None):
        self.cells: dict = defaultdict(dict)
        self.by_id: dict = {}
        for exp in exps or [cfg["e17"]["exp"], cfg["e18"]["exp"]]:
            last: dict = {}
            for r in JsonlLog(REPO_ROOT / "results" / exp / "runs.jsonl").rows():
                last[r["id"]] = r
            for r in last.values():
                self.by_id[r["id"]] = r
                self.cells[(r["method_hash"], r["task"], r["length"])][r["example_id"]] = r

    def cell(self, mcfg: dict, task: str, length: str) -> dict:
        return self.cells.get((method_hash(mcfg), task, length), {})


def score_of(r: dict) -> float | None:
    """ok: its score; failed: 0 (a failure is never dropped silently, D-065 item 5); skipped: None (left out)."""
    if r["status"] == "ok":
        return float(r["score"])
    if r["status"] == "failed":
        return 0.0
    return None


def cluster_of(r: dict) -> str:
    """Rule 5.5.6: the questions of one code document (same length) form one cluster; other examples their own."""
    if r.get("benchmark") == "code":
        return f"code:{r['length']}:{int(r['index'])}"
    return f"{r['task']}:{r['length']}:{r['example_id']}"


def complete(rows: dict, n: int) -> bool:
    return len(rows) >= n


def first_n(rows: dict, n: int) -> dict:
    """The rows of the first n examples (by index), so a cell run with more examples is read on the same ones."""
    keep = sorted(rows.values(), key=lambda r: (r.get("index") is None, r.get("index") or 0, r["example_id"]))[:n]
    return {r["example_id"]: r for r in keep}


def bs(cfg: dict) -> dict:
    b = cfg["gates"]["bootstrap"]
    return {"n_resamples": int(b["resamples"]), "seed": int(b["seed"]), "ci": float(b["ci"])}


def accuracy(cfg: dict, rows: dict) -> dict:
    vals, cl = [], []
    for r in rows.values():
        s = score_of(r)
        if s is not None:
            vals.append(s)
            cl.append(cluster_of(r))
    out = M.cluster_bootstrap(vals, cl, **bs(cfg))
    out.update({"rows": len(rows), "skipped": sum(r["status"] == "skipped" for r in rows.values()),
                "failed": sum(r["status"] == "failed" for r in rows.values())})
    return out


def at_budget(pool: Pool, rows: dict) -> float | None:
    """Share of answered rows that stopped at the answer budget (a reused answer takes its source row's stop)."""
    k = n = 0
    for r in rows.values():
        if r["status"] != "ok":
            continue
        src = pool.by_id.get(r.get("reused_from")) if r.get("reused_from") else r
        stop = ((src or r).get("timings") or {}).get("stop")
        n += 1
        k += stop == "length"
    return k / n if n else None


def pairs(rows_a: dict, rows_b: dict) -> tuple[list[float], list[float], list[str], list[bool]]:
    """Scores of a and b on the examples both have and neither skipped (sorted ids), clusters, identical answers."""
    a, b, cl, same = [], [], [], []
    for ex in sorted(set(rows_a) & set(rows_b)):
        sa, sb = score_of(rows_a[ex]), score_of(rows_b[ex])
        if sa is None or sb is None:
            continue
        a.append(sa)
        b.append(sb)
        cl.append(cluster_of(rows_a[ex]))
        same.append(rows_a[ex]["status"] == "ok" and rows_b[ex]["status"] == "ok"
                    and (rows_a[ex].get("prediction") or "") == (rows_b[ex].get("prediction") or ""))
    return a, b, cl, same


def paired(cfg: dict, a: list, b: list, cl: list, same: list) -> dict:
    out = M.paired_cluster_bootstrap(a, b, cl, **bs(cfg))
    out["identical"] = (sum(same) / len(same)) if same else None
    return out


# ---------------------------------------------------------------- chance, floors
def chance(task: str, tcfg: dict, ccfg: dict) -> float:
    bench, name = task.split(":")
    if bench == "synth":
        return float(tcfg["synth"]["tasks"][name]["chance"])
    if bench == "code":
        return float(ccfg["tasks"][name]["chance"])
    return float(tcfg[bench]["chance"][name])


def task_threshold(cfg: dict, task: str, tcfg: dict, ccfg: dict) -> float:
    """D-027: 50% if chance is 0, else min(50%, 2 x chance)."""
    f = cfg["gates"]["floor"]
    c = chance(task, tcfg, ccfg)
    return min(f["pass_accuracy"], f["pass_chance_multiple"] * c) if c > 0 else f["pass_accuracy"]


def floors(cfg: dict, pool: Pool, reader: str, tcfg: dict, ccfg: dict) -> dict:
    """Per family at native 8K for a reader: accuracy, threshold, pass (D-027), or incomplete."""
    f = cfg["e18"]["floors"]
    out = {}
    for fam, tasks in cfg["gates"]["families"].items():
        per = {}
        ok = True
        for t in tasks:
            rows = pool.cell(method_config(cfg, "native", reader, f["ctx"], t), t, f["length"])
            if not complete(rows, cfg["n"]):
                ok = False
                per[t] = {"rows": len(rows)}
                continue
            rows = first_n(rows, cfg["n"])
            acc = accuracy(cfg, rows)
            per[t] = {"accuracy": acc["mean"], "lo": acc["lo"], "hi": acc["hi"], "n": acc["n"],
                      "chance": chance(t, tcfg, ccfg), "threshold": task_threshold(cfg, t, tcfg, ccfg),
                      "passes": acc["mean"] + EPS >= task_threshold(cfg, t, tcfg, ccfg)}
        if not ok:
            out[fam] = {"complete": False, "tasks": per}
            continue
        a = sum(p["accuracy"] for p in per.values()) / len(per)
        th = sum(p["threshold"] for p in per.values()) / len(per)
        ch = sum(p["chance"] for p in per.values()) / len(per)
        ecl_floor = max(float(tcfg["metrics"]["ecl_floor_min"]), 2 * ch)  # ECL90's absolute floor (section 3)
        out[fam] = {"complete": True, "accuracy": a, "threshold": th, "chance": ch, "passes": a + EPS >= th,
                    "ecl_floor": ecl_floor, "tasks": per}
    return out


def retained(cfg: dict, pool: Pool, reader: str, family: str, tcfg: dict, ccfg: dict) -> bool | None:
    """True or False once the reader's 8K rows of the family are complete; None before."""
    fam = floors(cfg, pool, reader, tcfg, ccfg)[family]
    return fam["passes"] if fam["complete"] else None


# ---------------------------------------------------------------- gates
def stage_pairs(cfg: dict, pool: Pool, stage: str, ref: str, cand: str) -> dict:
    """Per cell of an E17 stage: paired rows of cand and ref; {cells, missing, pooled lists}."""
    st = cfg["e17"]["stage1" if stage == "stage1" else "stage2"]
    cells, missing = [], []
    A, B, CL, SAME = [], [], [], []
    for c in st["cells"]:
        for t in tasks_of(cfg, c["tasks"]):
            ra = pool.cell(method_config(cfg, c["kind"], cand, c["ctx"], t), t, c["length"])
            rb = pool.cell(method_config(cfg, c["kind"], ref, c["ctx"], t), t, c["length"])
            if not (complete(ra, cfg["n"]) and complete(rb, cfg["n"])):
                missing.append({"task": t, "length": c["length"], "kind": c["kind"], cand: len(ra), ref: len(rb)})
                continue
            ra, rb = first_n(ra, cfg["n"]), first_n(rb, cfg["n"])
            a, b, cl, same = pairs(ra, rb)
            cells.append({"task": t, "length": c["length"], "kind": c["kind"], **paired(cfg, a, b, cl, same),
                          "acc_cand": accuracy(cfg, ra)["mean"], "acc_ref": accuracy(cfg, rb)["mean"]})
            A += a
            B += b
            CL += cl
            SAME += same
    return {"cells": cells, "missing": missing, "pooled": (A, B, CL, SAME)}


def gate_g5(cfg: dict, pool: Pool) -> dict:
    """G5: pooled Q8_0 - BF16 over every stage-1 pair >= -1.0 points, and its 95% interval contains 0."""
    e = cfg["e17"]
    sp = stage_pairs(cfg, pool, "stage1", e["reference"], e["candidate"])
    if sp["missing"]:
        return {"read": False, "missing": sp["missing"]}
    A, B, CL, SAME = sp["pooled"]
    p = paired(cfg, A, B, CL, SAME)
    lim = float(cfg["gates"]["g5"]["min_diff"]) / 100
    p.update({"read": True, "min_diff": lim, "diff_ok": p["diff"] + EPS >= lim, "ci_contains_0": p["lo"] <= 0 <= p["hi"],
              "cells": sp["cells"]})
    p["passes"] = bool(p["diff_ok"] and p["ci_contains_0"])
    p["by_kind"] = kind_pooled(cfg, pool, "stage1", e["reference"], e["candidate"])
    return p


def kind_pooled(cfg: dict, pool: Pool, stage: str, ref: str, cand: str) -> dict:
    """Pooled difference per condition (native 8K, P-T 128K): reported beside, decides nothing."""
    st = cfg["e17"][stage]
    out = {}
    for c in st["cells"]:
        A, B, CL, SAME = [], [], [], []
        for t in tasks_of(cfg, c["tasks"]):
            ra = first_n(pool.cell(method_config(cfg, c["kind"], cand, c["ctx"], t), t, c["length"]), cfg["n"])
            rb = first_n(pool.cell(method_config(cfg, c["kind"], ref, c["ctx"], t), t, c["length"]), cfg["n"])
            a, b, cl, same = pairs(ra, rb)
            A += a
            B += b
            CL += cl
            SAME += same
        out[f"{c['kind']}-{c['length']}"] = paired(cfg, A, B, CL, SAME) if A else None
    return out


def stage2(cfg: dict, pool: Pool) -> dict:
    """Every stage-2 format against BF16 on the native 8K cells; the consumer-hardware variant."""
    from pcm.readers import reader_entry

    e = cfg["e17"]
    ref = e["reference"]
    out = {"formats": {}}
    for fmt in [e["candidate"]] + list(e["stage2"]["readers"]):
        A, B, CL, SAME, cells, missing = [], [], [], [], [], []
        for c in e["stage2"]["cells"]:
            for t in tasks_of(cfg, c["tasks"]):
                ra = pool.cell(method_config(cfg, c["kind"], fmt, c["ctx"], t), t, c["length"])
                rb = pool.cell(method_config(cfg, c["kind"], ref, c["ctx"], t), t, c["length"])
                if not (complete(ra, cfg["n"]) and complete(rb, cfg["n"])):
                    missing.append(t)
                    continue
                ra, rb = first_n(ra, cfg["n"]), first_n(rb, cfg["n"])
                a, b, cl, same = pairs(ra, rb)
                cells.append({"task": t, **paired(cfg, a, b, cl, same)})
                A += a
                B += b
                CL += cl
                SAME += same
        entry = reader_entry(cfg["readers"][fmt])
        out["formats"][fmt] = {"quant": entry["quant"], "bytes": int(entry["bytes"]), "missing": missing, "cells": cells,
                               "pooled": paired(cfg, A, B, CL, SAME) if A and not missing else None}
    lim = float(cfg["gates"]["consumer"]["min_diff"]) / 100
    four = sorted(e["four_bit"], key=lambda f: out["formats"][f]["bytes"])
    out["four_bit_by_size"] = four
    if any(out["formats"][f]["pooled"] is None for f in four):
        out["consumer"] = {"read": False}
    else:
        name = next((f for f in four if out["formats"][f]["pooled"]["diff"] + EPS >= lim), None)
        out["consumer"] = {"read": True, "min_diff": lim, "variant": name}
    return out


def gate_g6(cfg: dict, pool: Pool, tcfg: dict, ccfg: dict) -> dict:
    g = cfg["gates"]["g6"]
    fl = floors(cfg, pool, g["reader"], tcfg, ccfg)
    if not all(v["complete"] for v in fl.values()):
        return {"read": False, "incomplete": [k for k, v in fl.items() if not v["complete"]]}
    passing = [k for k, v in fl.items() if v["passes"]]
    ok = len(passing) >= int(g["min_families"]) and all(r in passing for r in g["required"])
    return {"read": True, "reader": g["reader"], "passing": passing, "n_passing": len(passing),
            "required": g["required"], "passes": bool(ok)}


def gate_g7(cfg: dict, pool: Pool, tcfg: dict, ccfg: dict) -> dict:
    g, v, f = cfg["gates"]["g7"], cfg["e18"]["validity"], cfg["e18"]["floors"]
    reader = g["reader"]
    ctx_of = {c["kind"]: c["ctx"] for c in v["cells"] if c["tasks"] == "code"}
    per, missing = {}, []
    for t in tasks_of(cfg, "code"):
        nc = pool.cell(method_config(cfg, "no_context", reader, ctx_of["no_context"], t), t, v["length"])
        orc = pool.cell(method_config(cfg, "oracle", reader, ctx_of["oracle"], t), t, v["length"])
        nat = pool.cell(method_config(cfg, "native", reader, f["ctx"], t), t, f["length"])
        if not (complete(nc, cfg["n"]) and complete(orc, cfg["n"]) and complete(nat, cfg["n"])):
            missing.append(t)
            continue
        a_nc, a_or, a_nat = (accuracy(cfg, first_n(x, cfg["n"])) for x in (nc, orc, nat))
        ch = chance(t, tcfg, ccfg)
        per[t] = {"chance": ch, "no_context": a_nc, "oracle_128k": a_or, "native_8k": a_nat,
                  "no_context_ok": a_nc["mean"] <= ch + float(g["chance_margin"]) + EPS,
                  "oracle_ok": a_or["mean"] + EPS >= a_nat["mean"] - float(g["oracle_margin"])}
    if missing:
        return {"read": False, "missing": missing, "tasks": per}
    return {"read": True, "tasks": per, "passes": all(p["no_context_ok"] and p["oracle_ok"] for p in per.values())}


# ---------------------------------------------------------------- summary
def cell_table(cfg: dict, pool: Pool, cells: list[dict]) -> list[dict]:
    out = []
    for c in cells:
        rows = pool.cell(c["mcfg"], c["task"], c["length"])
        if not rows:
            continue
        rows = first_n(rows, c["n"])
        acc = accuracy(cfg, rows)
        pt = [r.get("prompt_tokens") for r in rows.values() if r["status"] == "ok" and r.get("prompt_tokens")]
        out.append({"stage": c["stage"], "reader": c["reader"], "kind": c["kind"], "method": c["mcfg"]["name"],
                    "method_hash": method_hash(c["mcfg"]), "task": c["task"], "length": c["length"],
                    "complete": complete(rows, c["n"]), **acc, "at_budget": at_budget(pool, rows),
                    "prompt_tokens_mean": (sum(pt) / len(pt)) if pt else None,
                    "commits": sorted({r.get("git_commit") for r in rows.values()}),
                    "dirty": any(r.get("git_dirty") for r in rows.values())})
    return out


# ---------------------------------------------------------------- readings beside the gates (decide nothing)
def stratified_mean(cfg: dict, cells_rows: list[dict]) -> dict:
    """A family's accuracy as the rule computes it (unweighted mean of its tasks' accuracies), with a bootstrap interval
    that resamples each task's rows (by cluster) separately and averages the task means."""
    import numpy as np

    b = bs(cfg)
    rng = np.random.default_rng(b["seed"])
    draws = np.zeros(b["n_resamples"])
    means, n = [], 0
    for rows in cells_rows:
        vals, cl = [], []
        for r in rows.values():
            s = score_of(r)
            if s is not None:
                vals.append(s)
                cl.append(cluster_of(r))
        v = np.asarray(vals, dtype=float)
        idx, k = M._cluster_index(cl)
        sums, sizes = np.bincount(idx, weights=v, minlength=k), np.bincount(idx, minlength=k).astype(float)
        d = rng.integers(0, k, size=(b["n_resamples"], k))
        draws += sums[d].sum(axis=1) / sizes[d].sum(axis=1)
        means.append(float(v.mean()))
        n += len(v)
    draws /= len(cells_rows)
    a = (1 - b["ci"]) / 2
    return {"mean": sum(means) / len(means), "lo": float(np.quantile(draws, a)), "hi": float(np.quantile(draws, 1 - a)),
            "n": n, "tasks": len(cells_rows)}


def references(cfg: dict, pool: Pool, fl: dict) -> dict:
    """Per reader: every family's native 8K accuracy with its interval, retained or not, and ECL90's floor (section 3)."""
    f = cfg["e18"]["floors"]
    out = {}
    for reader, fams in fl.items():
        out[reader] = {}
        for fam, v in fams.items():
            rows = [first_n(pool.cell(method_config(cfg, "native", reader, f["ctx"], t), t, f["length"]), cfg["n"])
                    for t in cfg["gates"]["families"][fam]]
            out[reader][fam] = {**stratified_mean(cfg, rows), "retained": bool(v["passes"]), "ecl_floor": v["ecl_floor"],
                                "threshold": v["threshold"]}
    return out


def curves(cfg: dict, pool: Pool, fl: dict) -> dict:
    """Native curves per reader and retained core family: accuracy at 8K, 16K, 32K and the ratio to 8K."""
    f, c = cfg["e18"]["floors"], cfg["e18"]["curves"]
    core = set(tasks_of(cfg, c["tasks"]))
    out = {}
    for reader in c["readers"]:
        out[reader] = {}
        for fam, tasks in cfg["gates"]["families"].items():
            ts = [t for t in tasks if t in core]
            if not ts or not fl[reader][fam].get("passes"):
                continue
            by = {}
            for length, ctx in [(f["length"], f["ctx"])] + [(L, c["ctx"]) for L in c["lengths"]]:
                rows = [first_n(pool.cell(method_config(cfg, "native", reader, ctx, t), t, length), cfg["n"]) for t in ts]
                by[length] = stratified_mean(cfg, rows) if all(complete(r, cfg["n"]) for r in rows) else None
            for L in c["lengths"]:
                if by.get(L) and by.get(f["length"]):
                    by[L]["ratio_to_8k"] = by[L]["mean"] / by[f["length"]]["mean"]
            out[reader][fam] = {"tasks": ts, "by_length": by}
    return out


def ceilings(cfg: dict, pool: Pool) -> dict:
    """Evidence-only ceilings: the 8B's tight oracle at 128K per task and family, beside its native 8K accuracy."""
    v, f = cfg["e18"]["validity"], cfg["e18"]["floors"]
    reader = v["reader"]
    ctx = {(c["kind"], c["tasks"]): c["ctx"] for c in v["cells"]}
    rows_o, rows_n, out = {}, {}, {"reader": reader, "length": v["length"], "tasks": {}, "families": {}}
    for spec in ("core_text", "code"):
        for t in tasks_of(cfg, spec):
            o = first_n(pool.cell(method_config(cfg, "oracle", reader, ctx[("oracle", spec)], t), t, v["length"]), cfg["n"])
            nat = first_n(pool.cell(method_config(cfg, "native", reader, f["ctx"], t), t, f["length"]), cfg["n"])
            if not complete(o, cfg["n"]):
                continue
            rows_o[t], rows_n[t] = o, nat
            pt = [r["prompt_tokens"] for r in o.values() if r["status"] == "ok"]
            out["tasks"][t] = {"oracle": accuracy(cfg, o), "native_8k": accuracy(cfg, nat),
                               "oracle_prompt_tokens_mean": sum(pt) / len(pt), "oracle_prompt_tokens_max": max(pt)}
    for fam, tasks in cfg["gates"]["families"].items():
        if all(t in rows_o for t in tasks):
            out["families"][fam] = {"oracle": stratified_mean(cfg, [rows_o[t] for t in tasks]),
                                    "native_8k": stratified_mean(cfg, [rows_n[t] for t in tasks])}
    return out


def ctx_check(cfg: dict, pool: Pool) -> dict:
    """Exploratory: the same 8K prompts with a 32,768- and a 16,384-token server context (D-065 item 4)."""
    k, f = cfg["e18"]["ctx_check"], cfg["e18"]["floors"]
    out, A, B, SAME = {}, [], [], []
    for t in k["tasks"]:
        lo = first_n(pool.cell(method_config(cfg, "native", k["reader"], k["ctx"], t), t, k["length"]), k["n"])
        sh = first_n(pool.cell(method_config(cfg, "native", k["reader"], f["ctx"], t), t, f["length"]), k["n"])
        a, b, _, same = pairs(lo, sh)
        out[t] = {"n": len(a), "identical": sum(same) / len(same) if same else None,
                  "acc_long": sum(a) / len(a) if a else None, "acc_short": sum(b) / len(b) if b else None}
        A += a
        B += b
        SAME += same
    return {"tasks": out, "n": len(SAME), "identical": sum(SAME) / len(SAME) if SAME else None,
            "diff": (sum(A) - sum(B)) / len(A) if A else None}


def _norm_literal(s: str) -> str:
    return str(s).strip().strip("`'\".").strip()


def classify_cr(task: str, pred: str, ex: dict, correct: bool) -> str:
    """Error category of one code answer (exploratory, D-065 item 13: typical errors on the CR tasks)."""
    import itertools
    import re

    from pcm.tasks.code.questions import last_int, predicted_names

    p = ex["params"]
    pred = pred or ""
    if correct:
        return "correct"
    v = last_int(pred)
    if task == "CR1":
        repl = _norm_literal(p["replaced"])
        if _norm_literal(pred) == repl or (repl and re.search(rf"(?<![\w.]){re.escape(repl)}(?![\w.])", pred)):
            return "the repository's original default"
        return "no integer" if v is None else "another integer"
    if task == "CR2":
        steps, last = [int(s) for s in p["steps"]], int(p["last"])
        if v is None:
            return "no integer"
        hops = [last + sum(steps[i:]) for i in range(len(steps) + 1)]
        if v == last:
            return "the last constant (no step added)"
        if v in hops[1:-1]:
            return "a later function's value (first steps not added)"
        subsets = {last + sum(c) for r in range(1, len(steps)) for c in itertools.combinations(steps, r)}
        if v in subsets:
            return "the last constant plus some of the steps"
        if v == steps[0]:
            return "the asked function's own step constant"
        if v in steps:
            return "a deeper function's step constant"
        return "another integer within 100" if abs(v - hops[0]) <= 100 else "another integer"
    if task == "CR3":
        gold = set(ex["answers"])
        names = predicted_names(pred, ex)
        hit, extra = names & gold, names - gold
        if not hit:
            return "none of the callers"
        if hit == gold:
            return "all callers plus other names"
        return "some callers plus other names" if extra else "some callers missing"
    n = int(p["n"])
    if v is None:
        return "no integer"
    if abs(v - n) == 1:
        return "off by one"
    return "undercount by 2 or more" if v < n else "overcount by 2 or more"


def cr_errors(cfg: dict, pool: Pool) -> dict:
    """Typical errors on CR1-CR4: every reader's native 8K rows and the 8B's tight oracle at 128K."""
    from collections import Counter

    from pcm.tasks.code.questions import load_examples, predicted_names

    f, v = cfg["e18"]["floors"], cfg["e18"]["validity"]
    octx = next(c["ctx"] for c in v["cells"] if c["kind"] == "oracle" and c["tasks"] == "code")
    conds = [(r, "native", f["ctx"], f["length"]) for r in f["readers"]] + [(v["reader"], "oracle", octx, v["length"])]
    exs: dict = {}
    out = {}
    for reader, kind, ctx, length in conds:
        key = f"{reader}/{kind}/{length}"
        out[key] = {}
        for t in tasks_of(cfg, "code"):
            name = t.split(":")[1]
            if (name, length) not in exs:
                exs[(name, length)] = {e["id"]: e for e in load_examples(name, length, cfg["n"], cfg["seed"])}
            rows = first_n(pool.cell(method_config(cfg, kind, reader, ctx, t), t, length), cfg["n"])
            cats, wrong, preds, rec, prec, cut = Counter(), [], Counter(), [], [], Counter()
            for r in rows.values():
                if r["status"] != "ok":
                    cats[r["status"]] += 1
                    continue
                ex = exs[(name, length)][r["example_id"]]
                c = classify_cr(name, r["prediction"], ex, bool(r["score"]))
                cats[c] += 1
                preds[(r["prediction"] or "").strip()[:40]] += 1
                if name == "CR3":
                    names, gold = predicted_names(r["prediction"], ex), set(ex["answers"])
                    rec.append(len(names & gold) / len(gold))
                    prec.append(len(names & gold) / len(names) if names else 0.0)
                    if (r.get("timings") or {}).get("stop") == "length":
                        # an answer cut at the budget that already names a defined non-caller is wrong whatever follows
                        cut["at_budget"] += 1
                        cut["already_wrong"] += bool(names - gold)
                if c != "correct" and len(wrong) < 4:
                    wrong.append({"example_id": r["example_id"], "prediction": (r["prediction"] or "")[:160],
                                  "answer": ex["answers"], "category": c,
                                  **({"replaced": ex["params"]["replaced"]} if name == "CR1" else {}),
                                  **({"steps": ex["params"]["steps"], "last": ex["params"]["last"]} if name == "CR2" else {})})
            out[key][t] = {"n": sum(cats.values()), "categories": dict(cats.most_common()), "examples": wrong,
                           "top_predictions": preds.most_common(3)}
            if rec:
                out[key][t].update({"recall_mean": sum(rec) / len(rec), "precision_mean": sum(prec) / len(prec),
                                    "at_budget": cut["at_budget"], "at_budget_already_wrong": cut["already_wrong"]})
    return out


def throughput(cfg: dict, pool: Pool, cells: list[dict]) -> dict:
    """Rule 5.5.4 read from the rows: per method, the median prompt tokens/s of answered rows whose prompt holds at least
    throughput.min_prompt_tokens, against D0's reference for the reader (a weight variant: its base) at the nearest
    measured prompt length."""
    import json
    import statistics

    from pcm.readers import reader_entry

    t_cfg = cfg["throughput"]
    ref_doc = json.loads((REPO_ROOT / t_cfg["reference"]).read_text(encoding="utf-8"))
    by: dict = defaultdict(lambda: {"tps": [], "tok": [], "reader": None})
    for c in cells:
        b = by[c["mcfg"]["name"]]
        b["reader"] = c["reader"]
        for r in pool.cell(c["mcfg"], c["task"], c["length"]).values():
            t = r.get("timings") or {}
            if (r["status"] == "ok" and not r.get("reused_from") and t.get("prompt_tok_per_s")
                    and (r.get("prompt_tokens") or 0) >= int(t_cfg["min_prompt_tokens"])):
                b["tps"].append(float(t["prompt_tok_per_s"]))
                b["tok"].append(int(r["prompt_tokens"]))
    out = {}
    for name, b in by.items():
        if not b["tps"]:
            continue
        entry = reader_entry(cfg["readers"][b["reader"]])
        key = entry.get("base", entry["key"])
        ref_cells = ref_doc["readers"][key]["cells"]
        med_tok = statistics.median(b["tok"])
        near = min(ref_cells, key=lambda k: abs(int(k) - med_tok))
        ref, med = float(ref_cells[near]["prompt_tok_per_s"]), float(statistics.median(b["tps"]))
        out[name] = {"rows": len(b["tps"]), "median_prompt_tokens": med_tok, "median_prompt_tok_per_s": med,
                     "reference_reader": key, "reference_cell": int(near), "reference": ref, "ratio": ref / med,
                     "slow": med * float(t_cfg["stop_ratio"]) < ref}
    return out


def summarize() -> dict:
    from pcm.tasks.code.questions import load_code_config

    cfg, tcfg, ccfg = load_config(), load_task_config(), load_code_config()
    pool = Pool(cfg)
    floor_cells = []
    f = cfg["e18"]["floors"]
    for reader in f["readers"]:
        for t in tasks_of(cfg, f["tasks"]):
            floor_cells.append(_cell(cfg, floor_cell_source(cfg, reader, t), "floors", reader, "native", t, f["length"],
                                     f["ctx"], cfg["n"]))
    all_cells = cells_e17(cfg, "stage1") + cells_e17(cfg, "stage2") + floor_cells + \
        [c for c in cells_e18(cfg) if c["stage"] != "floors"]
    fl = {r: floors(cfg, pool, r, tcfg, ccfg) for r in f["readers"]}
    # A cell that needs a family its reader does not retain (D-065 item 4, D-066) is not used; its pilot rows are listed.
    unused = [c for c in all_cells if c.get("requires") and not fl[c["requires"]["reader"]][c["requires"]["family"]].get("passes")]
    all_cells = [c for c in all_cells if c not in unused]
    s = {"cells": cell_table(cfg, pool, all_cells),
         "not_used": [{"stage": c["stage"], "reader": c["reader"], "task": c["task"], "length": c["length"],
                       "pilot_rows": len(pool.cell(c["mcfg"], c["task"], c["length"]))} for c in unused],
         "g5": gate_g5(cfg, pool),
         "stage2": stage2(cfg, pool),
         "floors": fl,
         "g6": gate_g6(cfg, pool, tcfg, ccfg),
         "g7": gate_g7(cfg, pool, tcfg, ccfg),
         "references": references(cfg, pool, fl),
         "curves": curves(cfg, pool, fl),
         "ceilings": ceilings(cfg, pool),
         "ctx_check": ctx_check(cfg, pool),
         "cr_errors": cr_errors(cfg, pool)}
    s["budget_flags"] = [{k: c[k] for k in ("stage", "reader", "method", "task", "length", "at_budget")}
                         for c in s["cells"] if (c["at_budget"] or 0) > 0.10]
    s["throughput"] = throughput(cfg, pool, all_cells)
    s["commits"] = sorted({x for c in s["cells"] for x in c["commits"]})
    s["dirty_rows"] = any(c["dirty"] for c in s["cells"])
    return s


def main() -> int:
    s = summarize()
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(OUT / "summary.json", s)
    atomic_write_text(OUT / "tables.md", tables(s))
    print(tables(s))
    return 0


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def tables(s: dict) -> str:
    lines = ["# D3 summary (scripts/d3_summary.py)", ""]
    g5 = s["g5"]
    lines.append("## G5 (Q8_0 - BF16, Qwen3-8B, every stage-1 pair)")
    if g5.get("read"):
        lines.append(f"pooled {100 * g5['diff']:+.1f} [{100 * g5['lo']:+.1f}, {100 * g5['hi']:+.1f}] points, n {g5['n']}, "
                     f"identical {pct(g5['identical'])}%: {'PASS' if g5['passes'] else 'FAIL'}")
    else:
        lines.append(f"not read: missing {g5.get('missing')}")
    lines += ["", "| Stage | Reader | Method | Task | Length | n | Acc | CI | at budget | prompt tokens |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in s["cells"]:
        lines.append(f"| {c['stage']} | {c['reader']} | {c['method']} | {c['task']} | {c['length']} | {c['n']} | {pct(c['mean'])} | "
                     f"[{pct(c['lo'])}, {pct(c['hi'])}] | {pct(c['at_budget'])} | {c['prompt_tokens_mean'] or 0:.0f} |")
    lines += ["", "## Floors (D-027) at native 8K"]
    for reader, fl in s["floors"].items():
        lines.append(f"- {reader}: " + ", ".join(
            f"{k} {pct(v.get('accuracy'))}/{pct(v.get('threshold'))} {'pass' if v.get('passes') else ('fail' if v['complete'] else 'incomplete')}"
            for k, v in fl.items()))
    lines += ["", f"G6: {s['g6']}", f"G7: { {k: v for k, v in s['g7'].items() if k != 'tasks'} }",
              f"consumer-hardware: {s['stage2'].get('consumer')}"]

    def ci(x):
        return f"{pct(x['mean'])} [{pct(x['lo'])}, {pct(x['hi'])}]" if x else "-"

    lines += ["", "## Native 8K references (family accuracy, D-027 threshold, ECL90 floor)"]
    for reader, fams in s.get("references", {}).items():
        for fam, v in fams.items():
            lines.append(f"- {reader} {fam}: {ci(v)} threshold {pct(v['threshold'])} floor {pct(v['ecl_floor'])} "
                         f"{'retained' if v['retained'] else 'not retained'}")
    lines += ["", "## Native curves (retained core families)"]
    for reader, fams in s.get("curves", {}).items():
        for fam, v in fams.items():
            lines.append(f"- {reader} {fam}: " + "; ".join(
                f"{L} {ci(x)}" + (f" ratio {x['ratio_to_8k']:.3f}" if x and 'ratio_to_8k' in x else "")
                for L, x in v["by_length"].items()))
    ce = s.get("ceilings") or {}
    lines += ["", f"## Evidence-only ceilings ({ce.get('reader')}, tight oracle at {ce.get('length')})"]
    for t, v in (ce.get("tasks") or {}).items():
        lines.append(f"- {t}: oracle {ci(v['oracle'])} native 8K {ci(v['native_8k'])} prompt {v['oracle_prompt_tokens_mean']:.0f} "
                     f"(max {v['oracle_prompt_tokens_max']})")
    for fam, v in (ce.get("families") or {}).items():
        lines.append(f"- family {fam}: oracle {ci(v['oracle'])} native 8K {ci(v['native_8k'])}")
    lines += ["", f"## Context check: {s.get('ctx_check')}", "", "## Budget flags (> 10% of answers at the budget)"]
    lines += [f"- {b}" for b in s.get("budget_flags", [])] or ["- none"]
    lines += ["", "## Typical errors on the CR tasks"]
    for cond, tasks in (s.get("cr_errors") or {}).items():
        for t, v in tasks.items():
            extra = f" recall {v['recall_mean']:.2f} precision {v['precision_mean']:.2f}" if "recall_mean" in v else ""
            lines.append(f"- {cond} {t} (n {v['n']}): {v['categories']}{extra}; top {v['top_predictions']}")
    lines += ["", "## Throughput (rule 5.5.4, from the rows)"]
    lines += [f"- {m}: {v['median_prompt_tok_per_s']:.0f} tok/s over {v['rows']} rows (median prompt {v['median_prompt_tokens']:.0f}); "
              f"D0 {v['reference_reader']} at {v['reference_cell']}: {v['reference']:.0f}; ratio {v['ratio']:.2f}{' SLOW' if v['slow'] else ''}"
              for m, v in (s.get("throughput") or {}).items()]
    lines += ["", f"Commits of the rows used: {s.get('commits')}; dirty rows: {s.get('dirty_rows')}",
              f"Cells not used (requirement not met): {s.get('not_used')}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
