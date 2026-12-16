"""How D4 is read (configs/d4_extension_8b.yaml; DEVIATIONS.md D-068 and D-069): method configurations and cells of the
wording test, E19 and E20; the rules that choose a wording, the 8B's retained tasks and core set, L_eff, B*, theta and
P-A's maximum; and the summary of D4.

    python scripts/d4_summary.py        # results/D4_extension_8b/summary.json and tables.md

scripts/run_d4.py builds its cells and takes every derived setting (wording, core set, B*, L_eff, theta) through this
module, so the rules that steer the run are the rules the report reads. Every number of reports/D4_extension_8b.md
comes from summary.json.
"""
from __future__ import annotations

import copy
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import d3_summary as D3  # noqa: E402
from pcm.eval import metrics as M  # noqa: E402
from pcm.runlog import JsonlLog, atomic_write_json, atomic_write_text  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "d4_extension_8b.yaml"
OUT = REPO_ROOT / "results" / "D4_extension_8b"
EPS = 1e-9
EXTERNAL = {"lcb:longcodeqa": "LongCodeQA", "infbench:code_debug": "Code.Debug", "infbench:code_run": "Code.Run"}


def load_config(path: Path = CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["_d3"] = D3.load_config(REPO_ROOT / cfg["d3_config"])
    return cfg


# ---------------------------------------------------------------- tasks
def is_code(task: str) -> bool:
    return task.startswith("code:") or task in EXTERNAL


def base_task(task: str) -> str:
    """'code:CR2@a' -> 'code:CR2' (a reworded task, D-068)."""
    return task.split("@", 1)[0]


def family_of(cfg: dict, task: str) -> str:
    return EXTERNAL.get(task) or D3.family_of(cfg["_d3"], base_task(task))


def chance(task: str, tcfg: dict, ccfg: dict) -> float:
    if task == "lcb:longcodeqa":
        return float(ccfg["external"]["longcodeqa"]["chance"])
    if task in EXTERNAL:
        return float(ccfg["external"]["infbench"]["chance"][task.split(":")[1]])
    return D3.chance(base_task(task), tcfg, ccfg)


# ---------------------------------------------------------------- methods
def method_config(cfg: dict, kind: str, task: str, ctx: str | None = None, page: int | None = None,
                  budget: int | None = None, theta: float | None = None, max_budget: int | None = None) -> dict:
    """D3's kinds (native, no_context, oracle) with D3's names and hashes; D4's kinds (pt, fr, pa, m0) on D3's common
    block, reader and backend, server context cfg['ctx'] unless given."""
    d3 = cfg["_d3"]
    if kind in ("native", "no_context", "oracle"):
        return D3.method_config(d3, kind, cfg["reader"], ctx, task)
    form = "code" if is_code(task) else "text"
    block = copy.deepcopy(cfg["kinds"]["m0" if kind == "m0" else f"{kind}_{form}"])
    prefix = block.pop("prefix")
    size = int(d3["contexts"][ctx or cfg["ctx"]])
    key = d3["readers"][cfg["reader"]]
    m = copy.deepcopy(d3["common"])
    m.update(block)
    tag = ""
    if kind in ("pt", "fr"):
        m.update({"page": int(page), "budget": int(budget)})
        tag = f"-p{int(page)}-b{int(budget)}"
    elif kind == "pa":
        t = cfg["tune"]
        m.update({"page": int(page), "budget": int(max_budget),
                  "adaptive": {"theta": float(theta), "max_budget": int(max_budget), "min_budget": int(t["min_budget"]),
                               "rerank_top": int(t["rerank_top"])}})
        tag = f"-p{int(page)}-t{float(theta):g}-m{int(max_budget)}"
    elif kind != "m0":
        raise ValueError(f"unknown D4 kind {kind!r}")
    m.update({"name": f"{prefix}{tag}-{cfg['reader']}-c{size // 1024}k", "reader": key, "window": size,
              "backend": {**d3["backend"], "reader": key, "ctx_size": size}})
    return m


def method_hash(mcfg: dict) -> str:
    return D3.method_hash(mcfg)


def cell(cfg: dict, exp: str, stage: str, kind: str, task: str, length: str, n: int, seed: int = 0,
         split: str = "test", ctx: str | None = None, **params) -> dict:
    mcfg = method_config(cfg, kind, task, ctx, **params)
    return {"exp": exp, "stage": stage, "kind": kind, "task": task, "length": length, "n": int(n), "seed": int(seed),
            "split": split, "params": params, "mcfg": mcfg, "label": f"{stage}/{mcfg['name']}"}


# ---------------------------------------------------------------- rows
def split_of(row: dict) -> str:
    """Train rows: seeds >= 1000 (synthetic and code train splits) or BABILong's train set; everything else test."""
    return "train" if int(row.get("seed") or 0) >= 1000 or str(row.get("example_id", "")).startswith("babilong-train-") else "test"


def exps(cfg: dict) -> list[str]:
    d3 = cfg["_d3"]
    return [d3["e17"]["exp"], d3["e18"]["exp"], cfg["wording"]["exp"], cfg["e19"]["exp"], cfg["tune"]["exp"],
            cfg["e20"]["exp"]]


class Pool:
    """Last row per id of the D3 and D4 experiments, by (method hash, task, length, split) -> {example_id: row}."""

    def __init__(self, cfg: dict, names: list[str] | None = None):
        self.cells: dict = defaultdict(dict)
        self.by_id: dict = {}
        self.exp_of: dict = {}
        for exp in (names if names is not None else exps(cfg)):
            last: dict = {}
            for r in JsonlLog(REPO_ROOT / "results" / exp / "runs.jsonl").rows():
                last[r["id"]] = r
            for r in last.values():
                self.by_id[r["id"]] = r
                self.exp_of[(r["method_hash"], r["task"], r["length"], split_of(r))] = exp
                self.cells[(r["method_hash"], r["task"], r["length"], split_of(r))][r["example_id"]] = r

    def cell(self, mcfg: dict, task: str, length: str, split: str = "test") -> dict:
        return self.cells.get((method_hash(mcfg), task, length, split), {})

    def home(self, mcfg: dict, task: str, length: str, split: str = "test") -> str | None:
        """The experiment that already holds rows of this cell (they count as done there)."""
        return self.exp_of.get((method_hash(mcfg), task, length, split))


def first_n(rows: dict, n: int) -> dict:
    return D3.first_n(rows, n)


def score_of(r: dict) -> float | None:
    return D3.score_of(r)


def cluster_of(r: dict) -> str:
    """Rule 5.5.6: one code document at one length is one cluster; LongCodeQA items cluster by repository (D-060)."""
    if r.get("task") == "lcb:longcodeqa":
        return f"lcb:{r.get('cluster') or r.get('repo') or r['example_id']}"
    return D3.cluster_of(r)


def bs(cfg: dict) -> dict:
    b = cfg["bootstrap"]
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


def mean_score(rows: dict) -> float | None:
    vals = [s for s in (score_of(r) for r in rows.values()) if s is not None]
    return sum(vals) / len(vals) if vals else None


# ---------------------------------------------------------------- D-068: the wording fix
def wording_tasks(cfg: dict, task: str) -> list[str]:
    return [task] + [f"{task}@{w}" for w in cfg["wording"]["candidates"]]


def cells_wording_train(cfg: dict) -> list[dict]:
    w, tr = cfg["wording"], cfg["wording"]["train"]
    return [cell(cfg, w["exp"], "wording-train", tr["kind"], t, tr["length"], tr["n"], tr["seed"], "train", tr["ctx"])
            for base in w["tasks"] for t in wording_tasks(cfg, base)]


def wording_choice(cfg: dict, pool: Pool) -> dict:
    """Per task (D-068): train accuracy of the old wording and of each candidate; the better candidate (a tie: the
    first) is adopted if its accuracy is above the old wording's. 'complete' False until every train cell is."""
    w, tr = cfg["wording"], cfg["wording"]["train"]
    out = {}
    for base in w["tasks"]:
        acc, complete = {}, True
        for t in wording_tasks(cfg, base):
            rows = pool.cell(method_config(cfg, tr["kind"], t, tr["ctx"]), t, tr["length"], "train")
            if len(rows) < int(tr["n"]):
                complete = False
                acc[t] = {"rows": len(rows)}
                continue
            rows = first_n(rows, int(tr["n"]))
            acc[t] = {"accuracy": mean_score(rows), "n": len(rows),
                      "at_budget": D3.at_budget(pool, rows)}
        rec = {"complete": complete, "train": acc, "superseded": {}}
        for c in w.get("superseded") or []:  # D-070: D-068's budgets cut these answers; reported, decide nothing
            t = f"{base}@{c}"
            rows = first_n(pool.cell(method_config(cfg, tr["kind"], t, tr["ctx"]), t, tr["length"], "train"), int(tr["n"]))
            if rows:
                rec["superseded"][t] = {"accuracy": mean_score(rows), "n": len(rows), "at_budget": D3.at_budget(pool, rows)}
        if complete:
            cands = [f"{base}@{c}" for c in w["candidates"]]
            best = max(cands, key=lambda t: (acc[t]["accuracy"], -cands.index(t)))
            rec["best"] = best
            rec["adopted"] = best if acc[best]["accuracy"] > acc[base]["accuracy"] + EPS else None
        out[base] = rec
    return out


def cells_wording_test(cfg: dict, pool: Pool) -> list[dict]:
    """The adopted wordings' floors (8K) and G7 controls (128K) on the test documents; none before the choice."""
    w = cfg["wording"]
    te = w["test"]
    out = []
    for base, rec in wording_choice(cfg, pool).items():
        t = rec.get("adopted")
        if not t:
            continue
        f = te["floor"]
        out.append(cell(cfg, w["exp"], "wording-test", f["kind"], t, f["length"], te["n"], 0, "test", f["ctx"]))
        out += [cell(cfg, w["exp"], "wording-test", c["kind"], t, c["length"], te["n"], 0, "test", c["ctx"])
                for c in te["controls"]]
    return out


def after_fix(cfg: dict, pool: Pool, tcfg: dict, ccfg: dict) -> dict:
    """Per reworded task (D-068): floor at 8K (D-027), no-context and tight oracle at 128K (G7's conditions with the
    new wording, D-065 item 10); passes if all three hold. 'complete' False until every test cell is."""
    d3, w = cfg["_d3"], cfg["wording"]
    te = w["test"]
    out = {}
    for base, rec in wording_choice(cfg, pool).items():
        t = rec.get("adopted")
        if not rec["complete"] or not t:
            out[base] = {"adopted": t, "complete": rec["complete"]}
            continue
        vals, complete = {}, True
        specs = [("floor", te["floor"])] + [(c["kind"], c) for c in te["controls"]]
        for name, c in specs:
            rows = pool.cell(method_config(cfg, c["kind"], t, c["ctx"]), t, c["length"], "test")
            if len(rows) < int(te["n"]):
                complete = False
                vals[name] = {"rows": len(rows)}
                continue
            rows = first_n(rows, int(te["n"]))
            a = accuracy(cfg, rows)
            vals[name] = {"accuracy": a["mean"], "lo": a["lo"], "hi": a["hi"], "n": a["n"],
                          "at_budget": D3.at_budget(pool, rows)}
        r = {"adopted": t, "complete": complete, **vals}
        if complete:
            ch = chance(t, tcfg, ccfg)
            th = D3.task_threshold(d3, base, tcfg, ccfg)
            g7 = d3["gates"]["g7"]
            r.update({"chance": ch, "threshold": th,
                      "floor_passes": vals["floor"]["accuracy"] + EPS >= th,
                      "no_context_ok": vals["no_context"]["accuracy"] <= ch + float(g7["chance_margin"]) + EPS,
                      "oracle_ok": vals["oracle"]["accuracy"] + EPS >= vals["floor"]["accuracy"] - float(g7["oracle_margin"])})
            r["passes"] = bool(r["floor_passes"] and r["no_context_ok"] and r["oracle_ok"])
        out[base] = r
    return out


# ---------------------------------------------------------------- retained tasks and the core set
@lru_cache(maxsize=1)
def _d3_floors_8b() -> dict:
    from pcm.tasks.code.questions import load_code_config
    from pcm.tasks.common import load_task_config

    cfg = load_config()
    d3 = cfg["_d3"]
    return D3.floors(d3, D3.Pool(d3), cfg["reader"], load_task_config(), load_code_config())


def retained_tasks(cfg: dict, pool: Pool, tcfg: dict, ccfg: dict, candidates: list[str] | None = None) -> dict:
    """{task as run: True | False | None (not readable yet)} for the 8B: D3's floors for every family, except that a
    task D-068 rewords is retained in its adopted wording only if it passes after the fix (else it stays failed)."""
    fl = _d3_floors_8b()
    fix = after_fix(cfg, pool, tcfg, ccfg)
    out = {}
    for t in candidates or cfg["retained_candidates"]:
        if t in fix:
            r = fix[t]
            if not r.get("complete"):
                out[t] = None
            elif not r.get("adopted"):
                out[t] = False
            else:
                out[r["adopted"]] = bool(r["passes"])
            continue
        fam = fl[family_of(cfg, t)]
        out[t] = bool(fam["passes"]) if fam.get("complete") else None
    return out


def retained_list(cfg: dict, pool: Pool, tcfg: dict, ccfg: dict, candidates: list[str] | None = None) -> list[str] | None:
    """The tasks the 8B runs, in order; None while a retention is not readable."""
    r = retained_tasks(cfg, pool, tcfg, ccfg, candidates)
    if any(v is None for v in r.values()):
        return None
    return [t for t, v in r.items() if v]


def core_tasks(cfg: dict, pool: Pool, tcfg: dict, ccfg: dict) -> list[str] | None:
    """Section 6.3's core set restricted to the 8B's retained families (D-068)."""
    return retained_list(cfg, pool, tcfg, ccfg, cfg["core"])


# ---------------------------------------------------------------- E19
def oracle_cell(cfg: dict, pool: Pool, exp: str, stage: str, task: str, length: str, n: int) -> dict:
    """The tight oracle; a cell D3 (or the wording test) already ran lives in that experiment."""
    c = cell(cfg, exp, stage, "oracle", task, length, n, 0, "test", "long")
    home = pool.home(c["mcfg"], task, length)
    if home:
        c["exp"] = home
    return c


def cells_e19(cfg: dict, pool: Pool, core: list[str]) -> list[dict]:
    e = cfg["e19"]
    out = []
    for kind in ("pt", "fr"):
        for b in e["budgets"]:
            out += [cell(cfg, e["exp"], "e19", kind, t, e["length"], e["n"], page=e["page"], budget=b) for t in core]
        sp = e["small_page"]
        for b in sp["budgets"]:
            out += [cell(cfg, e["exp"], "e19", kind, t, e["length"], e["n"], page=sp["page"], budget=b) for t in core]
    out += [oracle_cell(cfg, pool, e["exp"], "e19", t, e["length"], e["n"]) for t in core]
    return out


def task_acc(cfg: dict, pool: Pool, mcfg: dict, task: str, length: str, n: int) -> float | None:
    rows = pool.cell(mcfg, task, length)
    if len(rows) < n:
        return None
    return mean_score(first_n(rows, n))


def family_means(cfg: dict, accs: dict) -> dict:
    """{family: mean of its tasks' accuracies} (tasks weighted equally)."""
    by: dict = defaultdict(list)
    for t, a in accs.items():
        by[family_of(cfg, t)].append(a)
    return {f: sum(v) / len(v) for f, v in by.items()}


def e19_accs(cfg: dict, pool: Pool, core: list[str]) -> dict | None:
    """Accuracy of every E19 method on every core task (first n); None if a cell is incomplete."""
    e = cfg["e19"]
    out: dict = {"pt": {}, "fr": {}, "pt128": {}, "fr128": {}, "m3t": {}}
    for t in core:
        for kind in ("pt", "fr"):
            for b in e["budgets"]:
                a = task_acc(cfg, pool, method_config(cfg, kind, t, page=e["page"], budget=b), t, e["length"], e["n"])
                if a is None:
                    return None
                out[kind].setdefault(b, {})[t] = a
            for b in e["small_page"]["budgets"]:
                m = method_config(cfg, kind, t, page=e["small_page"]["page"], budget=b)
                a = task_acc(cfg, pool, m, t, e["length"], e["n"])
                if a is None:
                    return None
                out[kind + "128"].setdefault(b, {})[t] = a
        a = task_acc(cfg, pool, method_config(cfg, "oracle", t, "long"), t, e["length"], e["n"])
        if a is None:
            return None
        out["m3t"][t] = a
    return out


def leff_rule(fr: dict, m3t: float, budgets: list[int], ratio: float) -> int | None:
    """Section 5.1: the largest grid budget at which FR-PCM keeps >= ratio x the tight oracle's accuracy, at that budget
    and every smaller one. None: already below at the smallest budget."""
    best = None
    for b in sorted(budgets):
        if fr[b] + EPS >= ratio * m3t:
            best = b
        else:
            break
    return best


def leff(cfg: dict, pool: Pool, core: list[str]) -> dict | None:
    """L_eff per family and for the reader (the core set's tasks weighted equally); None until E19 is complete."""
    acc = e19_accs(cfg, pool, core)
    if acc is None:
        return None
    e = cfg["e19"]
    budgets, ratio = [int(b) for b in e["budgets"]], float(e["leff_ratio"])
    fams = sorted({family_of(cfg, t) for t in core})
    out = {"families": {}, "ratio": ratio}
    for f in fams:
        ts = [t for t in core if family_of(cfg, t) == f]
        fr = {b: sum(acc["fr"][b][t] for t in ts) / len(ts) for b in budgets}
        m3 = sum(acc["m3t"][t] for t in ts) / len(ts)
        out["families"][f] = {"leff": leff_rule(fr, m3, budgets, ratio), "fr": fr, "m3t": m3}
    fr = {b: sum(acc["fr"][b][t] for t in core) / len(core) for b in budgets}
    m3 = sum(acc["m3t"][t] for t in core) / len(core)
    out["reader"] = {"leff": leff_rule(fr, m3, budgets, ratio), "fr": fr, "m3t": m3}
    return out


def bstar(cfg: dict, pool: Pool, core: list[str]) -> dict | None:
    """B*: the grid budget (512-token pages) with the highest core-set accuracy of P-T at 128K (tasks weighted
    equally); an exact tie goes to the smaller budget. The 128-token pages decide nothing."""
    acc = e19_accs(cfg, pool, core)
    if acc is None:
        return None
    budgets = [int(b) for b in cfg["e19"]["budgets"]]
    mean = {b: sum(acc["pt"][b][t] for t in core) / len(core) for b in budgets}
    top = max(mean.values())
    b = min(x for x in budgets if mean[x] + EPS >= top)
    return {"bstar": b, "core_mean": mean}


def pa_max_budget(cfg: dict, le: dict) -> int:
    """P-A's maximum: the reader's L_eff (a grid budget); the smallest grid budget when L_eff is below the grid."""
    v = le["reader"]["leff"]
    return int(v) if v is not None else int(min(cfg["e19"]["budgets"]))


# ---------------------------------------------------------------- theta, train data only
def cells_tune(cfg: dict, core: list[str], b: int, max_budget: int) -> list[dict]:
    t = cfg["tune"]
    out = []
    for task in core:
        d = t["data"][base_task(task)]
        out.append(cell(cfg, t["exp"], "tune", "pt", task, d["length"], t["n"], d["seed"], "train",
                        page=cfg["e19"]["page"], budget=b))
        out += [cell(cfg, t["exp"], "tune", "pa", task, d["length"], t["n"], d["seed"], "train",
                     page=cfg["e19"]["page"], theta=th, max_budget=max_budget) for th in t["thetas"]]
    return out


def theta_choice(cfg: dict, pool: Pool, core: list[str], b: int, max_budget: int) -> dict | None:
    """theta (D-069): among the candidates whose train accuracy over the core set (tasks weighted equally) is at least
    P-T at B*'s train accuracy minus the tolerance, the one with the fewest mean prompt tokens (a tie: the higher
    theta); if none, the most accurate (a tie: fewer tokens). None until the train cells are complete."""
    t = cfg["tune"]
    n = int(t["n"])

    def stats(kind: str, **p) -> tuple[float, float] | None:
        accs, toks = [], []
        for task in core:
            d = t["data"][base_task(task)]
            rows = pool.cell(method_config(cfg, kind, task, page=cfg["e19"]["page"], **p), task, d["length"], "train")
            if len(rows) < n:
                return None
            rows = first_n(rows, n)
            accs.append(mean_score(rows))
            pt = [r.get("prompt_tokens") for r in rows.values() if r["status"] == "ok" and r.get("prompt_tokens")]
            toks.append(sum(pt) / len(pt) if pt else 0.0)
        return sum(accs) / len(accs), sum(toks) / len(toks)

    ref = stats("pt", budget=b)
    if ref is None:
        return None
    cands = {}
    for th in t["thetas"]:
        s = stats("pa", theta=th, max_budget=max_budget)
        if s is None:
            return None
        cands[float(th)] = {"accuracy": s[0], "prompt_tokens": s[1]}
    floor = ref[0] - float(t["tolerance"]) / 100
    ok = [th for th, s in cands.items() if s["accuracy"] + EPS >= floor]
    if ok:
        th = min(ok, key=lambda x: (cands[x]["prompt_tokens"], -x))
        why = "fewest prompt tokens within the tolerance"
    else:
        th = max(cands, key=lambda x: (cands[x]["accuracy"], -cands[x]["prompt_tokens"]))
        why = "no candidate within the tolerance: the most accurate"
    return {"theta": th, "why": why, "reference": {"accuracy": ref[0], "prompt_tokens": ref[1], "budget": b},
            "candidates": cands, "max_budget": max_budget}


def derived(cfg: dict, pool: Pool, tcfg: dict, ccfg: dict) -> dict:
    """Everything the rules derive so far: core set, L_eff, B*, P-A's maximum, theta (missing parts are None)."""
    out: dict = {"wording": wording_choice(cfg, pool), "after_fix": after_fix(cfg, pool, tcfg, ccfg)}
    core = core_tasks(cfg, pool, tcfg, ccfg)
    out["core"] = core
    out["retained"] = retained_list(cfg, pool, tcfg, ccfg)
    if core is None:
        return out
    le = leff(cfg, pool, core)
    bst = bstar(cfg, pool, core)
    out["leff"], out["bstar"] = le, bst
    if le is None or bst is None:
        return out
    out["pa_max_budget"] = pa_max_budget(cfg, le)
    out["theta"] = theta_choice(cfg, pool, core, bst["bstar"], out["pa_max_budget"])
    return out


def pt_config_8b(cfg: dict, b: int, task: str = "babilong:qa1") -> dict:
    """configs/pcm_text_8b.yaml: P-T at B* (the text form; the code form differs only in method and selection)."""
    return method_config(cfg, "pt", task, page=cfg["e19"]["page"], budget=b)


def pa_config_8b(cfg: dict, theta: float, max_budget: int, task: str = "babilong:qa1") -> dict:
    return method_config(cfg, "pa", task, page=cfg["e19"]["page"], theta=theta, max_budget=max_budget)


# ---------------------------------------------------------------- E19's P-A and E20
def cells_e19_pa(cfg: dict, core: list[str], theta: float, max_budget: int) -> list[dict]:
    e = cfg["e19"]
    return [cell(cfg, e["exp"], "e19-pa", "pa", t, e["length"], e["n"], page=e["page"], theta=theta,
                 max_budget=max_budget) for t in core]


def e20_n(cfg: dict, task: str, length: str) -> int:
    e = cfg["e20"]
    if length == "256k" and base_task(task) in e["headline"]:
        return int(e["n_headline_256k"])
    return int(e["n"][length])


def runs_at(cfg: dict, task: str, length: str) -> bool:
    cap = (cfg["e20"].get("max_length") or {}).get(base_task(task))
    order = cfg["e20"]["lengths"]
    return cap is None or order.index(length) <= order.index(cap)


def cells_e20(cfg: dict, pool: Pool, tasks: list[str], b: int, theta: float, max_budget: int,
              external: bool = True) -> list[dict]:
    """E20 in run order: P-T, FR-PCM, P-A, the tight oracle, M0, then the external code tasks. A cell whose method
    configuration, task and length E19 already holds runs in E19's experiment (its first rows count as done)."""
    e = cfg["e20"]
    page = cfg["e19"]["page"]
    out = []

    def add(kind: str, length: str, **p):
        for t in tasks:
            if not runs_at(cfg, t, length):
                continue
            if kind == "oracle":
                out.append(oracle_cell(cfg, pool, e["exp"], "e20", t, length, e20_n(cfg, t, length)))
                continue
            c = cell(cfg, e["exp"], "e20", kind, t, length, e20_n(cfg, t, length), **p)
            if length == cfg["e19"]["length"] and pool.home(c["mcfg"], t, length) == cfg["e19"]["exp"]:
                c["exp"] = cfg["e19"]["exp"]
            out.append(c)

    m = e["methods"]
    for length in m["pt"]:
        add("pt", length, page=page, budget=b)
    for length in m["fr"]:
        add("fr", length, page=page, budget=b)
    for length in m["pa"]:
        add("pa", length, page=page, theta=theta, max_budget=max_budget)
    for length in m["m3t"]:
        add("oracle", length)
    for length in m["m0"]:
        add("m0", length)
    if external:
        out += cells_external(cfg, b)
    return out


def external_n(task: str, length: str, n: int) -> int:
    """Items available in a LongCodeQA bucket (D2: 113, 76, 92, 65, 47, 50); InfiniteBench: n spread over the file."""
    if task == "lcb:longcodeqa":
        from pcm.tasks.code.lcb import items
        from pcm.tasks.code.questions import load_code_config

        return min(int(n), len(items(length, load_code_config())))
    return int(n)


def cells_external(cfg: dict, b: int) -> list[dict]:
    x = cfg["e20"]["external"]
    out = []
    for spec in x["cells"]:
        for length in spec["lengths"]:
            n = external_n(spec["task"], length, spec["n"][length])
            for kind in x["methods"]:
                p = {"page": cfg["e19"]["page"], "budget": b} if kind == "pt" else {}
                out.append(cell(cfg, cfg["e20"]["exp"], "e20-external", kind, spec["task"], length, n, **p))
    return out


# ---------------------------------------------------------------- the reading (report)
LENGTHS = ["8k", "16k", "32k", "64k", "128k", "256k", "512k", "1M"]
H7_FAMILIES = ["S1", "S2", "S3", "BABILong", "CR1", "CR2", "CR3"]
CODE_FAMILIES = ("CR1", "CR2", "CR3")
FAMILY_ORDER = ["S1", "S2", "BABILong", "BABILong-ext", "CR1", "CR2", "CR3", "CR4"]
CAUSES = ("missed page", "distraction", "reading")


@lru_cache(maxsize=1)
def _lcb_repos() -> dict:
    """LongCodeQA example id -> repository (the cluster of D-060), from the cached measurements."""
    from pcm.tasks.common import get_tokenizer, load_task_config, repo_path, tokenizer_tag

    tok = get_tokenizer(load_task_config()["tokenizer"])
    out = {}
    for p in sorted((repo_path("data/meta/lcb") / tokenizer_tag(tok)).glob("*.jsonl")):
        for r in JsonlLog(p, id_field="index").rows():
            out[f"lcb-{p.stem}-{int(r['index']):03d}"] = r["repo"]
    return out


def cluster_of_row(r: dict) -> str:
    if r.get("task") == "lcb:longcodeqa":
        return f"lcb:{_lcb_repos().get(r['example_id'], r['example_id'])}"
    return D3.cluster_of(r)


def settings(d: dict) -> dict | None:
    if not (d.get("bstar") and d.get("theta")):
        return None
    return {"bstar": d["bstar"]["bstar"], "theta": d["theta"]["theta"], "max_budget": d["pa_max_budget"]}


def method_rows(cfg: dict, pool: Pool, st: dict, method: str, task: str, length: str, n: int | None = None) -> dict:
    """First n rows of one method's cell (n: section 6.3's N for the cell)."""
    d3 = cfg["_d3"]
    page = cfg["e19"]["page"]
    if method == "N0":
        m = D3.method_config(d3, "native", cfg["reader"], "short" if length == "8k" else "long", task)
        n = n or 100
    elif method == "P-T":
        m = method_config(cfg, "pt", task, page=page, budget=st["bstar"])
    elif method == "P-A":
        m = method_config(cfg, "pa", task, page=page, theta=st["theta"], max_budget=st["max_budget"])
    elif method == "FR":
        m = method_config(cfg, "fr", task, page=page, budget=st["bstar"])
    elif method == "M3t":
        m = method_config(cfg, "oracle", task, "long")
    elif method == "M0":
        m = method_config(cfg, "m0", task)
    else:
        raise ValueError(method)
    if n is None:
        n = int(cfg["e20"]["external"]["cells"][0]["n"].get(length, 100)) if task in EXTERNAL else e20_n(cfg, task, length)
    if task in EXTERNAL:
        n = external_n(task, length, n)
    rows = pool.cell(m, task, length)
    return first_n(rows, n) if len(rows) >= n else {}


def acc_record(cfg: dict, pool: Pool, rows: dict) -> dict | None:
    if not rows:
        return None
    vals, cl = [], []
    for r in rows.values():
        s = score_of(r)
        if s is not None:
            vals.append(s)
            cl.append(cluster_of_row(r))
    a = M.cluster_bootstrap(vals, cl, **bs(cfg))
    ok = [r for r in rows.values() if r["status"] == "ok"]
    pt = [r.get("prompt_tokens") or 0 for r in ok]
    sec = [max((r.get("timings") or {}).get("total_s", 0.0), (r.get("timings") or {}).get("prepare_s", 0.0)) for r in ok]
    return {"accuracy": a["mean"], "lo": a["lo"], "hi": a["hi"], "n": a["n"], "rows": len(rows),
            "skipped": sum(r["status"] == "skipped" for r in rows.values()),
            "failed": sum(r["status"] == "failed" for r in rows.values()),
            "at_budget": D3.at_budget(pool, rows),
            "prompt_tokens": sum(pt) / len(pt) if pt else None, "seconds": sum(sec) / len(sec) if sec else None,
            "evidence_recall": _mean([r.get("evidence_recall") for r in ok])}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


METHOD_LENGTHS = {"N0": ["8k", "16k", "32k"]}


def method_lengths(cfg: dict, method: str) -> list[str]:
    m = cfg["e20"]["methods"]
    return {"N0": ["8k", "16k", "32k"], "P-T": m["pt"], "P-A": m["pa"], "FR": m["fr"], "M3t": m["m3t"], "M0": m["m0"]}[method]


def grid_table(cfg: dict, pool: Pool, st: dict, tasks: list[str]) -> dict:
    """{task: {method: {length: accuracy record}}} for every method and length run (N0: D3's)."""
    out: dict = {}
    for t in tasks:
        for meth in ("N0", "P-T", "P-A", "FR", "M3t", "M0"):
            for L in method_lengths(cfg, meth):
                if meth != "N0" and not runs_at(cfg, t, L):
                    continue
                if meth == "N0" and L == "8k" and "@" in t:
                    rows = first_n(pool.cell(method_config(cfg, "native", t, "short"), t, "8k"), 100)
                else:
                    rows = method_rows(cfg, pool, st, meth, t, L)
                rec = acc_record(cfg, pool, rows)
                if rec is not None:
                    out.setdefault(t, {}).setdefault(meth, {})[L] = rec
    return out


def family_curves(cfg: dict, grid: dict, tasks: list[str]) -> dict:
    """{family: {method: {length: unweighted mean of its tasks' accuracies}}}, where every task of the family that runs
    at that length has its cell."""
    fams: dict = defaultdict(list)
    for t in tasks:
        fams[family_of(cfg, t)].append(t)
    out: dict = {}
    for f, ts in fams.items():
        for meth in ("N0", "P-T", "P-A", "FR", "M3t", "M0"):
            for L in method_lengths(cfg, meth):
                run = [t for t in ts if meth == "N0" or runs_at(cfg, t, L)]
                vals = [grid.get(t, {}).get(meth, {}).get(L) for t in run]
                if run and all(v is not None for v in vals):
                    out.setdefault(f, {}).setdefault(meth, {})[L] = sum(v["accuracy"] for v in vals) / len(vals)
    return out


def ecl_table(cfg: dict, grid: dict, curves: dict, tasks: list[str], tcfg: dict, ccfg: dict) -> dict:
    """ECL90 of P-T at B* per family (D-069 item 11): reference N0 8K, floor max(30%, 2 x mean chance)."""
    out = {}
    for f, c in curves.items():
        ref = (c.get("N0") or {}).get("8k")
        if ref is None:
            continue
        ts = [t for t in tasks if family_of(cfg, t) == f]
        ch = sum(chance(t, tcfg, ccfg) for t in ts) / len(ts)
        curve = {"8k": ref, **{L: v for L, v in (c.get("P-T") or {}).items() if L != "8k"}}
        e = M.ecl90(curve, ref, ch, LENGTHS, ratio=0.9, floor_min=0.3)
        n0 = {L: v / ref if ref else None for L, v in (c.get("N0") or {}).items()}
        out[f] = {**e, "chance": ch, "curve": curve, "n0_ratio": n0, "tasks": ts}
    return out


def at_least(ecl: str | None, length: str) -> bool:
    return ecl is not None and LENGTHS.index(ecl) >= LENGTHS.index(length)


def h7(ecl: dict) -> dict:
    fams = [f for f in H7_FAMILIES if f in ecl]
    out = {"families": fams}
    for L in ("256k", "1M"):
        ok = [f for f in fams if at_least(ecl[f]["ecl"], L)]
        strong = bool(fams) and len(ok) == len(fams)
        weak = len(ok) >= 3 and "BABILong" in ok and any(f in ok for f in CODE_FAMILIES)
        out[L] = {"reaching": ok, "not_reaching": [f for f in fams if f not in ok], "strong": strong, "weak": weak}
    return out


def paired_rows(cfg: dict, a: dict, b: dict) -> tuple:
    A, B, CL, same, ta, tb = [], [], [], [], [], []
    for ex in sorted(set(a) & set(b)):
        sa, sb = score_of(a[ex]), score_of(b[ex])
        if sa is None or sb is None:
            continue
        A.append(sa)
        B.append(sb)
        CL.append(cluster_of_row(a[ex]))
        same.append((a[ex].get("prediction") or "") == (b[ex].get("prediction") or ""))
        ta.append(a[ex].get("prompt_tokens") or 0)
        tb.append(b[ex].get("prompt_tokens") or 0)
    return A, B, CL, same, ta, tb


def paired_record(cfg: dict, a: dict, b: dict) -> dict | None:
    A, B, CL, same, ta, tb = paired_rows(cfg, a, b)
    if not A:
        return None
    p = M.paired_cluster_bootstrap(A, B, CL, **bs(cfg))
    p.update({"identical": sum(same) / len(same), "tokens_a": sum(ta) / len(ta), "tokens_b": sum(tb) / len(tb)})
    return p


def h11c(cfg: dict, pool: Pool, st: dict, core: list[str]) -> dict:
    """P-A - P-T(B*) pooled over the core set at 128K, 256K and 1M (D-069 item 13)."""
    A, B, CL, same, ta, tb, missing, per = [], [], [], [], [], [], [], {}
    for L in ("128k", "256k", "1M"):
        for t in core:
            a, b = method_rows(cfg, pool, st, "P-A", t, L), method_rows(cfg, pool, st, "P-T", t, L)
            if not a or not b:
                missing.append(f"{t} {L}")
                continue
            r = paired_rows(cfg, a, b)
            for acc, x in zip((A, B, CL, same, ta, tb), r):
                acc += x
            per[f"{t} {L}"] = paired_record(cfg, a, b)
    if missing:
        return {"read": False, "missing": missing}
    p = M.paired_cluster_bootstrap(A, B, CL, **bs(cfg))
    tok_a, tok_b = sum(ta) / len(ta), sum(tb) / len(tb)
    p.update({"read": True, "identical": sum(same) / len(same), "tokens_pa": tok_a, "tokens_pt": tok_b,
              "token_ratio": tok_a / tok_b if tok_b else None, "per_cell": per})
    p["ci_ok"] = p["lo"] > -0.03 + EPS
    p["tokens_ok"] = tok_a <= 0.75 * tok_b + EPS
    p["holds"] = bool(p["ci_ok"] and p["tokens_ok"])
    return p


def decomposition(cfg: dict, pool: Pool, core: list[str], le: dict | None) -> dict:
    """Selection loss FR(b) - P-T(b) and distraction loss M3t - FR(b) per family at 128K (D-069 item 14)."""
    e = cfg["e19"]
    n = int(e["n"])
    fams: dict = defaultdict(list)
    for t in core:
        fams[family_of(cfg, t)].append(t)
    fams["core"] = list(core)
    out = {}
    for f, ts in fams.items():
        rec = {"budgets": {}}
        m3 = {}
        for t in ts:
            for ex, r in first_n(pool.cell(method_config(cfg, "oracle", t, "long"), t, e["length"]), n).items():
                m3[ex] = r
        for page, budgets in ((e["page"], e["budgets"]), (e["small_page"]["page"], e["small_page"]["budgets"])):
            for b in budgets:
                pt, fr = {}, {}
                for t in ts:
                    pt.update(first_n(pool.cell(method_config(cfg, "pt", t, page=page, budget=b), t, e["length"]), n))
                    fr.update(first_n(pool.cell(method_config(cfg, "fr", t, page=page, budget=b), t, e["length"]), n))
                key = f"p{page}-b{b}"
                rec["budgets"][key] = {
                    "pt": _mean([score_of(r) for r in pt.values()]), "fr": _mean([score_of(r) for r in fr.values()]),
                    "m3t": _mean([score_of(r) for r in m3.values()]),
                    "selection_loss": paired_record(cfg, fr, pt), "distraction_loss": paired_record(cfg, m3, fr),
                    "pt_tokens": _mean([r.get("prompt_tokens") for r in pt.values() if r["status"] == "ok"]),
                    "fr_tokens": _mean([r.get("prompt_tokens") for r in fr.values() if r["status"] == "ok"]),
                    "pt_recall": _mean([r.get("evidence_recall") for r in pt.values() if r["status"] == "ok"])}
        if le is not None:
            rec["leff"] = (le["families"].get(f) or {}).get("leff") if f != "core" else le["reader"]["leff"]
        out[f] = rec
    return out


def failure_cause(r: dict, oracle_row: dict | None, facts_of: dict) -> tuple[str, dict]:
    """D-069 item 15: missed page, distraction or reading (A8's supporting facts for BABILong qa1 and qa2)."""
    from a8_summary import supporting_facts

    sel = r.get("selection") or {}
    kept, ranks = sel.get("kept_pages"), sel.get("evidence_page_ranks") or []
    task = r["task"]
    det: dict = {"evidence_recall": r.get("evidence_recall")}
    missed = None
    if task in ("babilong:qa1", "babilong:qa2"):
        facts = facts_of.get(r["example_id"])
        sup = supporting_facts(task.split(":")[1], facts, r["question"], r["answers"][0]) if facts else None
        if sup is not None and len(ranks) == len(facts) and kept:
            missed = any(ranks[i] > kept for i in sup)
            det["supporting_page_ranks"] = [ranks[i] for i in sup]
    if missed is None:
        rec = r.get("evidence_recall")
        missed = rec is not None and rec < 1.0 - EPS
        det["by"] = "every evidence item"
    if missed:
        return "missed page", det
    if oracle_row is None or score_of(oracle_row) is None:
        return "kept, oracle not run", det
    return ("distraction" if score_of(oracle_row) == 1.0 else "reading"), det


def failures(cfg: dict, pool: Pool, st: dict, tasks: list[str]) -> dict:
    from pcm.tasks import babilong as BL
    from pcm.tasks.common import get_tokenizer, load_task_config

    tcfg = load_task_config()
    tok = get_tokenizer(tcfg["tokenizer"])
    out: dict = {"counts": {}, "ten": []}
    for L in ("256k", "1M"):
        facts_of = {}
        for t in tasks:
            if t in ("babilong:qa1", "babilong:qa2") and runs_at(cfg, t, L):
                name = t.split(":")[1]
                for r in JsonlLog(BL.meta_file(name, L, tok, tcfg), id_field="index").rows():
                    facts_of[f"babilong-{name}-{L}-{int(r['index']):03d}"] = [f["text"] for f in r["facts"]]
        by: dict = defaultdict(list)
        for t in tasks:
            if not runs_at(cfg, t, L):
                continue
            pt = method_rows(cfg, pool, st, "P-T", t, L)
            m3 = method_rows(cfg, pool, st, "M3t", t, L) if L == "256k" else {}
            for ex, r in sorted(pt.items(), key=lambda kv: kv[1].get("index") or 0):
                s = score_of(r)
                if s is None or s == 1.0:
                    continue
                c, det = failure_cause(r, m3.get(ex), facts_of)
                by[(family_of(cfg, t), c)].append({"id": ex, "task": t, "length": L, "index": r.get("index"),
                                                   "question": r.get("question"), "answers": r.get("answers"),
                                                   "prediction": r.get("prediction"), "cause": c, "detail": det})
        out["counts"][L] = {f"{f} | {c}": len(v) for (f, c), v in sorted(by.items())}
        if L == "256k":
            queue = [(c, f) for c in CAUSES for f in FAMILY_ORDER if by.get((f, c))]
            pos: dict = defaultdict(int)
            while len(out["ten"]) < 10 and any(pos[k] < len(by[k[::-1]]) for k in queue):
                for c, f in queue:
                    if len(out["ten"]) >= 10:
                        break
                    v = by[(f, c)]
                    if pos[(c, f)] < len(v):
                        out["ten"].append(v[pos[(c, f)]])
                        pos[(c, f)] += 1
    return out


def cost_table(cfg: dict, grid: dict) -> dict:
    """Mean prompt tokens, seconds and reader FLOPs per question, per method and length (D-069 item 16)."""
    from pcm import cost as C

    rc = C.reader_config(cfg["_d3"]["readers"][cfg["reader"]])
    ec = C.reader_config("embedder")
    by: dict = defaultdict(lambda: {"tokens": [], "seconds": [], "length_tokens": []})
    for t, meths in grid.items():
        for meth, Ls in meths.items():
            for L, rec in Ls.items():
                if rec.get("prompt_tokens") is None:
                    continue
                by[(meth, L)]["tokens"].append(rec["prompt_tokens"])
                by[(meth, L)]["seconds"].append(rec["seconds"])
    out = {}
    for (meth, L), v in sorted(by.items()):
        tok = sum(v["tokens"]) / len(v["tokens"])
        nominal = {"8k": 8192, "16k": 16384, "32k": 32768, "64k": 65536, "128k": 131072, "256k": 262144,
                   "512k": 524288, "1M": 1048576}.get(L)
        out[f"{meth} {L}"] = {"prompt_tokens": tok, "seconds": sum(v["seconds"]) / len(v["seconds"]),
                              "reader_flops": C.forward_flops(rc, int(tok)),
                              "ingest_flops_per_doc": C.ingest_flops(ec, nominal) if (nominal and meth in ("P-T", "P-A", "FR")) else None}
    return out


def external_table(cfg: dict, pool: Pool, st: dict) -> dict:
    out = {}
    for spec in cfg["e20"]["external"]["cells"]:
        for L in spec["lengths"]:
            pt = method_rows(cfg, pool, st, "P-T", spec["task"], L, spec["n"][L])
            m0 = method_rows(cfg, pool, st, "M0", spec["task"], L, spec["n"][L])
            out[f"{spec['task']} {L}"] = {"P-T": acc_record(cfg, pool, pt), "M0": acc_record(cfg, pool, m0),
                                          "P-T - M0": paired_record(cfg, pt, m0) if pt and m0 else None}
    return out


# ---------------------------------------------------------------- summary
def commits(pool: Pool, names: list[str]) -> dict:
    out: dict = defaultdict(int)
    dirty = 0
    for r in pool.by_id.values():
        if r.get("exp") in names:
            out[r.get("git_commit")] += 1
            dirty += bool(r.get("git_dirty"))
    return {"by_commit": dict(out), "dirty_rows": dirty}


def summarize(cfg: dict) -> dict:
    from pcm.tasks.code.questions import load_code_config
    from pcm.tasks.common import load_task_config

    tcfg, ccfg = load_task_config(), load_code_config()
    pool = Pool(cfg)
    d = derived(cfg, pool, tcfg, ccfg)
    out: dict = {"derived": d}
    st = settings(d)
    if st is None or d.get("retained") is None:
        out["incomplete"] = "the derived settings are not complete yet"
        return out
    tasks, core = d["retained"], d["core"]
    grid = grid_table(cfg, pool, st, tasks)
    curves = family_curves(cfg, grid, tasks)
    ecl = ecl_table(cfg, grid, curves, tasks, tcfg, ccfg)
    e19 = e19_accs(cfg, pool, core)
    held_out = {}
    for t in core:  # P-T(B*) at 128K on examples 50-99, which did not choose B* (D-069 item 6)
        rows = method_rows(cfg, pool, st, "P-T", t, "128k")
        late = {k: r for k, r in rows.items() if (r.get("index") or 0) >= int(cfg["e19"]["n"])}
        held_out[t] = acc_record(cfg, pool, late)
    pa19 = {t: acc_record(cfg, pool, first_n(pool.cell(method_config(cfg, "pa", t, page=cfg["e19"]["page"], theta=st["theta"],
                                                                     max_budget=st["max_budget"]), t, "128k"), int(cfg["e19"]["n"])))
            for t in core}
    out.update({
        "settings": st, "tasks": tasks, "core": core, "grid": grid, "family_curves": curves, "ecl90": ecl,
        "h7": h7(ecl), "h11c": h11c(cfg, pool, st, core), "decomposition": decomposition(cfg, pool, core, d.get("leff")),
        "e19_accuracies": e19, "e19_pa": pa19, "pt_128k_held_out": held_out,
        "failures": failures(cfg, pool, st, tasks), "cost": cost_table(cfg, grid), "external": external_table(cfg, pool, st),
        "commits": commits(pool, exps(cfg)[2:]),
    })
    return out


def _pct(x, d=1):
    return "-" if x is None else f"{100 * x:.{d}f}"


def tables(s: dict) -> str:
    md = ["# D4 tables (generated by scripts/d4_summary.py)", ""]
    d = s["derived"]
    md += ["## Wording fix (D-068, D-070)", "",
           "| Task | train accuracy: old, a2, b2 (superseded a, b) | adopted | floor 8K | no-context 128K | oracle 128K | passes |",
           "|---|---|---|---|---|---|---|"]
    for base, w in d["wording"].items():
        tr, sup = w["train"], w.get("superseded") or {}
        accs = ", ".join(_pct((tr.get(t) or {}).get("accuracy")) for t in tr)
        accs += " (" + ", ".join(_pct(v.get("accuracy")) for v in sup.values()) + ")"
        f = d["after_fix"].get(base) or {}
        md.append(f"| {base} | {accs} | {w.get('adopted') or 'none'} | {_pct((f.get('floor') or {}).get('accuracy'))} | "
                  f"{_pct((f.get('no_context') or {}).get('accuracy'))} | {_pct((f.get('oracle') or {}).get('accuracy'))} | "
                  f"{f.get('passes')} |")
    if "settings" not in s:
        return "\n".join(md + ["", s.get("incomplete", "")]) + "\n"
    st = s["settings"]
    md += ["", f"Core set: {', '.join(s['core'])}. Retained tasks: {', '.join(s['tasks'])}.",
           f"B* = {st['bstar']}; reader L_eff = {d['leff']['reader']['leff']}; P-A maximum {st['max_budget']}; theta {st['theta']}.", ""]
    md += ["## E19 decomposition at 128K (family means; first 50 per task)", ""]
    for f, rec in s["decomposition"].items():
        md += [f"### {f} (L_eff {rec.get('leff')})", "", "| setting | P-T | FR | M3t | selection loss [CI] | distraction loss [CI] | P-T tokens |",
               "|---|---|---|---|---|---|---|"]
        for k, v in rec["budgets"].items():
            sl, dl = v["selection_loss"] or {}, v["distraction_loss"] or {}
            md.append(f"| {k} | {_pct(v['pt'])} | {_pct(v['fr'])} | {_pct(v['m3t'])} | {_pct(sl.get('diff'))} "
                      f"[{_pct(sl.get('lo'))}, {_pct(sl.get('hi'))}] | {_pct(dl.get('diff'))} [{_pct(dl.get('lo'))}, "
                      f"{_pct(dl.get('hi'))}] | {v['pt_tokens'] and round(v['pt_tokens'])} |")
        md.append("")
    md += ["## Accuracy against length (family means)", ""]
    for f, c in s["family_curves"].items():
        md += [f"### {f}", "", "| method | " + " | ".join(LENGTHS) + " |", "|---|" + "---|" * len(LENGTHS)]
        for meth, v in c.items():
            md.append(f"| {meth} | " + " | ".join(_pct(v.get(L)) for L in LENGTHS) + " |")
        md.append("")
    md += ["## ECL90 of P-T at B*", "", "| family | reference | floor | ECL90 | stopped at |", "|---|---|---|---|---|"]
    for f, e in s["ecl90"].items():
        md.append(f"| {f} | {_pct(e['reference'])} | {_pct(e['floor'])} | {e['ecl']} | {e.get('stopped_at')} |")
    h = s["h7"]
    md += ["", f"H7 families: {h['families']}"]
    for L in ("256k", "1M"):
        md.append(f"H7-{L}: reaching {h[L]['reaching']}; strong {h[L]['strong']}; weak {h[L]['weak']}")
    hc = s["h11c"]
    if hc.get("read"):
        md += ["", f"H11(c): P-A - P-T(B*) {_pct(hc['diff'])} [{_pct(hc['lo'])}, {_pct(hc['hi'])}] points over {hc['n']} pairs; "
                   f"tokens {hc['tokens_pa']:.0f} vs {hc['tokens_pt']:.0f} (ratio {hc['token_ratio']:.3f}); holds {hc['holds']}"]
    md += ["", "## Cost per question (reader FLOPs at mean prompt length only, see measurements.md for full costs)", "", "| method length | prompt tokens | seconds | reader FLOPs |", "|---|---|---|---|"]
    for k, v in s["cost"].items():
        md.append(f"| {k} | {v['prompt_tokens']:.0f} | {v['seconds']:.2f} | {v['reader_flops']:.2e} |")
    md += ["", "## External code tasks", "", "| task length | P-T | M0 | P-T - M0 [CI] |", "|---|---|---|---|"]
    for k, v in s["external"].items():
        p = v["P-T - M0"] or {}
        md.append(f"| {k} | {_pct((v['P-T'] or {}).get('accuracy'))} | {_pct((v['M0'] or {}).get('accuracy'))} | "
                  f"{_pct(p.get('diff'))} [{_pct(p.get('lo'))}, {_pct(p.get('hi'))}] |")
    md += ["", "## Failures of P-T at B*", "", json.dumps(s["failures"]["counts"], indent=1), ""]
    return "\n".join(md) + "\n"


def main() -> int:
    cfg = load_config()
    s = summarize(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(OUT / "summary.json", s)
    atomic_write_text(OUT / "tables.md", tables(s).rstrip() + "\n")
    print(f"wrote {OUT / 'summary.json'} and tables.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
