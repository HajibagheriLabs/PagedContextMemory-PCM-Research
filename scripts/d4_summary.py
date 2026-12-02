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
from pcm.runlog import JsonlLog  # noqa: E402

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
        rec = {"complete": complete, "train": acc}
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
