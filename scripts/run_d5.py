"""E21 dense YaRN and matched KV controls. See D-071."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics as stat
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pcm.eval import runner as R
from pcm.health import preflight
from pcm.readers import backend_identity, resolve_backend
from pcm.runlog import JsonlLog, atomic_write_json
from pcm.tasks.common import load_task_config
from run_a4 import Session


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def config():
    cfg = yaml.safe_load((ROOT / "configs/d5_dense_8b.yaml").read_text(encoding="utf-8"))
    cfg["d3"] = yaml.safe_load((ROOT / cfg["base"]).read_text(encoding="utf-8"))
    return cfg


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def grid(cfg):
    cells = []
    for length, (main, other) in cfg["lengths"].items():
        for task in cfg["core"] + cfg["diagnostics"]:
            control = task in cfg["controls"]
            cells.append((length, task, main, control))
            if control:
                cells.append((length, task, other, True))
    ext = cfg["external"]
    return cells + [(ext["length"], ext["task"], ext["kv"], True)]


def examples(cfg, task, length, n, tc):
    if task == cfg["external"]["task"]:
        # Keep the ordering and IDs of the D4 external comparison panel.
        import d4_summary as d4
        panel = d4.load_config()["e20"]["external"]["cells"]
        n0 = next(c["n"][length] for c in panel if c["task"] == task)
        return R.load_examples(task, length, n0, cfg["seed"], tc)[:n]
    return R.load_examples(task, length, n, cfg["seed"], tc)


def method(cfg, limit, kv, cache):
    base = cfg["d3"]
    orig, align = cfg["orig_ctx"], cfg["alignment"]
    factor = math.ceil(10 * limit / orig) / 10
    size = math.ceil(limit / align) * align
    reader = base["readers"][cfg["reader"]]
    backend = dict(base["backend"], reader=reader, ctx_size=size, cache_type_k=kv,
                   cache_type_v=kv, cache_prompt=cache, yarn_factor=factor)
    # The native method sends the complete prompt. The server applies YaRN.
    return dict(base["common"], method="native", reader=reader, window=size, backend=backend,
                name=f"m1-{reader}-{size}-x{factor:g}-{kv}-cache{int(cache)}")


def measure(cfg, tc):
    from transformers import AutoTokenizer

    reader = cfg["d3"]["readers"][cfg["reader"]]
    t7 = read(cfg["cache_test"])["tests"]["T7"]
    if t7["reader"] != reader or not t7["identical"]["shared_prefix"] or not all(t7["identical"].values()):
        raise ValueError("T7 required for code document caching")
    probe = R.Native(method(cfg, cfg["orig_ctx"], "f16", False))
    tok = AutoTokenizer.from_pretrained(probe.tokenizer_dir(), local_files_only=True)
    tok.model_max_length = 10**12
    probe.prep_tokenizer = tok
    groups, limits, records = {}, defaultdict(int), {}
    for length, task, kv, fixed in grid(cfg):
        key = (length, task)
        if key in records:
            continue
        group = (length, "code" if task.startswith("code:") else task)
        groups[key] = group
        rows = []
        n = cfg["fixed_n"] if fixed else max(cfg["candidates"])
        for ex in examples(cfg, task, length, n, tc):
            prefix, ctx, suffix = probe._segments(ex, R.prompt_for(ex, tc))
            prompt = len(prefix) + len(ctx) + len(suffix)
            budget = probe.max_new(ex)
            limits[group] = max(limits[group], prompt + budget)
            rows.append(dict(id=ex["id"], doc=ex.get("doc_id"), tokens=prompt, budget=budget,
                             prefix=len(prefix) + len(ctx)))
        if len({r["id"] for r in rows}) != n:
            raise ValueError(key)
        records[key] = rows
        print(length, task, n, limits[group], flush=True)
    plan = []
    for length, task, kv, fixed in grid(cfg):
        group = groups[length, task]
        m = method(cfg, limits[group], kv, task.startswith("code:"))
        spec = resolve_backend(m["backend"])
        if spec["server_args"]["rope"]["orig_ctx"] != cfg["orig_ctx"]:
            raise ValueError("unexpected YaRN original context")
        plan.append(dict(task=task, length=length, kv=kv, fixed=fixed, m=m, hash=R.method_hash(m),
                         backend=backend_identity(m["backend"]), limit=limits[group],
                         beyond_vendor=m["backend"]["yarn_factor"] > 4, rows=records[length, task]))
    return dict(config_sha256=digest(cfg), cells=plan)


def groups(cells):
    batches = defaultdict(list)
    for c in cells:
        key = (c["length"], c["hash"], "code" if c["task"].startswith("code:") else c["task"])
        batches[key].append(c)
    for batch in batches.values():
        if len(batch) > 1:
            for same in zip(*(c["rows"] for c in batch), strict=True):
                if not same[0]["doc"] or len({r["doc"] for r in same}) != 1:
                    raise ValueError("code document mismatch")
    return list(batches.values())


def target(c, n, cfg):
    return cfg["fixed_n"] if c["fixed"] else n


def row_id(c, item):
    return c["hash"] + ":" + item["id"]


def journal(folder):
    return list(JsonlLog(folder / "runs.jsonl").rows())


def coverage(cells, attempts, n, cfg, pilot=False):
    expected = {row_id(c, item) for c in cells for item in c["rows"][:n if pilot else target(c, n, cfg)]}
    last = {r["id"]: r for r in attempts}
    final = Counter(last[k]["status"] if k in last else "missing" for k in expected)
    failed = {r["id"] for r in attempts if r["status"] == "failed"}
    return dict(expected=len(expected), attempts=dict(Counter(r["status"] for r in attempts)),
                final=dict(final), recovered=sum(last[k]["status"] == "ok" for k in failed),
                unexpected=sorted(last.keys() - expected), dirty=sum(bool(r["git_dirty"]) for r in attempts),
                complete=final["ok"] == len(expected) and last.keys() == expected
                and not any(r["git_dirty"] for r in attempts))


def seconds(r):
    t = r["timings"]
    return max(t["total_s"], t["prepare_s"])


def check_batch(batch, last, cfg, reference):
    # Short suffix evaluations are not comparable with a cold prefill benchmark.
    cold = []
    for i in range(cfg["pilot_n"]):
        for pos, c in enumerate(batch):
            item = c["rows"][i]
            r = last[row_id(c, item)]
            if r["status"] != "ok" or r["prompt_tokens"] != item["tokens"] or r["git_dirty"]:
                raise ValueError(f"invalid pilot {r['id']}")
            t = r["timings"]
            if pos:
                if t["prompt_n"] > item["tokens"] - item["prefix"] + 1:
                    raise ValueError(f"shared document prefix not reused: {r['id']}")
            else:
                cold.append(t["prompt_tok_per_s"])
    tokens = stat.median(r["tokens"] for r in batch[0]["rows"][:cfg["pilot_n"]])
    nearest = min(reference, key=lambda x: abs(int(x) - tokens))
    ref = reference[nearest]["prompt_tok_per_s"]
    med = stat.median(cold)
    if not math.isfinite(med) or med <= 0 or med * cfg["throughput"]["stop_ratio"] < ref:
        raise RuntimeError(f"throughput stop: {med} vs {ref} tok/s")
    return dict(task=batch[0]["task"], length=batch[0]["length"], kv=batch[0]["kv"],
                reference_cell=nearest, reference=ref, median=med, ratio=ref / med)


def project(cfg, cells, last, spent):
    p = cfg["pilot_n"]
    means = [stat.mean(seconds(last[row_id(c, r)]) for r in c["rows"][:p]) for c in cells]
    pilot_work = p * sum(means)
    if not 0 < pilot_work < math.inf:
        raise ValueError("invalid pilot time")
    # Include measured overhead proportionally. Never discount row time.
    overhead = max(1., spent / pilot_work)
    hours = {str(n): sum(t * target(c, n, cfg) for t, c in zip(means, cells)) * overhead / 3600
             for n in cfg["candidates"]}
    chosen = max((int(k) for k, h in hours.items() if h <= cfg["cap_hours"]), default=None)
    return dict(n=chosen, hours=hours, pilot_seconds=spent, overhead_factor=overhead,
                cells=[dict(task=c["task"], length=c["length"], kv=c["kv"], seconds=t)
                       for c, t in zip(cells, means)])


def benchmark(cfg, cells):
    refs = read(cfg["throughput"]["reference"])["readers"][cells[0]["m"]["reader"]]["cells"]
    # Planning scenario, not an E21 measurement. One cold prefill per code document.
    p = cfg["pilot_n"]
    tokens = sum(r["tokens"] for b in groups(cells) for r in b[0]["rows"][:p])
    fastest_long = refs[max(refs, key=int)]["prompt_tok_per_s"]
    t9 = read(cfg["cache_test"])["tests"]["T9"]
    print(f"{len(cells)*p} pilot questions, {tokens:,} cold prompt tokens")
    print(f"At D0 32K speed {fastest_long:.1f} tok/s: {tokens / fastest_long / 3600:.2f} h before decoding")
    long_rate = t9["timings"]["prompt_tok_per_s"]
    print(f"At D0 100K speed {long_rate:.1f} tok/s: {tokens / long_rate / 3600:.2f} h before decoding")
    return refs


def execute(cfg, plan, stage, retry, tc, folder, dry_run=False):
    from pcm.env import collect_env
    from pcm.readers.server import total_vram_used_mib
    from filelock import FileLock

    cells = plan["cells"]
    batches = groups(cells)
    refs = benchmark(cfg, cells)
    if stage == "plan":
        return
    pilot = stage == "pilot"
    p = cfg["pilot_n"]
    if stage == "full":
        projection = read(folder / "projection.json")
        if projection["plan"] != digest(plan) or not projection["n"]:
            raise ValueError("no eligible projection for this plan")
        n = projection["n"]
        if n not in cfg["candidates"] or not projection["hours"][str(n)] <= cfg["cap_hours"]:
            raise ValueError("projection exceeds the registered cap or uses an invalid N")
    else:
        n = p
    if stage == "audit":
        projection = read(folder / "projection.json") if (folder / "projection.json").exists() else {}
        n = projection.get("n") or p
        print(coverage(cells, journal(folder), n, cfg, pilot=n == p))
        return
    with FileLock(str(ROOT / "logs" / (cfg["exp"] + ".lock")), timeout=0):
        env = collect_env()
        if not dry_run and env["git_dirty"] is not False:
            raise RuntimeError("commit code and configuration before inference")
        attempts = journal(folder)
        audit = coverage(cells, attempts, n, cfg, pilot)
        if audit["unexpected"] or audit["dirty"]:
            raise ValueError(audit)
        last = {r["id"]: r for r in attempts}
        checks = []
        ledger = JsonlLog(folder / "usage.jsonl")
        history = list(ledger.rows())
        spent = sum(x["seconds"] for x in history)
        peak = max((x["peak_gib"] for x in history), default=0)
        if not pilot:
            for batch in batches:
                check_batch(batch, last, cfg, refs)
            # Charge interrupted pilot work once, separately from the measured row rates.
            recovery = folder / "pilot_recovery.json"
            if recovery.exists():
                record = read(recovery)
                reserve = record["reserve_seconds"]
                if record["plan"] != projection["plan"] or not 0 <= reserve < math.inf:
                    raise ValueError("invalid interruption allowance")
                spent += reserve
                if projection["hours"][str(n)] + reserve / 3600 > cfg["cap_hours"]:
                    raise ValueError("projection plus interruption exceeds the cap")
            if dry_run:
                print(audit)
                print(f"Full inputs validated. N={n}, charged {spent/3600:.3f} h. No inference.")
                return
        session = Session()
        try:
            for batch in batches:
                first = batch[0]
                want = p if pilot else target(first, n, cfg)
                m = first["m"]
                start = time.perf_counter()
                jobs = []
                for i in range(want):
                    pending = []
                    for c in batch:
                        k = row_id(c, c["rows"][i])
                        status = last.get(k, {}).get("status")
                        if status is None or (retry and status == "failed"):
                            pending.append(c)
                    if pending:
                        jobs.append((i, pending))
                if jobs:
                    if session.reader_key != R.make_method(m).reader_key():
                        session.current = None
                        R.release_readers()
                        session.reader_key = None
                        free = preflight(m["min_free_vram_gib"], m["min_free_ram_gib"], 1., folder)
                        print(free)
                        used = total_vram_used_mib()
                        # Section 4.4, 36 layers, eight 128-d KV heads, Q8 weights plus buffers.
                        bpe = {"f16": 2, "q8_0": 34/32, "q4_0": 18/32}[first["kv"]]
                        need = 9.6 + 2 * 36 * 8 * 128 * bpe * m["window"] / 2**30
                        if used is None or free["total_vram_gib"] - used / 1024 < need:
                            raise RuntimeError(f"GPU busy or unavailable: {used} MiB used")
                    data = {c["task"]: examples(cfg, c["task"], c["length"], want, tc) for c in batch}
                    for c in batch:
                        if [x["id"] for x in data[c["task"]]] != [r["id"] for r in c["rows"][:want]]:
                            raise ValueError("panel changed")
                    inst = session.method_for(m)
                    for i, pending in jobs:
                        if spent + time.perf_counter() - start >= cfg["cap_hours"] * 3600:
                            raise RuntimeError("E21 time cap reached")
                        for c in pending:
                            if not pilot:
                                estimate = next(x["seconds"] for x in projection["cells"] if
                                                (x["task"], x["length"], x["kv"]) ==
                                                (c["task"], c["length"], c["kv"]))
                                if spent + time.perf_counter() - start + estimate > cfg["cap_hours"] * 3600:
                                    raise RuntimeError("next question projected beyond the E21 cap")
                            R.run(m, c["task"], c["length"], None, seed=cfg["seed"], exp=cfg["exp"],
                                  pilot=pilot, pilot_n=1, retry_failed=retry, method=inst, cfg=tc,
                                  examples=[data[c["task"]][i]])
                        elapsed = time.perf_counter() - start
                        device = inst.engine.vram().get("peak_device_used_gib") or 0
                        peak = max(peak, device)
                        ledger.append(dict(id=time.time_ns(), seconds=elapsed, peak_gib=device,
                                           method=first["hash"], task=first["task"], index=i))
                        spent += elapsed
                        start = time.perf_counter()
                    del inst, data
                    last = {r["id"]: r for r in journal(folder)}
                checks.append(check_batch(batch, last, cfg, refs))
                print(checks[-1], f"peak {peak:.2f} GiB, elapsed {spent/3600:.3f} h", flush=True)
        finally:
            R.release_readers()
            audit = coverage(cells, journal(folder), n, cfg, pilot)
            atomic_write_json(folder / f"audit_{stage}.json", audit)
            print(audit)
            atomic_write_json(folder / "env.json", dict(env, backends={c["hash"]: c["backend"] for c in cells}))
        if not audit["complete"] or not peak:
            raise ValueError("incomplete coverage or missing device telemetry")
        if pilot:
            result = dict(project(cfg, cells, last, spent), plan=digest(plan), peak_gib=peak, checks=checks)
            JsonlLog(folder / "projections.jsonl").append(dict(result, id=time.time_ns()))
            atomic_write_json(folder / "projection.json", result)
            print("GPU-hours by N", result["hours"], "selected", result["n"], "peak GiB", peak)
            if not result["n"]:
                raise SystemExit("STOP: no allowed N fits the cap")


def main():
    from pcm.health import classify_failure, interruption_record, EXIT_GPU_LOST

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["plan", "pilot", "full", "audit"], required=True)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="verify a pilot or full launch without inference")
    args = ap.parse_args()
    cfg = config()
    folder = ROOT / "results" / cfg["exp"]
    path = folder / "plan.json"
    tc = load_task_config()
    try:
        if not path.exists():
            if args.stage != "plan" or (folder / "runs.jsonl").exists():
                raise ValueError("missing plan, run --stage plan before pilot")
            print(preflight(2., 2., 1., ROOT))
            plan = measure(cfg, tc)
            folder.mkdir(exist_ok=True)
            atomic_write_json(path, plan)
        plan = read(path)
        if plan["config_sha256"] != digest(cfg):
            raise ValueError("configuration changed")
        cells = plan["cells"]
        if [(c["length"], c["task"], c["kv"], c["fixed"]) for c in cells] != grid(cfg):
            raise ValueError("grid mismatch")
        for c in cells:
            if c["hash"] != R.method_hash(c["m"]) or digest(c["backend"]) != digest(backend_identity(c["m"]["backend"])):
                raise ValueError("backend changed")
        if args.dry_run:
            if args.stage not in ("pilot", "full"):
                ap.error("--dry-run requires pilot or full")
            print(preflight(2., 2., 1., folder))
            for c in cells:
                spec = resolve_backend(c["m"]["backend"])
                for key in ("gguf", "exe", "hf_dir"):
                    if not Path(spec[key]).exists():
                        raise FileNotFoundError(spec[key])
                if not isinstance(R.make_method(c["m"]), R.Native):
                    raise ValueError(c["task"])
            if args.stage == "full":
                return execute(cfg, plan, args.stage, args.retry_failed, tc, folder, dry_run=True)
            print(coverage(cells, journal(folder), cfg["pilot_n"], cfg, pilot=True))
            benchmark(cfg, cells)
            print("Pilot inputs validated. No inference.")
            return
        execute(cfg, plan, args.stage, args.retry_failed, tc, folder)
    except Exception as exc:
        if classify_failure(exc) == "gpu_lost":
            atomic_write_json(folder / f"interrupted_{time.time_ns()}.json", interruption_record(exc))
            raise SystemExit(EXIT_GPU_LOST) from exc
        raise


if __name__ == "__main__":
    main()
