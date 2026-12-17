"""E21 matched panel check, then H8 and secondary comparisons once complete."""
import argparse
import statistics as stat
from collections import defaultdict

import run_d5 as d
import d4_summary as d4
from pcm.eval.metrics import ecl90, paired_cluster_bootstrap


def ratio(pairs):
    return sum(a for a, b in pairs) / sum(b for a, b in pairs)


def passed(cfg, lower, tokens):
    rule = cfg["h8"]
    return lower * 100 > rule["margin_pp"] and tokens >= rule["token_ratio"]


def compare(cfg, pairs):
    b = cfg["bootstrap"]
    left, right = zip(*pairs)
    if any(a["example_id"] != z["example_id"] for a, z in pairs):
        raise ValueError("unpaired IDs")
    scores = [[r["score"] for r in rows] for rows in (left, right)]
    ci = paired_cluster_bootstrap(*scores, [d4.cluster_of_row(r) for r in left],
                                  n_resamples=b["resamples"], seed=b["seed"], ci=b["ci"])
    return dict(ci, left=stat.mean(scores[0]), right=stat.mean(scores[1]),
                right_over_left_tokens=ratio([(z["prompt_tokens"], a["prompt_tokens"]) for a, z in pairs]))


def dense_ecl(series, ref, lengths):
    """Use the common first-crossing rule, including missing native lengths."""
    result = ecl90(series, series['8k'], ref['chance'], ['8k', '16k', '32k', *lengths])
    return dict(dense=result['ecl'], stopped_at=result['stopped_at'], pt=ref['ecl'], dense_curve=series)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel-only", action="store_true")
    args = ap.parse_args()
    cfg = d.config()
    folder = d.ROOT / "results" / cfg["exp"]
    plan = d.read(folder / "plan.json")
    saved = d.read("results/D4_extension_8b/summary.json")
    base = d4.load_config()
    if cfg["core"] != saved["core"] or d.digest(cfg) != plan["config_sha256"]:
        raise ValueError("panel has changed")
    pool = d4.Pool(base, names=[base["e19"]["exp"], base["e20"]["exp"]])
    pt, panel = {}, {}
    for c in plan["cells"]:
        task, length = c["task"], c["length"]
        if task in cfg["diagnostics"]:
            continue
        cell = d4.method_rows(base, pool, saved["settings"], "P-T", task, length)
        for r in c["rows"]:
            a = cell[r["id"]]
            if a["status"] != "ok" or a["git_dirty"] or not a["prompt_tokens"]:
                raise ValueError(a["id"])
            pt[r["id"]] = a
    for n in cfg["candidates"]:
        tokens = [(r["tokens"], pt[r["id"]]["prompt_tokens"]) for c in plan["cells"]
                  if c["task"] in cfg["core"] and c["kv"] == cfg["lengths"][c["length"]][0]
                  for r in c["rows"][:n]]
        panel[str(n)] = dict(pairs=len(tokens), logical_m1=sum(x for x, y in tokens),
                             logical_pt=sum(y for x, y in tokens), ratio=ratio(tokens))
    print("Planned M1 / saved P-T tokens", panel)
    if args.panel_only:
        d.atomic_write_json(folder / "panel.json", dict(plan=d.digest(plan), candidates=panel))
        return
    projection = d.read(folder / "projection.json")
    n = projection["n"]
    rows = d.journal(folder)
    if not n or projection["plan"] != d.digest(plan) or not d.coverage(plan["cells"], rows, n, cfg)["complete"]:
        raise ValueError("incomplete or changed panel")
    last = {r["id"]: r for r in rows}
    samples, curves, timing = defaultdict(list), defaultdict(list), {}
    for c in plan["cells"]:
        task, length, kv = c["task"], c["length"], c["kv"]
        family = d4.family_of(base, task)
        cell = []
        for i, item in enumerate(c["rows"][:d.target(c, n, cfg)]):
            r = last[d.row_id(c, item)]
            if r["prompt_tokens"] != item["tokens"]:
                raise ValueError(r["id"])
            cell.append(r)
            if length not in cfg["lengths"]:
                samples["external"].append((pt[item["id"]], r))
            elif kv != cfg["lengths"][length][0]:
                main_cell = next(z for z in plan["cells"] if (z["length"], z["task"], z["kv"]) ==
                                 (length, task, cfg["lengths"][length][0]))
                samples[f"lower_minus_higher {length} {task}"].append((r, last[d.row_id(main_cell, item)]))
            elif task in cfg["core"] and i < n:
                curves[family, length].append(r["score"])
                for label in ("pooled", family, length, family + " " + length):
                    samples[label].append((pt[item["id"]], r))
        timing[f"{length} {task} {kv}"] = dict(n=len(cell), accuracy=stat.mean(r["score"] for r in cell),
                                             seconds=stat.mean(map(d.seconds, cell)),
                                             prompt=stat.mean(r["prompt_tokens"] for r in cell))
    results = {k: compare(cfg, v) for k, v in samples.items()}
    h = results["pooled"]
    ecl = {}
    for family, length in curves:
        ref = saved["ecl90"][family]
        series = {**saved["family_curves"][family]["N0"],
                  **{k: stat.mean(curves[family, k]) for k in cfg["lengths"]}}
        ecl[family] = dense_ecl(series, ref, cfg['lengths'])
    d.atomic_write_json(folder / "summary.json", dict(comparisons=results, ecl=ecl, cells=timing,
                        h8=passed(cfg, h["lo"], h["right_over_left_tokens"])))


if __name__ == "__main__":
    main()
