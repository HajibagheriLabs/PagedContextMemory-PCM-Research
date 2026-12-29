"""Statistical summary, paired cluster bootstrap, and figures for E31 (H16 Oracle & Distractor Diagnostic).

Zero GPU usage. Reads completed E31 journal (1,080/1,080 ok) and saved E30 128K
cold rows (native, pt; never rerun). Uses E30's exact paired whole-document cluster
bootstrap (10,000 draws, seed 0, shared draws for code:CR1 and code:CR2@a2).
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from d6b_summary import draws
from e31_h16_oracle_check import audit_inputs, audit_journal
from e31_h16_oracle_inputs import CFG, CONDS, E30_CACHE, E30_DIR, OUT, TASKS, read_json
from pcm.eval import metrics
from pcm.readers.readiness import check, digest, sha
from pcm.runlog import JsonlLog, atomic_write_json

ALL_CONDS = ["native", "pt", "oracle_only", "oracle_random_16k", "oracle_similar_16k"]
CONTRASTS = [
    ("oracle_similar_16k", "oracle_random_16k", "primary_diagnostic", "Delta_similar_random"),
    ("oracle_random_16k", "oracle_only", "secondary_diagnostic_confounded", "Delta_random_oracle"),
    ("oracle_similar_16k", "pt", "descriptive_vs_e30", "C5_minus_PT"),
    ("oracle_random_16k", "pt", "descriptive_vs_e30", "C4_minus_PT"),
    ("oracle_only", "pt", "descriptive_vs_e30", "C3_minus_PT"),
    ("oracle_similar_16k", "native", "descriptive_vs_e30", "C5_minus_N0G"),
    ("oracle_random_16k", "native", "descriptive_vs_e30", "C4_minus_N0G"),
    ("oracle_only", "native", "descriptive_vs_e30", "C3_minus_N0G"),
    ("pt", "native", "e30_parity_check", "PT_minus_N0G"),
]


def load_e30_128k_scores(rows_by_id: dict[str, dict]) -> tuple[dict[str, dict], dict[str, dict]]:
    native: dict[str, dict] = {}
    pt: dict[str, dict] = {}
    for r in JsonlLog(E30_DIR / "runs.jsonl").rows():
        if r.get("k") != 128 or r.get("status") != "ok":
            continue
        rid = r["example"]
        check(rid in rows_by_id, f"unexpected E30 128K id: {rid}")
        if r["arm"] == "native":
            check(rid not in native, f"dup native {rid}")
            native[rid] = r
        elif r["arm"] == "pt":
            check(rid not in pt, f"dup pt {rid}")
            pt[rid] = r
    check(len(native) == 360 and len(pt) == 360, f"expected 360 native & pt, got {len(native)}/{len(pt)}")
    return native, pt


def interval(samples: np.ndarray) -> tuple[float, float, float, float]:
    q = np.quantile(samples, [0.025, 0.975, 0.0125, 0.9875])
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    manifest, sig = audit_inputs()
    audit_journal(manifest, sig, "full", write_audit=True)

    rows = sorted(manifest["rows"], key=lambda x: (x["ordinal"], TASKS.index(x["task"])))
    rows_by_id = {r["id"]: r for r in rows}

    # Load last ok E31 row per uid
    e31: dict[str, dict[str, dict]] = {c: {} for c in CONDS}
    for r in JsonlLog(OUT / "runs.jsonl").rows():
        if r.get("status") == "ok" and r.get("signature") == sig:
            e31[r["condition"]][r["example"]] = r
    for c in CONDS:
        check(len(e31[c]) == 360, f"expected 360 ok rows for {c}, got {len(e31[c])}")

    e30_native, e30_pt = load_e30_128k_scores(rows_by_id)
    # Re-verify E30 native/pt scores against source files
    for rid, row in rows_by_id.items():
        ex = read_json(E30_CACHE / (digest(rid) + ".json"))
        for arm_name, d in (("native", e30_native), ("pt", e30_pt)):
            check(float(metrics.score(d[rid]["prediction"], ex)) == float(d[rid]["score"]), f"E30 {arm_name} score drift {rid}")

    data_by_cond: dict[str, dict[str, dict]] = {
        "native": e30_native,
        "pt": e30_pt,
        **e31,
    }

    # Per-condition accuracy & token/cost table
    cond_rows: list[dict] = []
    by_task = {t: [r for r in rows if r["task"] == t] for t in TASKS}
    groups_def = [(t, by_task[t]) for t in TASKS] + [
        ("panel", rows),
        ("G6", [r for r in rows if r["task"] != "code:CR2@a2"]),
    ]

    for gname, g in groups_def:
        for c in ALL_CONDS:
            recs = [data_by_cond[c][r["id"]] for r in g]
            scores = [float(x["score"]) for x in recs]
            correct = int(round(sum(scores)))
            n = len(recs)
            acc = correct / n
            if c in CONDS:
                mean_sel = float(statistics.mean(x["selected_content_tokens"] for x in recs))
                mean_fmt = float(statistics.mean(x["formatted_prompt_tokens"] for x in recs))
                mean_gold = float(statistics.mean(x["gold_span_tokens"] for x in recs))
                mean_dist = float(statistics.mean(x["distractor_page_tokens"] for x in recs))
                mean_gap = float(statistics.mean(x["gap_header_tokens"] for x in recs))
                mean_pref = float(statistics.mean(x["prefill_s"] for x in recs))
                mean_dec = float(statistics.mean(x["decode_s"] for x in recs))
                mean_wall = float(statistics.mean(x["wall"] for x in recs))
                peak_vram = float(max(x["peak"] for x in recs))
                mean_recall = 1.0
            else:
                mean_sel = float(statistics.mean(x.get("selected", x["prompt"]) for x in recs))
                mean_fmt = float(statistics.mean(x["prompt"] for x in recs))
                mean_gold = None
                mean_dist = None
                mean_gap = None
                mean_pref = float(statistics.mean(x["prefill_s"] for x in recs))
                mean_dec = float(statistics.mean(x["decode_s"] for x in recs))
                mean_wall = float(statistics.mean(x["cold_s"] for x in recs))
                peak_vram = float(max(x["peak"] for x in recs))
                mean_recall = float(statistics.mean(float(x["recall"]) for x in recs)) if c == "pt" else 1.0
            cond_rows.append(
                {
                    "group": gname,
                    "condition": c,
                    "n": n,
                    "correct": correct,
                    "accuracy": acc,
                    "mean_recall": mean_recall,
                    "mean_selected_tokens": mean_sel,
                    "mean_formatted_tokens": mean_fmt,
                    "mean_gold_span_tokens": mean_gold,
                    "mean_distractor_tokens": mean_dist,
                    "mean_gap_header_tokens": mean_gap,
                    "mean_prefill_s": mean_pref,
                    "mean_decode_s": mean_dec,
                    "mean_wall_s": mean_wall,
                    "peak_vram_gib": peak_vram,
                }
            )

    # Exact E30 paired whole-document cluster bootstrap (10,000 draws, seed 0).
    # Advance rng through E30's k=64 strata first so k=128 draws match D6c draw-for-draw.
    rng = np.random.default_rng(int(CFG["bootstrap"]["seed"]))
    n_draws = int(CFG["bootstrap"]["draws"])
    e30_manifest_rows = read_json(E30_DIR / "manifest.json")["rows"]
    e30_k64 = sorted([r for r in e30_manifest_rows if r["k"] == 64], key=lambda x: (x["ordinal"], TASKS.index(x["task"])))
    cache64: dict[tuple[str, ...], np.ndarray] = {}
    for t in TASKS:
        g64 = [r for r in e30_k64 if r["task"] == t]
        docs64 = tuple(r["source"] for r in g64)
        if docs64 not in cache64:
            cache64[docs64] = draws(docs64, [r.get("repo") or t for r in g64], rng, n_draws)

    draw_cache: dict[tuple[str, ...], np.ndarray] = {}
    task_idx_draws: dict[str, np.ndarray] = {}
    for t in TASKS:
        g = by_task[t]
        docs = tuple(r["source"] for r in g)
        if docs not in draw_cache:
            draw_cache[docs] = draws(docs, [r.get("repo") or t for r in g], rng, n_draws)
        task_idx_draws[t] = draw_cache[docs]

    contrast_rows: list[dict] = []
    for cond_a, cond_b, role, label in CONTRASTS:
        agg_point = []
        agg_sampled = []
        agg_wl = []
        for t in TASKS:
            g = by_task[t]
            idx = task_idx_draws[t]
            a = np.array([float(data_by_cond[cond_a][r["id"]]["score"]) for r in g], dtype=float)
            b = np.array([float(data_by_cond[cond_b][r["id"]]["score"]) for r in g], dtype=float)
            wins = int(np.sum((a == 1.0) & (b == 0.0)))
            losses = int(np.sum((a == 0.0) & (b == 1.0)))
            ties = len(g) - wins - losses
            pt_ab = np.array([a.mean(), b.mean()])
            samp_ab = np.stack([a[idx].mean(1), b[idx].mean(1)], axis=1)
            lo95, hi95, lo975, hi975 = interval(samp_ab[:, 0] - samp_ab[:, 1])
            contrast_rows.append(
                {
                    "contrast": label,
                    "role": role,
                    "cond_a": cond_a,
                    "cond_b": cond_b,
                    "group": t,
                    "n": len(g),
                    "acc_a": float(pt_ab[0]),
                    "acc_b": float(pt_ab[1]),
                    "delta": float(pt_ab[0] - pt_ab[1]),
                    "lo95": lo95,
                    "hi95": hi95,
                    "lo975": lo975,
                    "hi975": hi975,
                    "wins_a": wins,
                    "losses_a": losses,
                    "ties": ties,
                }
            )
            agg_point.append((t, pt_ab, len(g)))
            agg_sampled.append((t, samp_ab))
            agg_wl.append((t, wins, losses, ties))

        for gname, gtasks in [("panel", TASKS), ("G6", TASKS[:-1])]:
            pts = np.mean([p for t, p, _ in agg_point if t in gtasks], axis=0)
            samps = np.mean([s for t, s in agg_sampled if t in gtasks], axis=0)
            lo95, hi95, lo975, hi975 = interval(samps[:, 0] - samps[:, 1])
            wins = sum(w for t, w, _, _ in agg_wl if t in gtasks)
            losses = sum(l for t, _, l, _ in agg_wl if t in gtasks)
            ties = sum(ti for t, _, _, ti in agg_wl if t in gtasks)
            contrast_rows.append(
                {
                    "contrast": label,
                    "role": role,
                    "cond_a": cond_a,
                    "cond_b": cond_b,
                    "group": gname,
                    "n": sum(n for t, _, n in agg_point if t in gtasks),
                    "acc_a": float(pts[0]),
                    "acc_b": float(pts[1]),
                    "delta": float(pts[0] - pts[1]),
                    "lo95": lo95,
                    "hi95": hi95,
                    "lo975": lo975,
                    "hi975": hi975,
                    "wins_a": wins,
                    "losses_a": losses,
                    "ties": ties,
                }
            )

    # Cross-check E30 P-T minus N0-G parity against saved results/E30_native/contrasts.csv
    e30_c_path = E30_DIR / "contrasts.csv"
    with e30_c_path.open("r", encoding="utf8") as f:
        e30_panel = next(
            r for r in csv.DictReader(f) if r["k"] == "128" and r["task"] == "panel" and r["metric"] == "score"
        )
    our_panel = next(r for r in contrast_rows if r["contrast"] == "PT_minus_N0G" and r["group"] == "panel")
    check(abs(our_panel["delta"] - float(e30_panel["delta"])) < 1e-12, "PT-N0G delta mismatch vs E30")
    check(abs(our_panel["lo95"] - float(e30_panel["lo"])) < 1e-12 and abs(our_panel["hi95"] - float(e30_panel["hi"])) < 1e-12, "PT-N0G 95% CI mismatch vs E30")
    check(abs(our_panel["lo975"] - float(e30_panel["lo975"])) < 1e-12 and abs(our_panel["hi975"] - float(e30_panel["hi975"])) < 1e-12, "PT-N0G 97.5% CI mismatch vs E30")
    print("E30 bootstrap parity PASSED (exact draw-for-draw match to E30_native/contrasts.csv!)", flush=True)

    # Observational breakdown of E30 P-T all_hit vs miss strata across all 5 conditions
    strata_rows: list[dict] = []
    for t in TASKS + ["panel"]:
        g = rows if t == "panel" else by_task[t]
        for stratum in ("all_hit", "miss"):
            sub = [r for r in g if bool(e30_pt[r["id"]]["all_hit"]) == (stratum == "all_hit")]
            if not sub:
                continue
            row_s = {"group": t, "pt_stratum": stratum, "n": len(sub)}
            for c in ALL_CONDS:
                corr = sum(int(round(float(data_by_cond[c][r["id"]]["score"]))) for r in sub)
                row_s[f"{c}_correct"] = corr
                row_s[f"{c}_acc"] = corr / len(sub)
            strata_rows.append(row_s)

    # Token-length match check on actual executed prompts (C5 vs C4)
    diffs = [
        int(e31["oracle_similar_16k"][r["id"]]["selected_content_tokens"])
        - int(e31["oracle_random_16k"][r["id"]]["selected_content_tokens"])
        for r in rows
    ]
    abs_d = [abs(v) for v in diffs]
    match_actual = {
        "mean": float(statistics.mean(diffs)),
        "median": float(statistics.median(diffs)),
        "min": int(min(diffs)),
        "max": int(max(diffs)),
        "mean_abs": float(statistics.mean(abs_d)),
        "p95_abs": float(np.percentile(abs_d, 95)),
        "max_abs": int(max(abs_d)),
    }

    # Audit & clock summary
    with (OUT / "audit.csv").open("r", encoding="utf8") as f:
        att_rows = list(csv.DictReader(f))
    att_counts = dict(Counter(x["status"] for x in att_rows))
    loads = list(JsonlLog(OUT / "loads.jsonl").rows())
    clk = read_json(OUT / "clock.json")

    write_csv(OUT / "contrasts.csv", contrast_rows)
    write_csv(OUT / "conditions.csv", cond_rows)
    write_csv(OUT / "strata_by_pt_recall.csv", strata_rows)
    write_csv(ROOT / "paper/tables/e31_h16_oracle_summary.csv", cond_rows)
    write_csv(ROOT / "paper/tables/e31_h16_oracle_contrasts.csv", contrast_rows)

    summary = {
        "experiment": CFG["experiment"],
        "epistemic_status": "post-hoc mechanistic diagnostic",
        "deviation": CFG["deviation"],
        "protocol": CFG["protocol"],
        "signature": sig,
        "journal_sha256": sha(OUT / "runs.jsonl"),
        "manifest_sha256": sha(OUT / "manifest.json"),
        "attempts_by_status": att_counts,
        "n_loads": len(loads),
        "clock_charged_s": float(clk["charged_s"]),
        "clock_charged_hours": float(clk["charged_s"]) / 3600.0,
        "e30_bootstrap_parity_exact": True,
        "c5_minus_c4_executed_tokens": match_actual,
        "conditions": cond_rows,
        "contrasts": contrast_rows,
        "strata_by_pt_recall": strata_rows,
    }
    atomic_write_json(OUT / "summary.json", summary)

    # Generate concise matplotlib figures
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: Accuracy across all 5 conditions per task + panel
    labels = [t.split(":")[-1] for t in TASKS] + ["panel (9)"]
    groups_plot = TASKS + ["panel"]
    x = np.arange(len(groups_plot))
    width = 0.16
    palette = {
        "native": "#7f8c8d",
        "pt": "#2b6cb0",
        "oracle_only": "#1e6f5c",
        "oracle_random_16k": "#b7791f",
        "oracle_similar_16k": "#b83280",
    }
    display = {
        "native": "N0-G (128K full, E30)",
        "pt": "P-T (16K, E30)",
        "oracle_only": "C3 oracle_only",
        "oracle_random_16k": "C4 oracle_random_16k",
        "oracle_similar_16k": "C5 oracle_similar_16k",
    }
    fig, ax = plt.subplots(figsize=(13, 5.2), layout="constrained")
    lookup = {(r["group"], r["condition"]): r["accuracy"] for r in cond_rows}
    for j, c in enumerate(ALL_CONDS):
        vals = [100.0 * lookup[(g, c)] for g in groups_plot]
        ax.bar(x + (j - 2) * width, vals, width, label=display[c], color=palette[c])
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.axvline(len(TASKS) - 0.5, color="#444", ls="--", lw=1)
    ax.set_title("E31 (Post-Hoc Diagnostic): Gemma 3 12B IT 128K Accuracy Across 5 Conditions")
    ax.legend(ncol=5, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(OUT / "accuracy_by_task.png", dpi=160)
    plt.close(fig)

    # Figure 2: Forest plots for primary and secondary diagnostic contrasts
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), layout="constrained")
    for ax, (cname, title) in zip(
        axes,
        [
            ("Delta_similar_random", "Primary diagnostic: C5 (similar) - C4 (random)"),
            ("Delta_random_oracle", "Secondary (confounded): C4 (random) - C3 (oracle_only)"),
        ],
    ):
        sub = [r for r in contrast_rows if r["contrast"] == cname]
        sub_order = TASKS + ["G6", "panel"]
        sub_map = {r["group"]: r for r in sub}
        for i, gname in enumerate(sub_order):
            r = sub_map[gname]
            color = "#006e69" if gname in ("panel", "G6") else "#375995"
            ax.plot([100 * r["lo95"], 100 * r["hi95"]], [i, i], color=color, lw=2.2)
            ax.plot([100 * r["lo975"], 100 * r["hi975"]], [i, i], color=color, lw=1.0, alpha=0.6)
            ax.scatter(100 * r["delta"], i, color=color, s=34, zorder=3)
        ax.set_yticks(range(len(sub_order)), [g.split(":")[-1] for g in sub_order])
        ax.invert_yaxis()
        ax.axvline(0, color=".45", ls="--", lw=1)
        ax.axhline(len(TASKS) - 0.5, color=".8", ls=":", lw=1)
        ax.set_xlabel("Accuracy difference (pp), 95% (thick) & 97.5% (thin) paired CI")
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="x", alpha=0.25)
    fig.savefig(OUT / "contrasts.png", dpi=160)
    plt.close(fig)

    # Print key results cleanly to stdout
    print("\n=== PANEL (N=360, equal-task 9 tasks) ===", flush=True)
    for r in cond_rows:
        if r["group"] == "panel":
            print(
                f"  {r['condition']:20s} {r['correct']:3d}/360 = {100*r['accuracy']:6.2f}%  "
                f"sel={r['mean_selected_tokens']:9.1f}  fmt={r['mean_formatted_tokens']:9.1f}  "
                f"wall={r['mean_wall_s']:6.2f}s  peak={r['peak_vram_gib']:.2f}GiB",
                flush=True,
            )
    print("\n=== KEY CONTRASTS (panel N=360 & G6 N=320) ===", flush=True)
    for r in contrast_rows:
        if r["group"] in ("panel", "G6"):
            print(
                f"  {r['contrast']:22s} [{r['group']:5s}] {100*r['delta']:+6.2f} pp  "
                f"95% [{100*r['lo95']:+6.2f}, {100*r['hi95']:+6.2f}]  "
                f"97.5% [{100*r['lo975']:+6.2f}, {100*r['hi975']:+6.2f}]  "
                f"W/L/T={r['wins_a']}/{r['losses_a']}/{r['ties']}",
                flush=True,
            )
    print("\n=== PER-TASK ACCURACY (%) ===", flush=True)
    for t in TASKS:
        vals = "  ".join(f"{c[:6]}={100*lookup[(t, c)]:5.1f}" for c in ALL_CONDS)
        print(f"  {t:20s} {vals}", flush=True)
    print("\n=== ATTEMPTS & CLOCK ===", flush=True)
    print(f"  attempts={att_counts} loads={len(loads)} clock={clk['charged_s']:.1f}s ({clk['charged_s']/3600:.2f}h)", flush=True)
    print("\n=== OBSERVATIONAL STRATA BY E30 P-T RECALL (panel) ===", flush=True)
    for r in strata_rows:
        if r["group"] == "panel":
            print(" ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
