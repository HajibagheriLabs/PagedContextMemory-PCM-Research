"""D-073. Apply revised criteria to saved summaries without changing the experiments."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def load(name):
    return json.loads((ROOT / name / "summary.json").read_text(encoding="utf-8"))


def check(condition, detail):
    if not condition:
        raise ValueError(f"Evidence differs from the D5 snapshot: {detail}")


def reach(curve):
    last = None
    for row in curve["detail"]:
        if row["accuracy"] + 1e-12 < max(curve["threshold"], curve["floor"]):
            break
        last = row["length"]
    check(last == curve["ecl"], "inconsistent ECL90")
    return last


def review():
    a8 = load("A8_local")["gate"]
    a6 = load("A6_kv")
    d4 = load("D4_extension_8b")
    d5 = load("E21_dense_8b")
    c = d5["comparisons"]["pooled"]
    a = d4["h11c"]
    check((c["n"], c["clusters"]) == (720, 640), "D5 pairs")
    check((a["n"], a["clusters"]) == (3050, 2600), "adaptive pairs")
    check(abs(c["diff"] - (467 - 409) / 720) < 1e-10, "D5 numerator")
    fix = a6["verdict"]["best_fix"]
    lengths = ["32k", "64k", "128k", "256k"]
    gaps = {k: a6["gaps"][f"{fix}|{k}"] for k in lengths}
    check(all(g["n"] == 1300 for g in gaps.values()), "KV pairs")
    h3 = all(g["diff"] >= -0.03 for g in gaps.values())
    families = d4["h7"]["families"]
    check(set(families) == {"S1", "S2", "BABILong", "CR1", "CR2"}, "family panel")
    ecl = {f: reach(d4["ecl90"][f]) for f in families}
    h7 = {}
    for target, valid in [("256k", {"256k", "512k", "1M"}), ("1M", {"1M"})]:
        hits = {f for f, length in ecl.items() if length in valid}
        weak = len(hits) >= 3 and "BABILong" in hits and bool(hits & {"CR1", "CR2"})
        strong = len(hits) == len(families)
        h7[target] = {"weak": weak, "strong": strong}
        check(all(d4["h7"][target][k] == v for k, v in h7[target].items()), target)
    h8 = c["lo"] > -0.05
    h11 = a["lo"] > -0.03
    check(d5["h8"] == (h8 and c["right_over_left_tokens"] >= 10), "original H8")
    check(a["holds"] == (h11 and a["token_ratio"] <= 0.75), "original H11c")
    check(all(x["holds"] is None for x in load("A7_codecs")["h4"]["candidates"]), "H4")
    return {
        "snapshot": "9a3d549",
        "H1": a8["h1_at_256k"],
        "H2": load("A5_pillars12")["e5"]["h2_supported"],
        "H3": a6["verdict"][fix]["h3_holds"],
        "H3-R": h3,
        "H4_accuracy": None,
        "H7": h7,
        "ECL90": ecl,
        "H8": d5["h8"],
        "H8-R": h8,
        "H11c": a["holds"],
        "H11c-R": h11,
        "G8_components_met_revised": any(h7["256k"].values()) and h8,
        "secondary": {
            "text_over_kv_prefill": a6["prefill_ratio"],
            "pcm_prompt_fraction_saved": 1 - 1 / c["right_over_left_tokens"],
            "adaptive_prompt_fraction_saved": 1 - a["token_ratio"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, allow_nan=False))
