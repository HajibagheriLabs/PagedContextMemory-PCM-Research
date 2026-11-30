"""Check the shipped model configs against the geometry the specification assumes.

For each reader in configs/assets.yaml (check_config_models): assert layers,
heads, KV heads and head dimension; recompute KV bytes per token; count
parameters (from the weight files' headers, cross-checked against a count
rebuilt from the config) and report the bf16 weight size. Exits with status 1
if an assertion fails: the memory tables of the specification would then be wrong.

Use --models to check other models (for example on the server: Qwen/Qwen3-4B).

Phase D (specification v2, prompt D0 step 8): --readers checks the readers of
configs/readers.yaml (the default when neither option is given): asserts
num_hidden_layers, num_key_value_heads and head_dim against section 4.1 in the HF config
and in the GGUF header, prints max_position_embeddings and rope_theta, computes KV bytes
per token for f16, q8_0 and q4_0 (pcm/memory.py) and compares the KV table of section 4.4.
Writes results/D0_setup/config_check.json; exits 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pcm.hub import load_assets, model_path  # noqa: E402
from pcm.memory import GIB, KIB, kv_bytes_per_token, qwen3_param_count  # noqa: E402

ASSERTED = ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim")


def safetensors_header(path: Path) -> dict:
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def stored_tensors(snapshot: Path) -> dict:
    """name -> {"shape", "dtype"} over every weight shard, from headers only."""
    tensors: dict = {}
    for shard in sorted(snapshot.glob("*.safetensors")):
        for name, meta in safetensors_header(shard).items():
            tensors[name] = {"shape": meta["shape"], "dtype": meta["dtype"]}
    return tensors


def numel(shape: list[int]) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def rope_info(config) -> dict:
    """rope_theta and scaling as the installed transformers exposes them."""
    params = getattr(config, "rope_parameters", None)
    if params:
        return {
            "api": "rope_parameters",
            "rope_theta": params.get("rope_theta"),
            "rope_type": params.get("rope_type"),
            "raw": dict(params),
        }
    return {
        "api": "rope_scaling",
        "rope_theta": getattr(config, "rope_theta", None),
        "rope_type": (getattr(config, "rope_scaling", None) or {}).get("type", "default"),
        "raw": getattr(config, "rope_scaling", None),
    }


def check_model(repo: str, expected: dict) -> dict:
    from transformers import AutoConfig

    snap = model_path(repo)
    config = AutoConfig.from_pretrained(snap)
    shipped = json.loads((snap / "config.json").read_text(encoding="utf-8"))

    failures = []
    geometry = {}
    for field in ASSERTED:
        got = getattr(config, field)
        geometry[field] = got
        if got != expected[field]:
            failures.append(f"{field}: expected {expected[field]}, got {got}")

    kv = kv_bytes_per_token(config.num_hidden_layers, config.num_key_value_heads, config.head_dim)
    if kv != expected["kv_bytes_per_token_bf16"]:
        failures.append(f"kv_bytes_per_token: expected {expected['kv_bytes_per_token_bf16']}, got {kv}")

    tensors = stored_tensors(snap)
    stored_total = sum(numel(t["shape"]) for t in tensors.values())
    tie = bool(getattr(config, "tie_word_embeddings", False))
    head_keys = [k for k in tensors if k.endswith("lm_head.weight")]
    duplicate_head = sum(numel(tensors[k]["shape"]) for k in head_keys) if tie else 0
    unique_params = stored_total - duplicate_head
    rebuilt = qwen3_param_count(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        attention_bias=bool(getattr(config, "attention_bias", False)),
        tie_word_embeddings=tie,
    )
    if rebuilt["total"] != unique_params:
        failures.append(
            f"parameter count: rebuilt from config {rebuilt['total']}, in weight files {unique_params}"
        )

    return {
        "repo": repo,
        "revision": snap.name,
        "geometry": geometry,
        "hidden_size": config.hidden_size,
        "intermediate_size": config.intermediate_size,
        "vocab_size": config.vocab_size,
        "max_position_embeddings": config.max_position_embeddings,
        "max_position_embeddings_expected": expected["max_position_embeddings"],
        "max_position_embeddings_matches": config.max_position_embeddings
        == expected["max_position_embeddings"],
        "rope": rope_info(config),
        "shipped_config_rope_keys": {k: shipped[k] for k in shipped if k.startswith("rope")},
        "shipped_transformers_version": shipped.get("transformers_version"),
        "tie_word_embeddings": tie,
        "attention_bias": bool(getattr(config, "attention_bias", False)),
        "use_sliding_window": bool(getattr(config, "use_sliding_window", False)),
        "kv_bytes_per_token_bf16": kv,
        "kv_kib_per_token_bf16": kv / KIB,
        "params": {
            "total_unique": unique_params,
            "non_embedding": rebuilt["non_embedding"],
            "embedding": rebuilt["embedding"],
            "rebuilt_from_config_total": rebuilt["total"],
            "stored_in_weight_files": stored_total,
            "lm_head_stored_separately": bool(head_keys),
            "weight_dtypes": sorted({t["dtype"] for t in tensors.values()}),
        },
        "bf16_weight_bytes": unique_params * 2,
        "bf16_weight_gib": unique_params * 2 / GIB,
        "failures": failures,
    }


# ---- Phase D readers ----
# Section 4.1 of the specification v2: layers / KV heads / head dim, native window, KV KiB per token (f16).
SECTION_4_1 = {
    "reader_8b": {"num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 128, "native": 32768, "kv_kib_f16": 144},
    "reader_1p7b_gguf": {"num_hidden_layers": 28, "num_key_value_heads": 8, "head_dim": 128, "native": 32768, "kv_kib_f16": 112},
    "reader_4b": {"num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 128, "native": 32768, "kv_kib_f16": 144},
    "reader_14b": {"num_hidden_layers": 40, "num_key_value_heads": 8, "head_dim": 128, "native": 32768, "kv_kib_f16": 160},
    "reader_4b_2507": {"num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 128, "native": 262144, "kv_kib_f16": 144},
}
# Section 4.4: KV cache in GiB at each length, as printed there (one decimal; whole GiB for the large 1M cells).
SECTION_4_4 = {
    "4B/8B": {"f16": {32768: 4.5, 131072: 18.0, 262144: 36.0, 1048576: 144},
              "q8_0": {32768: 2.4, 131072: 9.6, 262144: 19.1, 1048576: 76.5},
              "q4_0": {32768: 1.3, 131072: 5.1, 262144: 10.1, 1048576: 40.5},
              "q8_0/q4_0": {32768: 1.8, 131072: 7.3, 262144: 14.6, 1048576: 58.5}},
    "14B": {"f16": {32768: 5.0, 131072: 20.0, 262144: 40.0, 1048576: 160}},
}
GEOMETRY_KEYS = ("num_hidden_layers", "num_key_value_heads", "head_dim")


def gguf_header(path: Path) -> dict:
    """Architecture fields of a GGUF file (header only), read with the gguf-py of the pinned llama.cpp tag."""
    from pcm.readers import load_readers

    src = REPO_ROOT / load_readers()["llamacpp"]["source_dir"] / "gguf-py"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from gguf import GGUFReader

    r = GGUFReader(str(path))

    def field(name):
        f = r.fields.get(name)
        return None if f is None else f.contents()

    arch = field("general.architecture")
    out = {"architecture": arch}
    for key, name in (("block_count", "num_hidden_layers"), ("attention.head_count_kv", "num_key_value_heads"),
                      ("attention.key_length", "head_dim"), ("context_length", "context_length"),
                      ("rope.freq_base", "rope_theta"), ("attention.head_count", "num_attention_heads"),
                      ("embedding_length", "hidden_size"), ("rope.scaling.type", "rope_scaling_type")):
        out[name] = field(f"{arch}.{key}")
    out["file_type"] = field("general.file_type")
    out["n_tensors"] = len(r.tensors)
    return out


def check_reader(key: str) -> dict:
    from transformers import AutoConfig

    from pcm.memory import kv_bytes, kv_bytes_per_token_types
    from pcm.readers import reader_entry

    e = reader_entry(key)
    spec = SECTION_4_1[key]
    config = AutoConfig.from_pretrained(e["hf_dir_path"])
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    hf = {"num_hidden_layers": config.num_hidden_layers, "num_key_value_heads": config.num_key_value_heads,
          "head_dim": head_dim}
    gg = gguf_header(e["gguf_path"])
    failures = []
    for k in GEOMETRY_KEYS:
        if hf[k] != spec[k]:
            failures.append(f"HF config {k}: section 4.1 says {spec[k]}, config has {hf[k]}")
        if gg.get(k) != spec[k]:
            failures.append(f"GGUF {k}: section 4.1 says {spec[k]}, file has {gg.get(k)}")
        if e["geometry"][k] != spec[k]:
            failures.append(f"configs/readers.yaml {k}: {e['geometry'][k]} differs from section 4.1 ({spec[k]})")
    if e["native_window"] != spec["native"]:
        failures.append(f"native window: readers.yaml {e['native_window']}, section 4.1 {spec['native']}")
    L, H, D = hf["num_hidden_layers"], hf["num_key_value_heads"], hf["head_dim"]
    kv = {t: kv_bytes_per_token_types(L, H, D, t) for t in ("f16", "q8_0", "q4_0")}
    kv["q8_0/q4_0"] = kv_bytes_per_token_types(L, H, D, "q8_0", "q4_0")
    if kv["f16"] / KIB != spec["kv_kib_f16"]:
        failures.append(f"KV f16: {kv['f16'] / KIB} KiB per token, section 4.1 says {spec['kv_kib_f16']}")
    table = SECTION_4_4.get("14B") if key == "reader_14b" else (SECTION_4_4["4B/8B"] if L == 36 else None)
    compared = []
    for t, row in (table or {}).items():
        for tokens, gib in row.items():
            got = kv_bytes(tokens, kv[t]) / GIB
            ok = round(got, 1) == gib
            compared.append({"type": t, "tokens": tokens, "spec_gib": gib, "computed_gib": round(got, 3), "ok": ok})
            if not ok:
                failures.append(f"KV {t} at {tokens}: computed {got:.2f} GiB, section 4.4 says {gib}")
    rope = rope_info(config)
    plain = lambda v: v if isinstance(v, (int, float, str, type(None))) else str(v)  # noqa: E731
    return {
        "key": key, "hf_id": e["hf_id"], "hf_dir": str(e["hf_dir_path"]), "gguf": str(e["gguf_path"]), "quant": e["quant"],
        "hf_geometry": hf, "gguf_header": {k: plain(v) for k, v in gg.items()},
        "max_position_embeddings": config.max_position_embeddings, "rope_theta": rope["rope_theta"],
        "rope": {k: plain(v) if k != "raw" else v for k, v in rope.items()},
        "native_window_spec": spec["native"],
        "kv_bytes_per_token": kv, "kv_kib_per_token": {t: v / KIB for t, v in kv.items()},
        "section_4_4": compared, "failures": failures,
    }


def main_readers(keys: list[str], out: Path) -> None:
    import transformers

    from pcm.runlog import atomic_write_json

    results = [check_reader(k) for k in keys]
    report = {"transformers": transformers.__version__, "section_4_1": SECTION_4_1, "readers": results}
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, report)
    failed = False
    for r in results:
        g, kv = r["gguf_header"], r["kv_kib_per_token"]
        print(f"== {r['key']} ({r['hf_id']}, {r['quant']})")
        print(f"   HF config    {r['hf_geometry']}")
        print(f"   GGUF header  layers {g['num_hidden_layers']}, KV heads {g['num_key_value_heads']}, head dim {g['head_dim']},"
              f" context_length {g['context_length']}, rope base {g['rope_theta']}")
        print(f"   max_position_embeddings {r['max_position_embeddings']}, rope_theta {r['rope_theta']},"
              f" native window (section 4.1) {r['native_window_spec']}")
        print(f"   KV per token f16 {kv['f16']:.0f} KiB, q8_0 {kv['q8_0']:.2f} KiB, q4_0 {kv['q4_0']:.2f} KiB")
        if r["section_4_4"]:
            print(f"   section 4.4: {sum(c['ok'] for c in r['section_4_4'])} of {len(r['section_4_4'])} cells reproduced")
        for f in r["failures"]:
            print(f"   MISMATCH: {f}")
        failed = failed or bool(r["failures"])
        if not r["failures"]:
            print("   all assertions passed")
    print(f"\nwrote {out}")
    if failed:
        print("STOP: a reader contradicts section 4.1 or 4.4 of the specification.")
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*", help="Phase A mode: repo ids or keys; default from configs/assets.yaml")
    ap.add_argument("--readers", nargs="*", help="Phase D mode (default): keys of configs/readers.yaml")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.models is None:
        keys = args.readers or list(load_assets()["readers"])
        main_readers(keys, args.out or REPO_ROOT / "results" / "D0_setup" / "config_check.json")
        return
    args.out = args.out or REPO_ROOT / "reports" / "config_check.json"

    cfg = load_assets()
    expected = cfg["expected_geometry"]
    keys = args.models or cfg["check_config_models"]
    repos = [cfg["models"].get(k, k) for k in keys]

    import transformers

    results = [check_model(r, expected) for r in repos]
    report = {"transformers": transformers.__version__, "expected": expected, "models": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    failed = False
    for r in results:
        p = r["params"]
        print(f"== {r['repo']} (revision {r['revision'][:10]})")
        print(f"   geometry                  {r['geometry']}")
        print(f"   hidden_size               {r['hidden_size']}")
        print(f"   intermediate_size         {r['intermediate_size']}")
        print(f"   vocab_size                {r['vocab_size']}")
        print(f"   rope_theta                {r['rope']['rope_theta']}  (via {r['rope']['api']}, type {r['rope']['rope_type']})")
        note = "as expected" if r["max_position_embeddings_matches"] else "DIFFERS from expected, recorded"
        print(f"   max_position_embeddings   {r['max_position_embeddings']}  ({note}; original length for YaRN)")
        print(f"   KV bytes per token, bf16  {r['kv_bytes_per_token_bf16']:,.0f}  ({r['kv_kib_per_token_bf16']:.0f} KiB)")
        print(f"   parameters                {p['total_unique']:,}  (non-embedding {p['non_embedding']:,})")
        print(f"   stored in weight files    {p['stored_in_weight_files']:,}  (separate lm_head copy: {p['lm_head_stored_separately']})")
        print(f"   bf16 weight size          {r['bf16_weight_gib']:.2f} GiB")
        if r["failures"]:
            failed = True
            for f in r["failures"]:
                print(f"   ASSERTION FAILED: {f}")
        else:
            print("   all assertions passed")
    print(f"\nwrote {args.out}")
    if failed:
        print("STOP: the memory tables of the specification would be wrong for at least one model.")
        sys.exit(1)


if __name__ == "__main__":
    main()
