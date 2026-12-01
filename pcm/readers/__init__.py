"""Readers: one interface over the Hugging Face engine and llama.cpp (specification v2, 5.2, 5.5).

configs/readers.yaml names every reader (GGUF file and sha256, HF id and local directory of
config and tokenizer, quant, native window, YaRN recipe) and the pinned llama.cpp build.
A method configuration chooses its engine with a `backend` block:

    backend:
      type: llamacpp            # or hf (the default when the block is absent: Phase A's path)
      reader: reader_8b         # key of configs/readers.yaml
      ctx_size: 32768           # server context (prompt + answer must fit)
      cache_type_k: f16         # f16 | q8_0 | q4_0 ...; K and V must match unless the all-quants build is recorded
      cache_type_v: f16
      yarn_factor: null         # null: the model's own RoPE; a number: YaRN, original from readers.yaml
      cache_prompt: false       # prompt caching only where test T7 passed
      seed: 0

The block's resolved identity (backend_identity: llama.cpp tag and commit, GGUF sha256,
quant, every server argument, sampling) is what enters the method hash, so two runs share
answers only when everything that can change an answer is equal.
"""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
READERS_YAML = REPO_ROOT / "configs" / "readers.yaml"

BACKEND_DEFAULTS = {
    "ctx_size": 32768,
    "cache_type_k": "f16",
    "cache_type_v": "f16",
    "yarn_factor": None,
    "cache_prompt": False,
    "seed": 0,
    "flash_attn": "on",
    "batch_size": 2048,
    "ubatch_size": 512,
    "startup_timeout": 600,
    "request_timeout": 3600,
    "load_mode": None,          # None: the binary's default (memory map); "none": plain reads (-lm none), RAM-friendly
}


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_readers(path: Path = READERS_YAML) -> dict:
    return copy.deepcopy(_load(str(path)))


def resolve_path(ref: str, roots: dict) -> Path:
    """'root:relative/path' -> roots[root]/relative/path; 'hub:<repo id>' -> local HF snapshot; else a path."""
    if ref.startswith("hub:"):
        from pcm.hub import model_path

        return model_path(ref[4:])
    root, sep, rel = ref.partition(":")
    if sep and root in roots:
        return Path(roots[root]) / rel
    p = Path(ref)
    return p if p.is_absolute() else REPO_ROOT / p


VARIANT_FIELDS = ("gguf", "sha256", "bytes", "source", "quant")  # what a weight variant replaces in its base reader


def reader_entry(key: str, cfg: dict | None = None) -> dict:
    """A reader of configs/readers.yaml with its paths resolved.

    A weight variant (the `variants_8b` block, E17) is its base reader with another GGUF file: everything but
    VARIANT_FIELDS (HF id, tokenizer and config directory, native window, geometry, YaRN recipe) comes from the base.
    """
    cfg = cfg or load_readers()
    variants = cfg.get("variants_8b") or {}
    if key in variants:
        v = variants[key]
        if v.get("base") not in cfg["readers"]:
            raise KeyError(f"weight variant {key!r} names no base reader of configs/readers.yaml")
        e = dict(cfg["readers"][v["base"]])
        e.update({f: v[f] for f in VARIANT_FIELDS if f in v})
        e["role"] = f"weight variant of {v['base']}"
        e["base"] = v["base"]
    elif key in cfg["readers"]:
        e = dict(cfg["readers"][key])
    else:
        raise KeyError(f"unknown reader {key!r}; known: {sorted(cfg['readers']) + sorted(variants)}")
    roots = cfg.get("roots", {})
    e["key"] = key
    e["gguf_path"] = resolve_path(e["gguf"], roots)
    e["hf_dir_path"] = resolve_path(e["hf_dir"], roots)
    return e


def llamacpp_build(cfg: dict | None = None) -> dict:
    cfg = cfg or load_readers()
    b = dict(cfg["llamacpp"])
    b["exe"] = (REPO_ROOT / b["dir"] / "llama-server.exe") if (REPO_ROOT / b["dir"] / "llama-server.exe").exists() \
        else REPO_ROOT / b["dir"] / "llama-server"
    return b


def yarn_rope(entry: dict, factor: float | None) -> dict | None:
    """Server rope arguments for a YaRN factor (vendor recipe: original from readers.yaml)."""
    if factor is None:
        return None
    y = entry.get("yarn") or {}
    if not y.get("original"):
        raise ValueError(f'reader {entry["key"]} has no YaRN recipe')
    return {"scaling": "yarn", "scale": float(factor), "orig_ctx": int(y["original"])}


def resolve_backend(block: dict) -> dict:
    """Everything needed to start the server for a llamacpp backend block."""
    if (block or {}).get("type") != "llamacpp":
        raise ValueError("resolve_backend handles llamacpp backends only")
    cfg = load_readers()
    b = {**BACKEND_DEFAULTS, **block}
    entry = reader_entry(b["reader"], cfg)
    build = llamacpp_build(cfg)
    if b["cache_type_k"] != b["cache_type_v"] and not build.get("all_quants"):
        raise ValueError("mixed K/V cache types need the all-quants llama.cpp build, which is not recorded "
                         "(the prebuilt binaries fall back to the CPU for them)")
    server_args = {"cache_type_k": b["cache_type_k"], "cache_type_v": b["cache_type_v"], "flash_attn": b["flash_attn"],
                   "batch_size": b["batch_size"], "ubatch_size": b["ubatch_size"], "seed": b["seed"],
                   "rope": yarn_rope(entry, b["yarn_factor"]), "load_mode": b["load_mode"]}
    return {"block": b, "reader": entry["key"], "entry": entry, "build": build, "exe": build["exe"],
            "gguf": entry["gguf_path"], "hf_dir": entry["hf_dir_path"], "ctx_size": int(b["ctx_size"]),
            "cache_prompt": bool(b["cache_prompt"]), "server_args": server_args,
            "startup_timeout": float(b["startup_timeout"]), "request_timeout": float(b["request_timeout"])}


def backend_identity(block: dict | None) -> dict:
    """What enters the method hash for a backend block (without starting anything)."""
    if not block or block.get("type", "hf") == "hf":
        return {"type": "hf", **{k: v for k, v in (block or {}).items() if k != "type"}}
    from pcm.readers.llamacpp import GREEDY
    from pcm.readers.server import DEFAULT_ARGS, build_command, identity_args

    spec = resolve_backend(block)
    e, build = spec["entry"], spec["build"]
    cmd = build_command(Path("llama-server"), Path("model.gguf"), spec["ctx_size"], 0,
                        spec["server_args"], Path("server.log"))
    return {"type": "llamacpp", "reader": e["key"], "hf_id": e["hf_id"], "gguf_sha256": e["sha256"], "quant": e["quant"],
            "llamacpp_tag": build["tag"], "llamacpp_commit": build["commit"], "server_args": identity_args(cmd),
            "defaults": DEFAULT_ARGS, "cache_prompt": spec["cache_prompt"], "sampling": GREEDY}


def method_identity(method_config: dict) -> dict:
    """The method configuration as it enters the hash: the backend block replaced by its identity.

    Configurations without a backend block are returned unchanged, so Phase A's hashes stay as they were.
    """
    if "backend" not in method_config:
        return method_config
    out = dict(method_config)
    out["backend"] = backend_identity(method_config["backend"])
    return out


def make_reader(block: dict | None, **kwargs):
    """A started reader for a backend block (hf: needs `model_key` in the block or kwargs)."""
    if not block or block.get("type", "hf") == "hf":
        from pcm.readers.hf import HFReader

        b = dict(block or {})
        return HFReader(b.get("reader", kwargs.pop("model_key", "reader")), dtype=b.get("dtype", "bfloat16"),
                        yarn_factor=b.get("yarn_factor"), block=b.get("block", 2048), **kwargs)
    from pcm.readers.llamacpp import LlamaCppReader

    return LlamaCppReader(block, **kwargs)
