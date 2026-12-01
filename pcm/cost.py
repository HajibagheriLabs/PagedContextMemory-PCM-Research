"""Compute cost (specification, section 4.5), from each model's own config.json.

Forward FLOPs over T tokens = 2 P T + 2 L T^2 d_q: P parameters (every weight, embeddings and LM head included), L
layers, d_q = query heads x head dimension; the second term is causal attention (Q K^T and A V over the T(T+1)/2
visible pairs, rounded to T^2 / 2 each). T is the prompt plus the generated tokens. PCM adds the embedder's ingest,
2 P_emb N FLOPs for a document of N tokens, once per document and shared by the questions asked about it.

    cfg = model_config(path)                 # config.json of a reader, embedder or reranker
    P = parameters(cfg)                      # weights of a Qwen3-style decoder from its configuration
    forward_flops(cfg, T)
    question_cost(reader_cfg, prompt_tokens, new_tokens, doc_tokens=N, embedder_cfg=e, questions_per_doc=q)
"""
from __future__ import annotations

import json
from pathlib import Path


def model_config(path: Path | str) -> dict:
    p = Path(path)
    return json.loads((p / "config.json" if p.is_dir() else p).read_text(encoding="utf-8"))


def _dims(cfg: dict) -> dict:
    h = int(cfg["hidden_size"])
    nq = int(cfg["num_attention_heads"])
    nkv = int(cfg.get("num_key_value_heads", nq))
    hd = int(cfg.get("head_dim") or h // nq)
    return {"hidden": h, "layers": int(cfg["num_hidden_layers"]), "q_heads": nq, "kv_heads": nkv, "head_dim": hd,
            "inter": int(cfg["intermediate_size"]), "vocab": int(cfg["vocab_size"]),
            "tied": bool(cfg.get("tie_word_embeddings", False))}


def parameters(cfg: dict) -> int:
    """Weights of a Qwen3-style decoder (gated MLP, RMSNorm, q/k norms, no biases unless `attention_bias`)."""
    d = _dims(cfg)
    h, hd = d["hidden"], d["head_dim"]
    q, kv = d["q_heads"] * hd, d["kv_heads"] * hd
    attn = h * q + 2 * h * kv + q * h
    if cfg.get("attention_bias"):
        attn += q + 2 * kv + h
    qk_norm = 2 * hd if cfg.get("model_type", "qwen3").startswith("qwen3") else 0
    mlp = 3 * h * d["inter"]
    layer = attn + qk_norm + mlp + 2 * h
    embed = d["vocab"] * h
    head = 0 if d["tied"] else d["vocab"] * h
    return int(d["layers"] * layer + embed + head + h)


def attention_width(cfg: dict) -> int:
    """d_q = query heads x head dimension."""
    d = _dims(cfg)
    return d["q_heads"] * d["head_dim"]


def forward_flops(cfg: dict, tokens: int, params: int | None = None) -> float:
    """2 P T + 2 L T^2 d_q."""
    p = parameters(cfg) if params is None else int(params)
    t = float(tokens)
    return 2.0 * p * t + 2.0 * int(cfg["num_hidden_layers"]) * t * t * attention_width(cfg)


def ingest_flops(embedder_cfg: dict, doc_tokens: int) -> float:
    """2 P_emb N: the embedder's forward pass over every unit of a document of N tokens (attention inside units of
    about 128 tokens is negligible and left out, as section 4.5 does)."""
    return 2.0 * parameters(embedder_cfg) * float(doc_tokens)


def question_cost(reader_cfg: dict, prompt_tokens: int, new_tokens: int = 0, doc_tokens: int | None = None,
                  embedder_cfg: dict | None = None, questions_per_doc: int = 1) -> dict:
    """Reader FLOPs of one question, and the share of the document's ingest it carries."""
    reader = forward_flops(reader_cfg, int(prompt_tokens) + int(new_tokens))
    ingest = ingest_flops(embedder_cfg, doc_tokens) if (doc_tokens and embedder_cfg) else 0.0
    return {"reader_flops": reader, "ingest_flops_per_doc": ingest,
            "ingest_flops_per_question": ingest / max(1, int(questions_per_doc)),
            "total_flops": reader + ingest / max(1, int(questions_per_doc))}


def reader_config(key: str) -> dict:
    """config.json of a reader of configs/readers.yaml (or of an assets key such as "embedder")."""
    try:
        from pcm.readers import reader_entry

        return model_config(reader_entry(key)["hf_dir_path"])
    except KeyError:
        from pcm.hub import model_path

        return model_config(model_path(key))
