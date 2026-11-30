"""Phase D reader tests T6-T10 (specification v2, prompt D0 step 10) and CPU checks of pcm/readers.

GPU tests start llama-server through pcm/readers (configs/readers.yaml) and write their
measurements to results/D0_setup/tests_readers.json, each stamped with the code commit;
T10 also writes results/D0_setup/throughput.json, the reference every Phase D pilot
compares its speed with (rule 5.5.4). --resume skips tests already recorded on the current
clean commit; a lost GPU stops the session with exit code 75 (conftest).

    T6  tokenization: HF tokenizer + chat template against llama-server /tokenize, 200 test prompts
    T7  determinism: the same prompt twice gives identical tokens, prompt caching off and on
    T8  a 32K prompt on Qwen3-8B Q8_0 with an f16 KV cache
    T9  YaRN arguments accepted; a 100K prompt runs with a q8_0 KV cache
    T10 throughput per reader: prompts of 512, 8K and 32K tokens; 128 generated tokens

Run: python -m pytest tests/test_readers.py [--resume]
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_EXP = "D0_setup"
RESULTS_NAME = "readers"
OUT = REPO_ROOT / "results" / RESULTS_EXP
TESTS_FILE = OUT / "tests_readers.json"
THROUGHPUT_FILE = OUT / "throughput.json"
THROUGHPUT_READERS = ("reader_1p7b_gguf", "reader_1p7b_q8", "reader_4b", "reader_8b", "reader_14b", "reader_4b_2507")
THROUGHPUT_PROMPTS = (512, 8192, 32640)  # 32K: 32,768 minus the 128 generated tokens, so the run fits the native window
THROUGHPUT_GEN = 128


# ---------------------------------------------------------------- CPU checks
def test_cut_at_stop():
    from pcm.readers.base import cut_at_stop

    assert cut_at_stop([5, 6, 7, 8], [7]) == ([5, 6], True)
    assert cut_at_stop([5, 6], [7]) == ([5, 6], False)
    assert cut_at_stop([], [7]) == ([], False)


def test_backend_identity_enters_hash():
    from pcm.eval.runner import method_hash
    from pcm.readers import backend_identity
    from pcm.tasks.common import config_hash

    base = {"method": "native", "name": "n", "reader": "reader", "window": 32768}
    assert method_hash(base) == config_hash(base)  # no backend block: Phase A hash unchanged
    a = {**base, "backend": {"type": "llamacpp", "reader": "reader_8b"}}
    b = {**base, "backend": {"type": "llamacpp", "reader": "reader_8b", "cache_type_k": "q8_0", "cache_type_v": "q8_0"}}
    c = {**base, "backend": {"type": "llamacpp", "reader": "reader_8b", "yarn_factor": 4.0, "ctx_size": 131072}}
    d = {**base, "backend": {"type": "llamacpp", "reader": "reader_4b"}}
    e = {**base, "backend": {"type": "llamacpp", "reader": "reader_8b", "cache_prompt": True}}
    assert len({method_hash(x) for x in (a, b, c, d, e)}) == 5
    ident = backend_identity(c["backend"])
    assert re.fullmatch(r"[0-9a-f]{64}", ident["gguf_sha256"]) and ident["llamacpp_tag"]
    args = ident["server_args"]
    assert args[args.index("--rope-scaling") + 1] == "yarn" and args[args.index("--yarn-orig-ctx") + 1] == "32768"
    assert args[args.index("--rope-scale") + 1] == "4"
    assert args[args.index("--fit") + 1] == "off" and args[args.index("-np") + 1] == "1"
    assert args[args.index("-ngl") + 1] == "all" and args[args.index("-cram") + 1] == "0"


def test_mixed_kv_types_refused_without_all_quants_build():
    from pcm.readers import load_readers, resolve_backend

    if load_readers()["llamacpp"].get("all_quants"):
        pytest.skip("all-quants build recorded")
    with pytest.raises(ValueError, match="all-quants"):
        resolve_backend({"type": "llamacpp", "reader": "reader_8b", "cache_type_k": "q8_0", "cache_type_v": "q4_0"})


def test_readers_yaml_matches_files():
    """Every reader's GGUF exists with the recorded size; its HF directory holds config and tokenizer."""
    from pcm.readers import load_readers, reader_entry

    cfg = load_readers()
    for key in cfg["readers"]:
        e = reader_entry(key, cfg)
        assert e["gguf_path"].is_file(), e["gguf_path"]
        assert e["gguf_path"].stat().st_size == e["bytes"], key
        assert (e["hf_dir_path"] / "config.json").is_file() and (e["hf_dir_path"] / "tokenizer.json").is_file()
        assert re.fullmatch(r"[0-9a-f]{64}", e["sha256"])


def test_server_failure_kinds_are_kept():
    from pcm.health import classify_failure
    from pcm.readers.server import ServerError

    assert classify_failure(ServerError("x\nCUDA error: out of memory", "oom")) == "oom"
    assert classify_failure(ServerError("HTTP 500 ... cuda error in log", "error")) == "error"


# ---------------------------------------------------------------- GPU helpers
def _stamp() -> dict:
    from conftest import code_stamp

    return code_stamp()


def _load_state() -> dict:
    return json.loads(TESTS_FILE.read_text(encoding="utf-8")) if TESTS_FILE.is_file() else {}


def record(test_id: str, values: dict) -> None:
    from pcm.readers import load_readers
    from pcm.runlog import atomic_write_json

    state = _load_state()
    run = {**_stamp(), "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    state.setdefault("tests", {})[test_id] = {**values, "run": run}
    state["llamacpp"] = load_readers()["llamacpp"]
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(TESTS_FILE, state)


def skip_if_recorded(request, test_id: str) -> None:
    if not request.config.getoption("--resume"):
        return
    st = _stamp()
    run = _load_state().get("tests", {}).get(test_id, {}).get("run", {})
    if st["git_commit"] and not st["git_dirty"] and run.get("git_commit") == st["git_commit"] and run.get("git_dirty") is False:
        pytest.skip(f"{test_id} already recorded on {st['git_commit'][:10]} (--resume)")


@pytest.fixture(scope="module")
def gpu(request):
    from pcm.health import EXIT_GPU_LOST, GpuTelemetry, gpu_status

    if request.config.getoption("--no-gpu"):
        pytest.skip("GPU tests skipped on request (--no-gpu)")
    _stamp()  # the code under test is the tree as it is when the GPU tests start, not when the first record is written
    status = gpu_status()
    if not status["ok"]:
        pytest.exit(f"no usable GPU: {status['reason']}", returncode=EXIT_GPU_LOST)
    with GpuTelemetry(REPO_ROOT / "logs" / RESULTS_EXP / "gpu_telemetry.csv"):
        yield status


def hf_tokenizer(key: str):
    from transformers import AutoTokenizer

    from pcm.readers import reader_entry

    tok = AutoTokenizer.from_pretrained(reader_entry(key)["hf_dir_path"])
    tok.model_max_length = 10**12
    return tok


def make_reader(key: str, tokenizer, **block):
    from pcm.readers.llamacpp import LlamaCppReader

    return LlamaCppReader({"type": "llamacpp", "reader": key, **block}, log_dir=REPO_ROOT / "logs" / RESULTS_EXP,
                          tokenizer=tokenizer)


T6_PLAN = {("synth:S1", "8k"): 40, ("synth:S2_multikey", "8k"): 40, ("synth:S2_multivalue", "8k"): 40,
           **{(f"babilong:qa{i}", "8k"): 8 for i in range(1, 6)},
           **{(f"infbench:{t}", "full"): 10 for t in ("passkey", "number_string", "kv_retrieval", "longbook_choice_eng")}}
T6_PLAN_SMALL = {("synth:S1", "8k"): 4, ("synth:S2_multikey", "8k"): 4, ("synth:S2_multivalue", "8k"): 4,
                 **{(f"babilong:qa{i}", "8k"): 1 for i in range(1, 6)},
                 **{(f"infbench:{t}", "full"): 1 for t in ("passkey", "kv_retrieval", "longbook_choice_eng")}}


def build_prompts(tokenizer, plan: dict) -> list[dict]:
    """Prompts of the Phase A test sets, built in token space as the harness builds them
    (prefix ids + context ids + suffix ids, chat template with thinking off)."""
    from pcm.eval.runner import load_examples, prompt_for
    from pcm.models import chat_segments, encode_text

    out = []
    for (task, length), n in plan.items():
        for ex in load_examples(task, length, n, 0):
            system, before, after = prompt_for(ex)
            chat = chat_segments(tokenizer, system, before, after, ex["context"])
            segs = [chat.prefix, chat.context, chat.suffix]
            out.append({"task": task, "length": length, "id": ex["id"], "max_new": int(ex["max_new_tokens"]),
                        "answers": ex["answers"], "segments": segs,
                        "ids": [encode_text(tokenizer, s).tolist() for s in segs]})
    return out


def compare_tokenization(engine, tokenizer, prompts: list[dict]) -> dict:
    """Server /tokenize against the HF tokenizer, per segment (what the harness sends) and on the joined text."""
    from pcm.models import encode_text

    seg_same = whole_same = 0
    mismatches = []
    tokens = 0
    for p in prompts:
        seg_ok = True
        for name, text, hf_ids in zip(("prefix", "context", "suffix"), p["segments"], p["ids"]):
            srv = engine.tokenize(text)
            tokens += len(hf_ids)
            if srv != hf_ids:
                seg_ok = False
                i = next((k for k, (a, b) in enumerate(zip(srv, hf_ids)) if a != b), min(len(srv), len(hf_ids)))
                mismatches.append({"id": p["id"], "segment": name, "first_diff": i, "hf_len": len(hf_ids),
                                   "server_len": len(srv), "hf": hf_ids[max(0, i - 3):i + 3], "server": srv[max(0, i - 3):i + 3]})
        seg_same += seg_ok
        joined = "".join(p["segments"])
        whole_same += engine.tokenize(joined) == encode_text(tokenizer, joined).tolist()
    return {"prompts": len(prompts), "segment_identical": seg_same, "joined_identical": whole_same,
            "tokens_compared": tokens, "mismatches": mismatches[:20],
            "tasks": sorted({f'{p["task"]}@{p["length"]}' for p in prompts})}


# ---------------------------------------------------------------- T6
@pytest.mark.gpu
def test_t6_tokenization(gpu, request):
    skip_if_recorded(request, "T6")
    per_reader = {}
    for key in ("reader_8b", "reader_1p7b_gguf", "reader_4b", "reader_14b", "reader_4b_2507"):
        tok = hf_tokenizer(key)
        prompts = build_prompts(tok, T6_PLAN if key == "reader_8b" else T6_PLAN_SMALL)
        with make_reader(key, tok, ctx_size=4096) as engine:
            per_reader[key] = compare_tokenization(engine, tok, prompts)
    record("T6", {"per_reader": per_reader,
                  "rule": "ids of each segment (prefix, context, suffix) from the HF tokenizer equal llama-server "
                          "/tokenize of the same text (parse_special on, no BOS); the joined prompt is compared too"})
    for key, r in per_reader.items():
        assert r["segment_identical"] == r["prompts"], (key, r["mismatches"][:3])
        assert r["joined_identical"] == r["prompts"], key


# ---------------------------------------------------------------- T7
@pytest.mark.gpu
def test_t7_determinism(gpu, request):
    from pcm.models import stop_ids

    skip_if_recorded(request, "T7")
    key = "reader_8b"
    tok = hf_tokenizer(key)
    stops = stop_ids(tok)
    plan = {("synth:S2_multivalue", "8k"): 2, ("synth:S2_multikey", "8k"): 2, ("babilong:qa2", "8k"): 2}
    prompts = build_prompts(tok, plan)
    flat = lambda p: [t for seg in p["ids"] for t in seg]  # noqa: E731
    n_new = 128
    runs = {}
    with make_reader(key, tok, ctx_size=16384, cache_prompt=False) as off:
        for p in prompts:
            a = off.generate(flat(p), n_new, stops)
            b = off.generate(flat(p), n_new, stops)
            runs[p["id"]] = {"off_1": a.ids, "off_2": b.ids}
        # two questions on one document: the shared-prefix case prompt caching is meant for (D5)
        shared = [p for p in prompts if p["task"] == "synth:S2_multikey"]
        q_swap = shared[0]["ids"][0] + shared[0]["ids"][1] + shared[1]["ids"][2]
        runs["shared_prefix"] = {"off_1": off.generate(q_swap, n_new, stops).ids}
    with make_reader(key, tok, ctx_size=16384, cache_prompt=True) as on:
        cached = {}
        for p in prompts:
            a = on.generate(flat(p), n_new, stops)
            b = on.generate(flat(p), n_new, stops)
            runs[p["id"]].update({"on_1": a.ids, "on_2": b.ids})
            cached[p["id"]] = b.timings.get("cached_tokens")
        on.generate(flat(shared[0]), n_new, stops)  # document and first question in the cache
        g = on.generate(q_swap, n_new, stops)       # second question reuses the document's prefix
        runs["shared_prefix"]["on_after_doc"] = g.ids
        cached["shared_prefix"] = g.timings.get("cached_tokens")
    verdict = {k: len({tuple(v) for v in r.values()}) == 1 for k, r in runs.items()}
    record("T7", {"reader": key, "max_new_tokens": n_new, "prompts": [p["id"] for p in prompts],
                  "identical": verdict, "all_identical": all(verdict.values()), "cached_tokens_second_call": cached,
                  "new_tokens": {k: {m: len(v) for m, v in r.items()} for k, r in runs.items()}})
    assert all(verdict.values()), verdict


# ---------------------------------------------------------------- T8
@pytest.mark.gpu
def test_t8_32k_prompt_f16(gpu, request):
    from pcm.models import stop_ids

    skip_if_recorded(request, "T8")
    key = "reader_8b"
    tok = hf_tokenizer(key)
    prompts = build_prompts(tok, {("babilong:qa1", "32k"): 12})
    p = next(p for p in prompts if sum(map(len, p["ids"])) + p["max_new"] <= 32768)
    ids = [t for seg in p["ids"] for t in seg]
    with make_reader(key, tok, ctx_size=32768, cache_type_k="f16", cache_type_v="f16") as engine:
        g = engine.generate(ids, p["max_new"], stop_ids(tok))
        vram = engine.vram()
        ready = engine.server.ready_s
    record("T8", {"reader": key, "kv": "f16", "example": p["id"], "prompt_tokens": len(ids), "prediction": g.text,
                  "answers": p["answers"], "stop": g.stop, "timings": g.timings, "vram": vram, "server_ready_s": ready})
    assert g.timings["prompt_n"] == len(ids)  # caching off: every prompt token was processed
    assert g.stop == "stop_id" and g.text


# ---------------------------------------------------------------- T9
@pytest.mark.gpu
def test_t9_yarn_100k_q8(gpu, request):
    from pcm.models import stop_ids

    skip_if_recorded(request, "T9")
    key = "reader_8b"
    tok = hf_tokenizer(key)
    p = build_prompts(tok, {("synth:S1", "128k"): 1})[0]  # example 0: needle in the first decile
    target = 100_000
    prefix, ctx, suffix = p["ids"]
    ids = prefix + ctx[: target - len(prefix) - len(suffix)] + suffix
    max_new = p["max_new"]
    factor = math.ceil(10 * (len(ids) + max_new) / 32768) / 10  # section 6.4: rounded up to one decimal
    ctx_size = int(factor * 32768)
    with make_reader(key, tok, ctx_size=ctx_size, cache_type_k="q8_0", cache_type_v="q8_0", yarn_factor=factor) as engine:
        g = engine.generate(ids, max_new, stop_ids(tok))
        vram = engine.vram()
        log = engine.server.log_tail(400000)
        cmd = engine.server.cmd
    lines = [ln.strip() for ln in log.splitlines() if re.search(r"yarn|freq_scale|rope|n_ctx", ln, re.I)][:40]
    fs = [float(m.group(1)) for ln in lines for m in [re.search(r"freq_scale\s*=\s*([0-9.]+)", ln)] if m]
    needle_kept = any(str(a) in tok.decode(ctx[: target - len(prefix) - len(suffix)]) for a in p["answers"])
    record("T9", {"reader": key, "kv": "q8_0", "example": p["id"], "prompt_tokens": len(ids), "yarn_factor": factor,
                  "ctx_size": ctx_size, "command_args": cmd[1:], "log_lines": lines, "freq_scale": fs,
                  "prediction": g.text, "answers": p["answers"], "needle_in_prompt": needle_kept, "stop": g.stop,
                  "timings": g.timings, "vram": vram})
    assert fs and abs(fs[0] - 1 / factor) < 1e-3, lines
    assert any("yarn" in ln.lower() for ln in lines), lines
    assert g.text


# ---------------------------------------------------------------- T10
def book_ids(tokenizer, n: int) -> list[int]:
    from pcm.tasks.pg19 import first_long_book

    return first_long_book(tokenizer, "validation", n)["ids"][:n]


@pytest.mark.gpu
def test_t10_throughput(gpu, request):
    from pcm.runlog import atomic_write_json

    skip_if_recorded(request, "T10")
    results = {}
    text_ids = None
    for key in THROUGHPUT_READERS:
        tok = hf_tokenizer(key)
        if text_ids is None:  # every Qwen3 reader shares the tokenizer (checked in T6)
            text_ids = book_ids(tok, max(THROUGHPUT_PROMPTS))
        cells = {}
        with make_reader(key, tok, ctx_size=32768) as engine:
            for n in THROUGHPUT_PROMPTS:
                reps = []
                for _ in range(2):  # the first call warms up; the second is reported
                    out = engine.server.post("/completion", {**engine.payload(text_ids[:n], THROUGHPUT_GEN),
                                                             "ignore_eos": True})
                    reps.append(out["timings"])
                t = reps[-1]
                cells[str(n)] = {"prompt_tokens": n, "generated": t.get("predicted_n"),
                                 "prompt_tok_per_s": t.get("prompt_per_second"), "gen_tok_per_s": t.get("predicted_per_second"),
                                 "prefill_s": t.get("prompt_ms", 0) / 1000, "decode_s": t.get("predicted_ms", 0) / 1000,
                                 "first_call": {"prompt_tok_per_s": reps[0].get("prompt_per_second"),
                                                "gen_tok_per_s": reps[0].get("predicted_per_second")}}
            vram = engine.vram()
            ready = engine.server.ready_s
            ident = engine.identity()
        results[key] = {"quant": ident["quant"], "gguf_sha256": ident["gguf_sha256"], "kv": "f16", "ctx_size": 32768,
                        "server_ready_s": ready, "vram": vram, "cells": cells}
    payload = {"what": "llama-server throughput per reader, f16 KV, flash attention, one slot, prompt caching off; "
                       "prompt = PG-19 validation text; 128 tokens generated with end-of-text ignored; second of two calls",
               "llamacpp": ident["llamacpp_tag"], "readers": results, "run": {**_stamp(),
               "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}}
    atomic_write_json(THROUGHPUT_FILE, payload)
    record("T10", {"file": "results/D0_setup/throughput.json", "readers": list(results)})
    for key, r in results.items():
        assert all(c["generated"] == THROUGHPUT_GEN for c in r["cells"].values()), key
