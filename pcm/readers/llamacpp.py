"""The llama.cpp reader: prompts as token ids to llama-server /completion, greedy.

Sampling is fixed to greedy decoding: temperature 0, top_k 1, every other sampler neutral,
a fixed seed, one slot. The answer text is the generated ids before the first stop id,
decoded with the reader's Hugging Face tokenizer exactly as the HF reader decodes them, so
the two engines are compared on the same decoding.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

from pcm.readers.base import Generation, Reader, cut_at_stop
from pcm.readers.server import LlamaServer, ServerError, identity_args

GREEDY = {
    "temperature": 0.0,
    "top_k": 1,
    "top_p": 1.0,
    "min_p": 0.0,
    "typical_p": 1.0,
    "repeat_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "dry_multiplier": 0.0,
    "xtc_probability": 0.0,
}


class LlamaCppReader(Reader):
    backend = "llamacpp"

    def __init__(self, backend: dict, log_dir: Path | None = None, tokenizer=None, start: bool = True):
        """backend: a method configuration's backend block (see pcm.readers.resolve_backend)."""
        from pcm.readers import resolve_backend

        self.spec = resolve_backend(backend)
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.spec["hf_dir"])
            tokenizer.model_max_length = 10**12
        self.tokenizer = tokenizer
        self.cache_prompt = bool(self.spec["cache_prompt"])
        self.seed = int(self.spec["server_args"].get("seed", 0))
        self.server = LlamaServer(self.spec["exe"], self.spec["gguf"], self.spec["ctx_size"], self.spec["server_args"],
                                  log_dir=log_dir, name=f'llama-server-{self.spec["reader"]}',
                                  startup_timeout=self.spec["startup_timeout"], request_timeout=self.spec["request_timeout"])
        if start:
            self.server.start()

    def identity(self) -> dict:
        from pcm.readers import backend_identity

        ident = backend_identity(self.spec["block"])
        if self.server.cmd:  # the command actually run, for the record
            ident["command_args"] = identity_args(self.server.cmd)
        return ident

    def payload(self, prompt_ids: Sequence[int], max_new_tokens: int) -> dict:
        return {"prompt": [int(t) for t in prompt_ids], "n_predict": int(max_new_tokens), **GREEDY, "seed": self.seed,
                "cache_prompt": self.cache_prompt, "return_tokens": True, "stream": False, "n_probs": 0}

    def generate(self, prompt_ids: Sequence[int], max_new_tokens: int, stop_ids: Sequence[int]) -> Generation:
        ids = [int(t) for t in (prompt_ids.tolist() if hasattr(prompt_ids, "tolist") else prompt_ids)]
        if len(ids) + int(max_new_tokens) > self.spec["ctx_size"]:
            raise ServerError(f"prompt {len(ids)} + answer {max_new_tokens} tokens exceed the server context "
                              f'{self.spec["ctx_size"]}', "error")
        t0 = time.perf_counter()
        try:
            out = self.server.post("/completion", self.payload(ids, max_new_tokens))
        except ServerError:
            # rule 5.5.2: the caller records this example as failed; the server is restarted once and the run goes on
            # (a lost GPU raises GpuLost from the server and is not caught here)
            try:
                self.server.restart()
            except ServerError:
                pass
            raise
        total = time.perf_counter() - t0
        gen = [int(t) for t in out.get("tokens", [])]
        kept, hit = cut_at_stop(gen, stop_ids)
        text = self.tokenizer.decode(kept, skip_special_tokens=True).strip()
        t = out.get("timings", {}) or {}
        timings = {
            "prompt_tokens": len(ids),
            "new_tokens": len(kept),
            "prefill_s": (t.get("prompt_ms") or 0.0) / 1000.0,
            "decode_s": (t.get("predicted_ms") or 0.0) / 1000.0,
            "total_s": total,
            "prompt_n": t.get("prompt_n"),
            "cached_tokens": t.get("cache_n", out.get("tokens_cached")),
            "prompt_tok_per_s": t.get("prompt_per_second"),
            "gen_tok_per_s": t.get("predicted_per_second"),
        }
        stop_type = out.get("stop_type") or ""
        if hit or stop_type == "eos":
            stop = "stop_id"
        elif stop_type == "limit" or len(gen) >= int(max_new_tokens):
            stop = "length"
        else:
            stop = stop_type
        return Generation(text=text, ids=kept, timings=timings, stop=stop)

    def tokenize(self, text: str) -> list[int]:
        """The server's own tokenization (tests only: measured prompts are never tokenized by the server)."""
        return self.server.tokenize(text, add_special=False, parse_special=True)

    def vram(self) -> dict:
        return self.server.vram.report() if self.server.vram else {}

    def close(self) -> None:
        self.server.stop()
