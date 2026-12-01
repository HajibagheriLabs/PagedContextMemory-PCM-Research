"""The Hugging Face reader: Phase A's engine behind the reader interface, numerics unchanged.

It calls pcm.models.load_reader and pcm.prefill.generate_greedy exactly as Phase A's
Native method does (blocks of at most 2,048 tokens, greedy, thinking off).
"""
from __future__ import annotations

import time
from typing import Sequence

from pcm.readers.base import Generation, Reader, cut_at_stop


class HFReader(Reader):
    backend = "hf"

    def __init__(self, model_key: str, dtype: str = "bfloat16", yarn_factor: float | None = None,
                 block: int = 2048, device: str = "cuda:0", model=None, tokenizer=None, yarn_original: int | None = None):
        import torch

        from pcm.models import load_reader

        self.model_key = model_key
        self.dtype = dtype
        self.yarn_factor = None if yarn_factor is None else float(yarn_factor)
        self.block = int(block)
        self.yarn_original = None if yarn_original is None else int(yarn_original)
        if model is None or tokenizer is None:
            model, tokenizer = load_reader(model_key, yarn_factor=self.yarn_factor, dtype=getattr(torch, dtype), device=device,
                                           yarn_original=self.yarn_original)
        self.model, self.tokenizer = model, tokenizer

    def identity(self) -> dict:
        return {"backend": "hf", "reader": self.model_key, "dtype": self.dtype, "yarn_factor": self.yarn_factor,
                "yarn_original": self.yarn_original, "block": self.block}

    def generate(self, prompt_ids: Sequence[int], max_new_tokens: int, stop_ids: Sequence[int]) -> Generation:
        import torch

        from pcm.prefill import generate_greedy

        ids = prompt_ids if isinstance(prompt_ids, torch.Tensor) else torch.tensor(list(prompt_ids), dtype=torch.long)
        timings: dict = {}
        t0 = time.perf_counter()
        out = generate_greedy(self.model, None, ids, int(max_new_tokens), list(stop_ids), self.block, timings=timings)
        total = time.perf_counter() - t0
        out_ids = [int(t) for t in (out.tolist() if hasattr(out, "tolist") else out)]
        kept, hit = cut_at_stop(out_ids, stop_ids)
        text = self.tokenizer.decode(kept, skip_special_tokens=True).strip()
        timings = {**timings, "prompt_tokens": int(len(ids)), "new_tokens": len(kept), "total_s": total}
        return Generation(text=text, ids=kept, timings=timings,
                          stop="stop_id" if hit or len(kept) < int(max_new_tokens) else "length")

    def close(self) -> None:
        import gc

        import torch

        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
