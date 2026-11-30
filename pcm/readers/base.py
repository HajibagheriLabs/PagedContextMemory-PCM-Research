"""The reader interface shared by every engine (specification v2, sections 4.2 and 5.2).

A reader turns prompt token ids into an answer. Prompts are always built in token space
with the Hugging Face tokenizer and chat template (thinking off); engines never tokenize
text for a measured row.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class Generation:
    """One answer.

    text: the generated ids before the first stop id, decoded with the HF tokenizer
          (special tokens skipped, stripped), as Phase A decoded them.
    ids: the generated ids before the first stop id (the stop id itself excluded).
    timings: seconds and counts; at least prompt_tokens, new_tokens, prefill_s, decode_s, total_s.
    stop: "stop_id" (a stop id ended it), "length" (max_new_tokens reached) or the engine's reason.
    """

    text: str
    ids: list[int]
    timings: dict = field(default_factory=dict)
    stop: str = ""


class Reader(ABC):
    """An engine that answers prompts given as token ids, greedily."""

    backend: str = ""

    @abstractmethod
    def generate(self, prompt_ids: Sequence[int], max_new_tokens: int, stop_ids: Sequence[int]) -> Generation:
        """Greedy continuation of prompt_ids, at most max_new_tokens, ending before any of stop_ids."""

    @abstractmethod
    def identity(self) -> dict:
        """Everything that decides an answer besides the prompt: enters method and prompt hashes."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release the engine (GPU memory, server process)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def cut_at_stop(ids: Sequence[int], stop_ids: Sequence[int]) -> tuple[list[int], bool]:
    """ids up to (not including) the first stop id, and whether a stop id was found."""
    stops = set(int(s) for s in stop_ids)
    out: list[int] = []
    for t in ids:
        if int(t) in stops:
            return out, True
        out.append(int(t))
    return out, False
