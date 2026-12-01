"""LongCodeBench's LongCodeQA (`Steefano/LCB`; specification, section 6.2; structure documented in D0).

Data: LongCodeQA.zip in the local hub cache, one JSON file per bucket (LQA/32K.json ... LQA/1M.json). Every item has
`prompt` = `prompt_goal` + "\\nRepository: " + `repo_text` + "\\nQuestion: " + `question` + "\\n" (checked on all 443
items), so the context is `repo_text` and the official prompt is rebuilt around it, token for token.

Prompt: as LongCodeBench sends it to chat models (src/long_code_bench/models/*.py): the whole prompt as one user
message, no system message; thinking off. Answer: LongCodeBench's own parser (LongCodeQAEvaluator._parse_final_answer:
"Final Answer: X", else a letter A-D at the end), compared with `correct_letter`. Answer budget and chance from
configs/code_tasks.yaml (D-060: 64 tokens; 4 options).

Lengths: each item runs at its own length. The bucket names count tokens with tiktoken's o200k_base encoding; the
Qwen3 length of the context and of the whole prompt are measured once and cached under
data/meta/lcb/<tokenizer tag>/<bucket>.jsonl. Cluster: the repository (D-060), since items on one repository share
most of their context.
"""
from __future__ import annotations

import json
import zipfile
from functools import lru_cache
from pathlib import Path

from pcm.runlog import JsonlLog
from pcm.tasks.common import count_tokens, repo_path, tokenizer_tag

TASK = "longcodeqa"
JOIN_REPO, JOIN_QUESTION, END = "\nRepository: ", "\nQuestion: ", "\n"


def archive_path(cfg: dict) -> Path:
    from huggingface_hub import snapshot_download

    e = cfg["external"]["longcodeqa"]
    snap = Path(snapshot_download(e["repo"], repo_type="dataset", local_files_only=True, allow_patterns=[e["archive"]]))
    return snap / e["archive"]


@lru_cache(maxsize=1)
def _items_cached(path: str, bucket: str) -> tuple:
    with zipfile.ZipFile(path) as zf:
        return tuple(json.loads(zf.read(f"LQA/{bucket}.json")))


def items(bucket: str, cfg: dict) -> list[dict]:
    if bucket not in cfg["external"]["longcodeqa"]["buckets"]:
        raise ValueError(f"unknown LongCodeQA bucket {bucket!r}")
    return list(_items_cached(str(archive_path(cfg)), bucket))


def prompt_parts(example: dict) -> tuple[str, str, str]:
    """(system, user text before the context, user text after it): no system turn."""
    row = example["row"]
    return "", row["prompt_goal"] + JOIN_REPO, JOIN_QUESTION + row["question"] + END


def check_composition(item: dict) -> None:
    if item["prompt"] != item["prompt_goal"] + JOIN_REPO + item["repo_text"] + JOIN_QUESTION + item["question"] + END:
        raise ValueError(f"LongCodeQA item of {item['repo']} is not composed as goal + repository + question")


def meta_file(bucket: str, tokenizer) -> Path:
    return repo_path("data/meta/lcb") / tokenizer_tag(tokenizer) / f"{bucket}.jsonl"


def ensure_meta(bucket: str, tokenizer, cfg: dict) -> dict[int, dict]:
    """Qwen3 tokens of every item's context and whole prompt (chat template included), cached one line per item."""
    from pcm.models import chat_segments

    jl = JsonlLog(meta_file(bucket, tokenizer), id_field="index")
    have = {r["index"]: r for r in jl.rows()}
    for i, it in enumerate(items(bucket, cfg)):
        if i in have:
            continue
        check_composition(it)
        system, before, after = prompt_parts({"row": it})
        chat = chat_segments(tokenizer, system, before, after, it["repo_text"])
        n = count_tokens(tokenizer, it["repo_text"])
        rec = {"index": i, "repo": it["repo"], "length_tokens": n,
               "prompt_tokens": count_tokens(tokenizer, chat.prefix) + n + count_tokens(tokenizer, chat.suffix)}
        jl.append(rec)
        have[i] = rec
    return have


def load(bucket: str, tokenizer, cfg: dict, n: int | None = None) -> list[dict]:
    """The items of one bucket in the harness's common form (the first n, or all)."""
    e = cfg["external"]["longcodeqa"]
    meta = ensure_meta(bucket, tokenizer, cfg)
    out = []
    for i, it in enumerate(items(bucket, cfg)):
        if n is not None and i >= n:
            break
        m = meta[i]
        out.append({
            "id": f"lcb-{bucket}-{i:03d}", "benchmark": "lcb", "task": TASK, "family": "longcodeqa", "length_name": bucket,
            "index": i, "cluster": it["repo"], "repo": it["repo"],
            "row": {"prompt_goal": it["prompt_goal"], "question": it["question"], "repo": it["repo"]},
            "context": it["repo_text"], "question": it["question"], "answers": [it["correct_letter"]],
            "label": it["correct_letter"], "length_tokens": m["length_tokens"], "prompt_tokens": m["prompt_tokens"],
            "evidence": [], "depth_decile": None, "max_new_tokens": int(e["max_new_tokens"]), "chance": float(e["chance"]),
        })
    return out


def score(prediction: str, example: dict) -> float:
    from pcm.tasks.official import longcodeqa

    return float(longcodeqa().parse_final_answer(prediction or "") == example["label"])
