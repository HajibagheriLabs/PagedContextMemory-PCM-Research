"""Data inventory for Phase D (prompt D0, step 11): what is on disk, documented before any loader is written.

- LongCodeBench (Steefano/LCB): LongCodeQA files (per length bucket: items, fields, repositories,
  answer letters, options per question, characters and Qwen3 tokens of the prompt), how the prompt
  is composed from its fields, and LongSWE-Bench (rows and columns per bucket, not used by the spec).
- InfiniteBench code_debug and code_run: rows, fields, options, answer form, Qwen3 tokens of the context.
- BABILong qa1-qa5 at 512k and 1M: rows, fields, file sizes, Qwen3 tokens of the input (first 10 rows).

Every file is read one at a time (JSON lines streamed; the LongCodeQA and BABILong JSON files are
loaded one file at a time and released). Writes results/D0_setup/data_inventory.json.

Usage: python scripts/d0_data_inventory.py
"""
from __future__ import annotations

import gc
import io
import json
import re
import statistics
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from pcm.runlog import atomic_write_json  # noqa: E402

OPTION = re.compile(r"^\s*([A-J])\)", re.M)


def dist(values: list[int]) -> dict:
    if not values:
        return {}
    v = sorted(values)
    return {"n": len(v), "min": v[0], "p10": v[len(v) // 10], "median": statistics.median(v), "p90": v[(9 * len(v)) // 10],
            "max": v[-1], "mean": round(sum(v) / len(v), 1)}


def ntok(tok, text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])


def lcb(tok) -> dict:
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download("Steefano/LCB", repo_type="dataset", local_files_only=True,
                                  allow_patterns=["*.zip", "README.md"]))
    out = {"repo": "Steefano/LCB", "revision": snap.name, "files": {}, "long_code_qa": {}, "long_swe_bench": {}}
    for z in ("LongCodeQA.zip", "LongSWE_Bench.zip"):
        out["files"][z] = (snap / z).stat().st_size
    zf = zipfile.ZipFile(snap / "LongCodeQA.zip")
    order = ["32K", "64K", "128K", "256K", "512K", "1M"]
    for name in sorted((i.filename for i in zf.infolist() if i.filename.endswith(".json")),
                       key=lambda n: order.index(Path(n).stem)):
        t0 = time.time()
        items = json.loads(zf.read(name))
        fields = sorted(set().union(*(set(x) for x in items)))
        composed = sum(1 for x in items if x["prompt"].startswith(x["prompt_goal"]) and x["repo_text"] in x["prompt"]
                       and x["prompt"].rstrip().endswith(x["question"].rstrip()))
        between = Counter()
        for x in items:
            i = x["prompt"].find(x["repo_text"])
            j = x["prompt"].rfind(x["question"])
            between[repr(x["prompt"][len(x["prompt_goal"]):i])] += 1
            between[repr(x["prompt"][i + len(x["repo_text"]):j])] += 1
        n_opts = Counter(len(OPTION.findall(x["question"])) for x in items)
        letters = Counter(x["correct_letter"] for x in items)
        repos = Counter(x["repo"] for x in items)
        p_tokens = [ntok(tok, x["prompt"]) for x in items]
        out["long_code_qa"][Path(name).stem] = {
            "file": name, "bytes_uncompressed": zf.getinfo(name).file_size, "items": len(items), "fields": fields,
            "prompt_composed_as_goal_repo_question": composed, "joiners": dict(between.most_common(4)),
            "options_per_question": dict(sorted(n_opts.items())), "correct_letter": dict(sorted(letters.items())),
            "repositories": len(repos), "top_repositories": dict(repos.most_common(8)),
            "prompt_chars": dist([len(x["prompt"]) for x in items]), "prompt_qwen3_tokens": dist(p_tokens),
            "question_qwen3_tokens": dist([ntok(tok, x["question"]) for x in items]),
            "is_hard_values": dict(Counter(type(x["is_hard"]).__name__ for x in items)),
            "is_hard_example_tail": items[0]["is_hard"][-200:] if isinstance(items[0]["is_hard"], str) else items[0]["is_hard"],
            "example": {"repo": items[0]["repo"], "question": items[0]["question"][:600], "correct_letter": items[0]["correct_letter"],
                        "prompt_goal": items[0]["prompt_goal"]},
            "seconds": round(time.time() - t0, 1),
        }
        print(f"LongCodeQA {name}: {len(items)} items, Qwen3 tokens {out['long_code_qa'][Path(name).stem]['prompt_qwen3_tokens']}",
              flush=True)
        del items
        gc.collect()
    # LongSWE-Bench: Arrow streams written by `datasets` (not used by the specification; documented only)
    import pyarrow as pa

    zs = zipfile.ZipFile(snap / "LongSWE_Bench.zip")
    for info in zs.infolist():
        if info.filename.endswith(".arrow"):
            table = pa.ipc.open_stream(io.BytesIO(zs.read(info.filename))).read_all()
            bucket = info.filename.split("/")[1]
            col = table.column("num_tokens").to_pylist() if "num_tokens" in table.column_names else []
            out["long_swe_bench"][bucket] = {"rows": table.num_rows, "columns": table.column_names,
                                             "num_tokens_o200k": dist(col)}
            del table
            gc.collect()
    out["tokenizer_behind_lengths"] = (
        "The bucket names count tokens with tiktoken's o200k_base encoding (third_party/long-code-bench at "
        "c4039249, src/long_code_bench/data/count_tokens.py: count_repo_tokens and count_tokens). Qwen3 token "
        "counts are measured here.")
    return out


def infbench_code(tok) -> dict:
    from pcm.hub import dataset_path

    root = dataset_path("xinrongzhang2022/InfiniteBench", ["code_debug.jsonl", "code_run.jsonl"])
    out = {"repo": "xinrongzhang2022/InfiniteBench", "revision": root.name}
    for task in ("code_debug", "code_run"):
        path = root / f"{task}.jsonl"
        n, fields, ctx_tok, ctx_chars, n_opts, ans_forms, inputs = 0, set(), [], [], Counter(), Counter(), []
        first = None
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                n += 1
                fields |= set(row)
                ctx_chars.append(len(row["context"]))
                ctx_tok.append(ntok(tok, row["context"]))
                n_opts[len(row.get("options") or [])] += 1
                ans = row.get("answer")
                ans_forms[f"{type(ans).__name__}[{len(ans) if isinstance(ans, list) else ''}]"] += 1
                inputs.append(row.get("input", "")[:200])
                if first is None:
                    first = {k: (v[:400] if isinstance(v, str) else v) for k, v in row.items()}
        out[task] = {"file": path.name, "bytes": path.stat().st_size, "rows": n, "fields": sorted(fields),
                     "options_per_row": dict(n_opts), "answer_form": dict(ans_forms), "context_chars": dist(ctx_chars),
                     "context_qwen3_tokens": dist(ctx_tok), "distinct_inputs": len(set(inputs)), "example": first}
        print(f"InfiniteBench {task}: {n} rows, Qwen3 tokens {out[task]['context_qwen3_tokens']}", flush=True)
    return out


def babilong_long(tok, sample: int = 10) -> dict:
    from pcm.hub import dataset_path

    out = {"repo": "RMT-team/babilong", "lengths": {}}
    for length in ("512k", "1M"):
        for qa in ("qa1", "qa2", "qa3", "qa4", "qa5"):
            root = dataset_path("RMT-team/babilong", [f"data/{qa}/{length}.json"])
            out["revision"] = root.name
            path = root / "data" / qa / f"{length}.json"
            rows = json.loads(path.read_text(encoding="utf-8"))
            toks = [ntok(tok, r["input"]) for r in rows[:sample]]
            out["lengths"].setdefault(length, {})[qa] = {
                "bytes": path.stat().st_size, "rows": len(rows), "fields": sorted(rows[0]),
                "input_chars": dist([len(r["input"]) for r in rows]), "input_qwen3_tokens_first_rows": dist(toks)}
            print(f"BABILong {qa} {length}: {len(rows)} rows, Qwen3 tokens (first {sample}) {dist(toks)}", flush=True)
            del rows
            gc.collect()
    return out


def main() -> None:
    from transformers import AutoTokenizer

    from pcm.env import collect_env
    from pcm.readers import reader_entry

    tok = AutoTokenizer.from_pretrained(reader_entry("reader_8b")["hf_dir_path"])
    tok.model_max_length = 10**12
    t0 = time.time()
    report = {"tokenizer": "Qwen3 (reader_8b; shared by every Qwen3 reader)", "env": collect_env(),
              "lcb": lcb(tok), "infbench_code": infbench_code(tok), "babilong_long": babilong_long(tok)}
    report["seconds"] = round(time.time() - t0, 1)
    atomic_write_json(REPO_ROOT / "results" / "D0_setup" / "data_inventory.json", report)
    print("wrote results/D0_setup/data_inventory.json")


if __name__ == "__main__":
    main()
