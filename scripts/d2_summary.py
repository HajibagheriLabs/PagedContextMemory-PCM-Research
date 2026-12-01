"""D2 summary: the code suite as built (no experiment). Writes results/D2_code_suite/summary.json and tables.md.

Reads results/D2_code_suite/{repos_measure.jsonl, repos_choice.json, docs_manifest.jsonl, external_lengths.json,
sizes.json, verify.json}, configs/code_repos.yaml, and two stored documents for the shortened examples.

    python scripts/d2_summary.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pcm.runlog import atomic_write_json, atomic_write_text  # noqa: E402

OUT = REPO_ROOT / "results" / "D2_code_suite"
LENGTHS = ["8k", "16k", "32k", "64k", "128k", "256k", "512k", "1M"]


def rows(name: str) -> list[dict]:
    return [json.loads(x) for x in (OUT / name).read_text(encoding="utf-8").splitlines() if x.strip()]


def short(text: str, head: int = 400) -> str:
    text = text.strip("\n")
    return text if len(text) <= head else text[:head] + " ..."


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "code_tasks.yaml").read_text(encoding="utf-8"))
    pinned = yaml.safe_load((REPO_ROOT / "configs" / "code_repos.yaml").read_text(encoding="utf-8"))["repos"]
    measured = {r["repo"]: r for r in rows("repos_measure.jsonl")}
    choice = json.loads((OUT / "repos_choice.json").read_text(encoding="utf-8"))
    man = rows("docs_manifest.jsonl")
    out: dict = {"repositories": {}, "documents": {}, "evidence": {}, "questions": {}}

    # repositories
    for full in cfg["repos"]["candidates"]:
        m = measured[full]
        out["repositories"][full] = {
            "tag": m["tag"], "commit": m["commit"][:12], "license": choice["licenses"][full], "github_license": m["github_license"],
            "python_share": m["python_share"], "py_files": m["py_files"], "usable_files": m["usable_files"],
            "unparsable_files": m["unparsable_files"], "undecodable_files": m["undecodable_files"], "usable_tokens": m["usable_tokens"],
            "archive_mib": round(m["archive_bytes"] / 2**20, 1),
            "split": pinned[full]["split"] if full in pinned else None, "left_out": choice["left_out"].get(full)}

    # documents: counts, lengths, repositories, files, attempts
    by_cell = defaultdict(list)
    for d in man:
        by_cell[(d["split"], d["length_name"])].append(d)
    for (split, length), ds in sorted(by_cell.items(), key=lambda kv: (kv[0][0] != "test", LENGTHS.index(kv[0][1]))):
        target = ds[0]["length_nominal"]
        rel = np.asarray([d["length_tokens"] / target for d in ds])
        hist = Counter(min(9, int((1 - r) * 1000)) for r in rel)  # 0.1% bins below the target
        out["documents"][f"{split}|{length}"] = {
            "n": len(ds), "target": target, "min": int(min(d["length_tokens"] for d in ds)),
            "median": int(np.median([d["length_tokens"] for d in ds])), "max": int(max(d["length_tokens"] for d in ds)),
            "below_target_permille_hist": {f"{k / 10:.1f}-{(k + 1) / 10:.1f}%": hist.get(k, 0) for k in range(10)},
            "repositories": dict(Counter(d["repo"] for d in ds)), "files_median": int(np.median([d["n_files"] for d in ds])),
            "files_min": int(min(d["n_files"] for d in ds)), "files_max": int(max(d["n_files"] for d in ds)),
            "attempts_median": float(np.median([d["attempts"] for d in ds])), "attempts_max": int(max(d["attempts"] for d in ds)),
            "mib": round(sum(d["bytes"] for d in ds) / 2**20, 1)}

    # evidence depth deciles and question parameters (test split)
    test = [d for d in man if d["split"] == "test"]
    for task in ("CR1", "CR2", "CR3", "CR4"):
        designated, items, ks, hops_dec, span = Counter(), Counter(), Counter(), defaultdict(Counter), []
        for d in test:
            q = d["questions"][task]
            if q["depth_decile"] is not None:
                designated[q["evidence"][0]["decile"]] += 1
            for e in q["evidence"]:
                items[e["decile"]] += 1
                hops_dec[e["hop"]][e["decile"]] += 1
                span.append(e["tok_end"] - e["tok_start"])
            ks[q["k"]] += 1
        out["evidence"][task] = {
            "designated_deciles": {str(k): designated.get(k, 0) for k in range(10)} if designated else None,
            "all_items_deciles": {str(k): items.get(k, 0) for k in range(10)},
            "items": sum(items.values()), "item_tokens": {"median": int(np.median(span)), "max": int(max(span))},
            "k_or_n": dict(sorted(ks.items())),
            "designated_matches_index": sum(1 for d in test if d["questions"][task]["depth_decile"] is not None
                                            and d["questions"][task]["evidence"][0]["decile"] == d["index"] % 10)}
        by_len = Counter((d["length_name"], d["questions"][task]["k"]) for d in test)
        out["questions"][task] = {"k_or_n_by_length": {f"{L}|{k}": v for (L, k), v in sorted(by_len.items(), key=lambda x: (LENGTHS.index(x[0][0]), x[0][1]))}}
    cr2 = [int(d["questions"]["CR2"]["answers"][0]) for d in test]
    cr4 = [int(d["questions"]["CR4"]["answers"][0]) for d in test]
    out["questions"]["CR2"]["answer_range"] = [min(cr2), max(cr2)]
    out["questions"]["CR4"]["answer_counts"] = dict(sorted(Counter(cr4).items()))
    out["questions"]["CR3"]["answer_sizes"] = dict(sorted(Counter(len(d["questions"]["CR3"]["answers"]) for d in test).items()))
    out["documents_total"] = {"test": len(test), "train": len(man) - len(test),
                              "test_repositories": len({d["repo"] for d in test}),
                              "train_repositories": len({d["repo"] for d in man if d["split"] == "train"})}
    assert not ({d["repo"] for d in test} & {d["repo"] for d in man if d["split"] == "train"}), "train and test share a repository"

    out["external_histograms"] = external_histograms(cfg)
    out["fit_32k"] = fit_32k(cfg)
    out["cost"] = cost_table()
    for name in ("external_lengths.json", "sizes.json", "verify.json"):
        p = OUT / name
        out[name.removesuffix(".json")] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    # shortened examples (one test document at 8K)
    from pcm.tasks.code.questions import doc_path, read_doc

    ex_doc = read_doc(doc_path("test", "8k", 0, 3, cfg))
    out["examples"] = {"doc": ex_doc["id"], "repo": ex_doc["repo"], "length_tokens": ex_doc["length_tokens"], "tasks": {}}
    for task, q in ex_doc["questions"].items():
        out["examples"]["tasks"][task] = {"question": q["question"], "answers": q["answers"],
                                          "evidence": [short(e["text"], 300) for e in q["evidence"]][:3],
                                          "evidence_files": [e["path"] for e in q["evidence"]][:4],
                                          "links": [short(e["text"], 120) for e in q["links"]][:3]}
    out["examples"]["external"] = external_examples(cfg)
    atomic_write_json(OUT / "summary.json", out)
    atomic_write_text(OUT / "tables.md", tables(out))
    print((OUT / "tables.md").read_text(encoding="utf-8"))
    return 0


BINS = [("<= 32K", 32768), ("32K-64K", 65536), ("64K-128K", 131072), ("128K-256K", 262144), ("256K-512K", 524288),
        ("512K-1M", 1048576), ("> 1M", float("inf"))]


def _bin(n: int) -> str:
    return next(name for name, top in BINS if n <= top)


def external_histograms(cfg: dict) -> dict:
    """Items per Qwen3 prompt-length bin of the grid (whole prompt, chat template included)."""
    from pcm.tasks import infbench
    from pcm.tasks.code import lcb
    from pcm.tasks.common import get_tokenizer, iter_jsonl

    tok = get_tokenizer(cfg["tokenizer"])
    out = {}
    for bucket in cfg["external"]["longcodeqa"]["buckets"]:
        p = lcb.meta_file(bucket, tok)
        if p.exists():
            c = Counter(_bin(r["prompt_tokens"]) for r in iter_jsonl(p))
            out[f"LongCodeQA {bucket}"] = {b: c.get(b, 0) for b, _ in BINS}
    for task in infbench.CODE_TASKS:
        p = infbench.meta_file(task, tok)
        if p.exists():
            c = Counter(_bin(r["prompt_tokens"]) for r in iter_jsonl(p))
            out[f"InfiniteBench {task}"] = {b: c.get(b, 0) for b, _ in BINS}
    return out


def fit_32k(cfg: dict) -> dict:
    """For every 32K test document and question: chat prompt tokens + answer budget, against the native window."""
    from pcm.models import chat_segments
    from pcm.tasks.code.questions import TASKS, data_dir, examples_of, prompt_parts, read_doc
    from pcm.tasks.common import count_tokens, get_tokenizer

    tok = get_tokenizer(cfg["tokenizer"])
    worst, over, n = 0, 0, 0
    for path in sorted(data_dir("test", "32k", 0, cfg).glob("*.json")):
        d = read_doc(path)
        for task in TASKS:
            ex = examples_of(d, task, cfg)
            system, before, after = prompt_parts(ex, cfg)
            chat = chat_segments(tok, system, before, after, "")
            total = count_tokens(tok, chat.prefix) + d["length_tokens"] + count_tokens(tok, chat.suffix) + ex["max_new_tokens"]
            worst, over, n = max(worst, total), over + (total > 32768), n + 1
    return {"questions": n, "max_prompt_plus_answer": worst, "over_32768": over}


def cost_table() -> dict:
    """Section 4.5's table from pcm/cost.py (Qwen3-8B, 8,400-token PCM prompt, Qwen3-Embedding-0.6B ingest)."""
    from pcm import cost as C

    r, e = C.reader_config("reader_8b"), C.reader_config("embedder")
    out = {"reader_parameters": C.parameters(r), "embedder_parameters": C.parameters(e), "rows": {}}
    for name, n in (("128K", 131072), ("256K", 262144), ("1M", 1048576)):
        dense = C.forward_flops(r, n)
        one = C.question_cost(r, 8400, 0, n, e, 1)["total_flops"]
        ten = C.question_cost(r, 8400, 0, n, e, 10)["total_flops"]
        out["rows"][name] = {"dense": dense, "pcm_1q": one, "pcm_10q": ten, "ratio_1q": dense / one, "ratio_10q": dense / ten,
                             "ratio_reader_only": dense / C.forward_flops(r, 8400)}
    return out


def external_examples(cfg: dict) -> dict:
    from pcm.tasks.code import lcb
    from pcm.tasks.common import get_tokenizer
    from pcm.tasks.infbench import iter_rows

    out = {}
    tok = get_tokenizer(cfg["tokenizer"])
    it = lcb.load("32K", tok, cfg, n=1)[0]
    out["longcodeqa"] = {"repo": it["repo"], "question": short(it["question"], 700), "answer": it["label"],
                         "context_start": short(it["context"], 200), "length_tokens": it["length_tokens"]}
    for task in ("code_debug", "code_run"):
        row = next(iter_rows(task))
        out[task] = {"input": short(row["input"], 300), "options": row.get("options"), "answer": row["answer"],
                     "context_start": short(row["context"], 200)}
    return out


def tables(s: dict) -> str:
    L = ["# D2 summary (code suite)", ""]
    L += ["## Repositories", "", "| Repository | Tag | Commit | License | Python share | .py files | Usable | Usable tokens | Archive MiB | Split |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r, v in sorted(s["repositories"].items(), key=lambda kv: -kv[1]["usable_tokens"]):
        L.append(f"| {r} | {v['tag']} | {v['commit']} | {v['license']} | {v['python_share']:.2f} | {v['py_files']:,} | "
                 f"{v['usable_files']:,} | {v['usable_tokens']:,} | {v['archive_mib']} | {v['split'] or 'left out: ' + v['left_out']} |")
    L += ["", "## Documents", "", "| Split, length | N | Target | Min | Median | Max | Files (median) | Attempts (median / max) | MiB |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in s["documents"].items():
        L.append(f"| {k} | {v['n']} | {v['target']:,} | {v['min']:,} | {v['median']:,} | {v['max']:,} | {v['files_median']} | "
                 f"{v['attempts_median']:g} / {v['attempts_max']} | {v['mib']} |")
    L += ["", "Length below the target, in 0.1% bins (test and train):", "", "| Split, length | " + " | ".join(next(iter(s["documents"].values()))["below_target_permille_hist"]) + " |",
          "|---|" + "---|" * 10]
    for k, v in s["documents"].items():
        L.append(f"| {k} | " + " | ".join(str(x) for x in v["below_target_permille_hist"].values()) + " |")
    L += ["", "## Evidence depth deciles (test documents)", "", "| Task | Items | " + " | ".join(f"D{i}" for i in range(10)) + " | Designated item in decile index mod 10 |",
          "|---|---|" + "---|" * 10 + "---|"]
    for t, v in s["evidence"].items():
        L.append(f"| {t} (every item) | {v['items']} | " + " | ".join(str(x) for x in v["all_items_deciles"].values()) + f" | {v['designated_matches_index']} |")
        if v["designated_deciles"]:
            L.append(f"| {t} (designated) | {sum(v['designated_deciles'].values())} | " + " | ".join(str(x) for x in v["designated_deciles"].values()) + " | |")
    L += ["", "k (CR2, CR3) and n (CR4) over test documents: " + "; ".join(f"{t}: {v['k_or_n']}" for t, v in s["evidence"].items()), ""]
    ext = s.get("external_lengths") or {}
    if ext:
        L += ["## External code tasks (Qwen3 tokens)", "", "| Task | Items | Context min / median / max | Prompt min / median / max | Fit 32K with answer |", "|---|---|---|---|---|"]
        for b, v in ext["longcodeqa"].items():
            c, p = v["context_tokens"], v["prompt_tokens"]
            L.append(f"| LongCodeQA {b} | {v['items']} ({v['repositories']} repositories) | {c['min']:,} / {c['median']:,} / {c['max']:,} | "
                     f"{p['min']:,} / {p['median']:,} / {p['max']:,} | {v['fit_32k_with_answer']} |")
        for t, v in ext["infbench"].items():
            c, p = v["context_tokens"], v["prompt_tokens"]
            L.append(f"| InfiniteBench {t} | {v['rows']} | {c['min']:,} / {c['median']:,} / {c['max']:,} | {p['min']:,} / {p['median']:,} / {p['max']:,} | 0 |")
    hist = s.get("external_histograms") or {}
    if hist:
        L += ["", "Items per Qwen3 prompt-length bin:", "", "| Task | " + " | ".join(b for b, _ in BINS) + " |", "|---|" + "---|" * len(BINS)]
        for t, v in hist.items():
            L.append(f"| {t} | " + " | ".join(str(x) for x in v.values()) + " |")
    f = s.get("fit_32k")
    if f:
        L += ["", f"32K documents: {f['questions']} questions; largest prompt plus answer budget {f['max_prompt_plus_answer']:,} tokens; "
                  f"{f['over_32768']} above 32,768."]
    c = s.get("cost")
    if c:
        L += ["", f"Cost model (pcm/cost.py): Qwen3-8B {c['reader_parameters']:,} parameters, embedder {c['embedder_parameters']:,}.", "",
              "| Document | Dense | PCM, 1 question | PCM, 10 questions | Reader only |", "|---|---|---|---|---|"]
        for k, v in c["rows"].items():
            L.append(f"| {k} | {v['dense']:.2e} | {v['pcm_1q']:.2e} ({v['ratio_1q']:.0f}x) | {v['pcm_10q']:.2e} ({v['ratio_10q']:.0f}x) | {v['ratio_reader_only']:.0f}x |")
    sz = s.get("sizes") or {}
    if sz:
        L += ["", f"Sizes on disk: archives {sz['totals']['repos'] / 2**30:.2f} GiB, documents {sz['totals']['documents'] / 2**30:.2f} GiB, "
                  f"order caches {sz['order_cache'] / 2**20:.0f} MiB, LongCodeQA length cache {sz['lcb_meta'] / 2**20:.2f} MiB."]
    v = s.get("verify")
    if v:
        L += ["", f"Rebuild check: {v['identical']} of {v['checked']} documents rebuilt identically (commit {v['code']['git_commit'][:7]}{'-dirty' if v['code']['git_dirty'] else ''})."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
