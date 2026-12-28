"""Deterministic E31 prompt builder, retriever-parity check, and freeze manifest.

Reuses frozen E30 128K questions, page fingerprints, reader tokenizer, hybrid
retriever configuration, and exact PCM-T prompt assembly (PCMText for text tasks,
PCMCode headers and gap markers for code tasks) without modifying any E30 file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from d6b_adapter import wrapper
from d6b_pages import fingerprint
from pcm.chunking import cut_document
from pcm.expand import expand_text
from pcm.index import select as S
from pcm.index.bm25 import BM25
from pcm.index.code_units import GAP, HEADER, Expander, code_terms, cut_code, fill_pages_tokens, page_rank_of
from pcm.readers.readiness import C, check, digest, sha, tokenizer
from pcm.runlog import JsonlLog, atomic_write_json

CFG_PATH = ROOT / "configs/e31_h16_oracle.yaml"
CFG = yaml.safe_load(CFG_PATH.read_bytes())
KEY = CFG["reader"]
READER = C["readers"][KEY]
E30_DIR = ROOT / "results" / CFG["reference"]
E30_CACHE = ROOT / "data/cache/e30"
E28_HOME = ROOT / "results" / C["experiment"]
OUT = ROOT / "results" / CFG["experiment"]
RANK_CACHE = ROOT / "data/cache/e31_ranks.jsonl"
TASKS = C["tasks"][1:]
CONDS = list(CFG["conditions"])
BUDGET = int(CFG["budget"])
UNIT = int(CFG["unit"])
SNAP = int(CFG["snap"])
PAGE = int(CFG["page"])
PER_PAGE = PAGE // UNIT
NATIVE_LIMIT = int(READER["native"])


def read_json(path: Path):
    return json.loads(path.read_bytes())


def stable_seed(global_seed: int, item_id: str) -> int:
    h = hashlib.sha256(f"{global_seed}|{item_id}".encode("utf8")).digest()
    return int.from_bytes(h[:8], "little")


def merge_token_spans(spans: list[list[int]], n_tokens: int, allow_touch: bool = True) -> list[list[int]]:
    """Sort half-open token spans [a, b), assert strict non-overlap, merge touching spans."""
    check(bool(spans), "empty spans")
    ordered = sorted((int(a), int(b)) for a, b in spans)
    out: list[list[int]] = []
    for a, b in ordered:
        check(0 <= a < b <= n_tokens, f"span [{a}, {b}) out of bounds [0, {n_tokens}]")
        if out:
            check(a >= out[-1][1], f"strictly overlapping spans {out[-1]} and [{a}, {b}]")
            if allow_touch and a == out[-1][1]:
                out[-1][1] = b
                continue
        out.append([a, b])
    return out


def make_code_meta(ctx: str, units) -> dict:
    nl = (
        np.flatnonzero(np.frombuffer(ctx.encode("utf-32-le"), dtype=np.uint32) == ord("\n"))
        if ctx
        else np.zeros(0, dtype=np.int64)
    )
    head_nl = [
        int(nl[np.searchsorted(nl, a)]) if np.searchsorted(nl, a) < len(nl) else len(ctx)
        for _, a, _ in units.files
    ]
    file_char = np.asarray([a for _, a, _ in units.files], dtype=np.int64)
    file_tok = [int(np.searchsorted(units.starts, a, side="left")) for _, a, _ in units.files]
    return {"nl": nl, "head_nl": head_nl, "file_char": file_char, "file_tok": file_tok, "tok_cache": {}}


def _split_code_spans_by_file(spans: list[list[int]], units, code_meta: dict) -> list[list[int]]:
    """Split contiguous spans at file starts so every code run carries its own exact file header."""
    file_char = code_meta["file_char"]
    file_tok = code_meta["file_tok"]
    out: list[list[int]] = []
    for a, b in spans:
        c0 = int(units.starts[a])
        c1 = max(c0, int(units.ends[b - 1]) - 1)
        f_lo = max(0, int(np.searchsorted(file_char, c0, side="right") - 1))
        f_hi = max(0, int(np.searchsorted(file_char, c1, side="right") - 1))
        if f_lo == f_hi:
            out.append([a, b])
        else:
            cur = a
            for f in range(f_lo + 1, f_hi + 1):
                cut = file_tok[f]
                if cur < cut < b:
                    out.append([cur, cut])
                    cur = cut
            if cur < b:
                out.append([cur, b])
    return out


def _cached_tok_len(tok, text: str, cache: dict[str, list[int]]) -> list[int]:
    if text not in cache:
        cache[text] = tok.encode(text, add_special_tokens=False)
    return cache[text]


def _code_span_header(ctx: str, units, code_meta: dict, a: int, b: int) -> str:
    nl = code_meta["nl"]
    head_nl = code_meta["head_nl"]
    file_char = code_meta["file_char"]
    c0 = int(units.starts[a])
    c1 = max(c0, int(units.ends[b - 1]) - 1)
    f_lo = max(0, int(np.searchsorted(file_char, c0, side="right") - 1))
    f_hi = max(0, int(np.searchsorted(file_char, c1, side="right") - 1))
    check(f_lo == f_hi, f"code span [{a}, {b}) crosses file boundary ({f_lo} vs {f_hi})")
    h = head_nl[f_lo]
    has_header = units.files[f_lo][0] not in ("<document>", "<preamble>")

    def line_of(c: int) -> int:
        if not has_header:
            return int(np.searchsorted(nl, c, side="left") - np.searchsorted(nl, file_char[f_lo], side="left")) + 1
        if c <= h:
            return 0
        return int(np.searchsorted(nl, c, side="left") - np.searchsorted(nl, h, side="left"))

    return HEADER.format(path=units.files[f_lo][0], a=line_of(c0), b=line_of(c1))


def _code_gap_text(ctx: str, units, prev_b: int) -> str:
    end_char = int(units.ends[prev_b - 1])
    return GAP if ctx[end_char - 1 : end_char] == "\n" else "\n" + GAP


def assemble_body(
    tok,
    ctx: str,
    units,
    spans: list[list[int]],
    is_code: bool,
    gap_ids: list[int],
    code_meta: dict | None = None,
) -> tuple[list[int], int, int, list[list[int]]]:
    """Assemble context body token IDs in document order with exact E30 PCM-T markers."""
    merged = merge_token_spans(spans, units.n_tokens, allow_touch=True)
    if not is_code:
        ctx_t = torch.from_numpy(units.ids.astype(np.int64))
        gap_t = torch.as_tensor(gap_ids, dtype=torch.long)
        body_t, gaps = expand_text(ctx_t, merged, gap_t)
        gap_tok = int(gaps) * len(gap_ids)
        return body_t.tolist(), int(gaps), gap_tok, merged

    assert code_meta is not None
    tok_cache = code_meta["tok_cache"]
    runs = _split_code_spans_by_file(merged, units, code_meta)
    parts: list[int] = []
    gaps = 0
    extra_tok = 0
    prev_b = None
    for a, b in runs:
        if prev_b is not None and a > prev_b:
            g_text = _code_gap_text(ctx, units, prev_b)
            g_ids = _cached_tok_len(tok, g_text, tok_cache)
            parts.extend(g_ids)
            extra_tok += len(g_ids)
            gaps += 1
        elif prev_b is not None and a == prev_b:
            end_char = int(units.ends[prev_b - 1])
            if ctx[end_char - 1 : end_char] != "\n":
                nl_ids = _cached_tok_len(tok, "\n", tok_cache)
                parts.extend(nl_ids)
                extra_tok += len(nl_ids)
        h_text = _code_span_header(ctx, units, code_meta, a, b)
        h_ids = _cached_tok_len(tok, h_text, tok_cache)
        parts.extend(h_ids)
        extra_tok += len(h_ids)
        parts.extend(int(v) for v in units.ids[a:b])
        prev_b = b
    return parts, int(gaps), int(extra_tok), merged


def assembled_length(
    tok,
    ctx: str,
    units,
    spans: list[list[int]],
    is_code: bool,
    gap_len: int,
    code_meta: dict | None = None,
) -> int:
    """Fast exact assembled body length matching assemble_body()."""
    merged = merge_token_spans(spans, units.n_tokens, allow_touch=True)
    raw = sum(b - a for a, b in merged)
    if not is_code:
        return raw + max(0, len(merged) - 1) * gap_len
    assert code_meta is not None
    tok_cache = code_meta["tok_cache"]
    runs = _split_code_spans_by_file(merged, units, code_meta)
    extra = 0
    prev_b = None
    for a, b in runs:
        if prev_b is not None and a > prev_b:
            extra += len(_cached_tok_len(tok, _code_gap_text(ctx, units, prev_b), tok_cache))
        elif prev_b is not None and a == prev_b:
            end_char = int(units.ends[prev_b - 1])
            if ctx[end_char - 1 : end_char] != "\n":
                extra += len(_cached_tok_len(tok, "\n", tok_cache))
        extra += len(_cached_tok_len(tok, _code_span_header(ctx, units, code_meta, a, b), tok_cache))
        prev_b = b
    return raw + extra


def page_of_array(units, is_code: bool) -> np.ndarray:
    return units.page_of if is_code else (np.arange(units.n_units, dtype=np.int64) // PER_PAGE)


def page_spans_for(units, page_ids: list[int], is_code: bool) -> list[list[int]]:
    if not page_ids:
        return []
    if is_code:
        parts = [units.units_of_page(int(p)) for p in sorted(set(int(x) for x in page_ids))]
        kept = np.concatenate(parts).astype(np.int64)
    else:
        kept = S.units_of_pages(page_ids, PER_PAGE, units.n_units)
    return S.spans_of(kept, units.bounds)


def span_overlap_count(spans_a: list[list[int]], spans_b: list[list[int]]) -> int:
    count = 0
    for a0, a1 in spans_a:
        for b0, b1 in spans_b:
            if a0 < b1 and b0 < a1:
                count += 1
    return count


def all_gold_contained(gold_spans: list[list[int]], merged_spans: list[list[int]]) -> bool:
    return all(any(l <= a and b <= h for l, h in merged_spans) for a, b in gold_spans)


def compute_all_orders(rows: list[dict]) -> dict[str, list[str]]:
    """Balanced cyclic order across unique documents, shared across CR1 and CR2@a2."""
    rng = random.Random(int(CFG["order_seed"]))
    orders: dict[str, list[str]] = {}
    cycle = [0, 1, 2]
    for row in rows:
        doc = row["source"]
        if doc not in orders:
            if len(orders) % 3 == 0:
                rng.shuffle(cycle)
            shift = cycle[len(orders) % 3]
            orders[doc] = CONDS[shift:] + CONDS[:shift]
    return orders


def load_e30_128k_rows() -> tuple[list[dict], dict]:
    m = read_json(E30_DIR / "manifest.json")
    pages = read_json(E30_DIR / "pages.json")
    check(not m["gaps"], "E30 manifest has gaps")
    rows = [r for r in m["rows"] if r["k"] == int(CFG["k"])]
    rows.sort(key=lambda x: (x["ordinal"], TASKS.index(x["task"])))
    check(len(rows) == 360 and len({r["id"] for r in rows}) == 360, "expected 360 unique 128K E30 rows")
    for task in TASKS:
        g = [r for r in rows if r["task"] == task]
        check([r["ordinal"] for r in g] == list(range(40)), f"ordinal gap in {task}")
        check(len({r["source"] for r in g}) == 40, f"duplicate sources in {task}")
    return rows, pages


def load_e30_pt_spans() -> dict[str, dict]:
    out = {}
    for r in JsonlLog(E30_DIR / "runs.jsonl").rows():
        if r.get("k") == int(CFG["k"]) and r.get("arm") == "pt" and r.get("status") == "ok":
            out[r["example"]] = {
                "spans": r["spans"],
                "pages": r["pages"],
                "gaps": r["gaps"],
                "selected": r["selected"],
            }
    check(len(out) == 360, f"expected 360 E30 pt 128K rows, got {len(out)}")
    return out


def compute_hybrid_rankings(rows: list[dict], tok, pages_json: dict, use_cache: bool = True) -> dict[str, list[int]]:
    """Compute frozen E30 hybrid page rankings with crash-safe per-document JSONL resume."""
    e30_m_sha = sha(E30_DIR / "manifest.json")
    rank_sig = digest(
        json.dumps(
            {"embedder": CFG["embedder"], "rrf_k": CFG["rrf_k"], "bm25": CFG["bm25"], "e30_manifest": e30_m_sha},
            sort_keys=True,
        )
    )
    rankings: dict[str, list[int]] = {}
    rank_log = JsonlLog(RANK_CACHE)
    if use_cache and RANK_CACHE.exists():
        for rec in rank_log.rows():
            if rec.get("rank_sig") == rank_sig and "id" in rec and "pages" in rec:
                rankings[rec["id"]] = [int(p) for p in rec["pages"]]
        if rank_log.bad_lines:
            print(f"Note: ignored {rank_log.bad_lines} partial line(s) in {RANK_CACHE.name}", flush=True)
        print(f"Loaded {len(rankings)} cached hybrid rankings from {RANK_CACHE.name}", flush=True)

    wanted_ids = {r["id"] for r in rows}
    if wanted_ids <= set(rankings):
        return {rid: rankings[rid] for rid in wanted_ids}

    from pcm.index.embed import Embedder

    # Group only documents that still have at least one uncached question.
    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["id"] not in rankings:
            by_source[row["source"]].append(row)

    t0 = time.perf_counter()
    emb = Embedder("embedder", dtype=torch.bfloat16, batch_size=int(CFG["embed_batch"]))
    check(emb.revision == CFG["embedder"], f"embedder revision mismatch: {emb.revision}")
    print(f"Loaded embedder {emb.revision} in {time.perf_counter() - t0:.2f}s ({len(by_source)} docs to compute)", flush=True)

    bcfg = CFG["bm25"]
    k_rrf = float(CFG["rrf_k"])
    start = time.perf_counter()
    for idx, (src, group) in enumerate(sorted(by_source.items()), 1):
        row0 = group[0]
        p0 = E30_CACHE / (digest(row0["id"]) + ".json")
        check(sha(p0) == row0["file"], f"source file drift for {row0['id']}")
        ex0 = read_json(p0)
        ctx = ex0["context"]
        check(digest(ctx) == src, f"source digest mismatch for {row0['id']}")
        is_code = row0["task"].startswith("code:")
        units = cut_code(tok, ctx, UNIT, SNAP, PER_PAGE) if is_code else cut_document(tok, ctx, UNIT, SNAP)
        check(units.n_tokens == row0["readers"][KEY]["tokens"], f"token count drift for {row0['id']}")
        check(fingerprint(units) == pages_json[row0["id"]]["pages"][KEY], f"page fingerprint drift for {row0['id']}")
        texts = units.texts(ctx)
        # Match pcm/index/ingest.py: round embeddings through float16 before float32 dot products.
        doc_emb = np.asarray(emb.encode_documents(texts), dtype=np.float16).astype(np.float32)
        if is_code:
            bm = BM25([code_terms(t) for t in texts], k1=bcfg["k1"], b=bcfg["b"], epsilon=bcfg["epsilon"])
        else:
            bm = BM25.from_texts(texts, k1=bcfg["k1"], b=bcfg["b"], epsilon=bcfg["epsilon"])
        for row in group:
            ex = ex0 if row["id"] == row0["id"] else read_json(E30_CACHE / (digest(row["id"]) + ".json"))
            check(ex["id"] == row["id"] and digest(ex["context"]) == src, f"identity drift for {row['id']}")
            q = str(ex["question"]).strip()
            q_vec = emb.encode_query(q)
            cos = doc_emb @ q_vec
            bm_scores = bm.scores(code_terms(q) if is_code else q)
            order = S.order_by_score(S.rrf([cos, bm_scores], k_rrf))
            pages = [int(p) for p in (page_rank_of(order, units.page_of) if is_code else S.page_order(order, PER_PAGE))]
            rankings[row["id"]] = pages
            if use_cache:
                rank_log.append({"id": row["id"], "source": src, "rank_sig": rank_sig, "pages": pages})
        if idx % 10 == 0 or idx == len(by_source):
            el = time.perf_counter() - start
            rate = el / idx
            eta = rate * (len(by_source) - idx)
            done_q = sum(1 for rid in wanted_ids if rid in rankings)
            print(f"Hybrid ranks {idx}/{len(by_source)} docs ({done_q}/{len(wanted_ids)} q) elapsed={el:.1f}s eta={eta:.1f}s", flush=True)

    # Release GPU memory cleanly
    del emb
    torch.cuda.empty_cache()
    return {rid: rankings[rid] for rid in wanted_ids}


def build_condition_spec(
    cond: str,
    tok,
    ctx: str,
    units,
    pre: list[int],
    post: list[int],
    gold_merged: list[list[int]],
    distractor_pages: list[int],
    is_code: bool,
    gap_ids: list[int],
    code_meta: dict | None,
    reserve: int,
) -> dict:
    d_spans = page_spans_for(units, distractor_pages, is_code)
    overlap = span_overlap_count(gold_merged, d_spans)
    check(overlap == 0, f"distractor/gold token overlap ({overlap}) in {cond}")
    all_spans = gold_merged + d_spans
    body_ids, gaps, gap_header_tok, merged_spans = assemble_body(
        tok, ctx, units, all_spans, is_code, gap_ids, code_meta
    )
    selected_tok = len(body_ids)
    gold_tok = sum(b - a for a, b in gold_merged)
    dist_tok = sum(b - a for a, b in d_spans)
    check(gold_tok + dist_tok + gap_header_tok == selected_tok, f"token accounting mismatch in {cond}")
    check(selected_tok <= BUDGET, f"{cond} selected_content_tokens {selected_tok} > budget {BUDGET}")
    full_ids = pre + body_ids + post
    formatted_tok = len(full_ids)
    formatted_res = formatted_tok + reserve
    check(formatted_res <= NATIVE_LIMIT, f"{cond} formatted_reserve {formatted_res} > native {NATIVE_LIMIT}")
    check([v for v in full_ids if v in READER["controls"]] == READER["controls"], f"control token mismatch in {cond}")
    hit_all = all_gold_contained(gold_merged, merged_spans)
    check(hit_all, f"gold span missing from merged_spans in {cond}")
    return {
        "distractor_pages": [int(p) for p in distractor_pages],
        "n_distractor_pages": len(distractor_pages),
        "merged_spans": [[int(a), int(b)] for a, b in merged_spans],
        "gaps": int(gaps),
        "gold_span_tokens": int(gold_tok),
        "distractor_page_tokens": int(dist_tok),
        "gap_header_tokens": int(gap_header_tok),
        "selected_content_tokens": int(selected_tok),
        "formatted_prompt_tokens": int(formatted_tok),
        "formatted_reserve": int(formatted_res),
        "gold_hit_all": bool(hit_all),
        "distractor_gold_overlap": int(overlap),
        "body_hash": digest(str(body_ids)),
        "prompt_hash": digest(str(full_ids)),
    }


def build_manifest_dict(
    rows: list[dict],
    pages_json: dict,
    rankings: dict[str, list[int]],
    tok,
    e30_pt: dict[str, dict] | None = None,
    limit: int | None = None,
) -> dict:
    gap_ids = tok.encode(CFG["gap_marker_text"], add_special_tokens=False)
    gap_len = len(gap_ids)
    orders = compute_all_orders(rows)
    d_seed = int(CFG["distractor_seed"])

    selected_rows = rows if limit is None else rows[:limit]
    unit_cache: dict[str, tuple] = {}
    built_rows: list[dict] = []
    parity_exact = 0
    parity_total = 0
    parity_diffs: list[dict] = []
    c5_minus_c4: list[int] = []
    c5_minus_c4_by_task: dict[str, list[int]] = defaultdict(list)

    for idx, row in enumerate(selected_rows, 1):
        rid = row["id"]
        src = row["source"]
        p = E30_CACHE / (digest(rid) + ".json")
        check(sha(p) == row["file"], f"source file drift for {rid}")
        ex = read_json(p)
        ctx = ex["context"]
        check(ex["id"] == rid and digest(ctx) == src, f"source digest mismatch for {rid}")
        is_code = row["task"].startswith("code:")
        if src not in unit_cache:
            u = cut_code(tok, ctx, UNIT, SNAP, PER_PAGE) if is_code else cut_document(tok, ctx, UNIT, SNAP)
            check(u.n_tokens == row["readers"][KEY]["tokens"], f"token count drift for {rid}")
            cm = make_code_meta(ctx, u) if is_code else None
            unit_cache[src] = (u, cm)
            if len(unit_cache) > 8:
                unit_cache.pop(next(iter(unit_cache)))
        units, code_meta = unit_cache[src]
        fp = fingerprint(units)
        check(fp == pages_json[rid]["pages"][KEY], f"page fingerprint drift for {rid}")

        gold_raw = [[int(a), int(b)] for a, b in row["readers"][KEY]["spans"]]
        gold_merged = merge_token_spans(gold_raw, units.n_tokens, allow_touch=True)
        pre, post = wrapper(tok, READER, ex)
        reserve = int(row["reserve"])
        p_of = page_of_array(units, is_code)
        n_pages = int(p_of.max()) + 1 if units.n_units else 0

        gold_units = {u_i for a, b in gold_merged for u_i in S.units_of_span(a, b, units.bounds)}
        gold_pages = sorted({int(p_of[u_i]) for u_i in gold_units})
        gold_page_set = set(gold_pages)
        candidate_pages = [pg for pg in range(n_pages) if pg not in gold_page_set]

        # Check E30 P-T retriever parity (unfiltered ranking)
        rank_full = rankings[rid]
        if e30_pt is not None and rid in e30_pt:
            parity_total += 1
            if is_code:
                exp = Expander(tok)
                pt_kept, _ = fill_pages_tokens(
                    np.asarray(rank_full, dtype=np.int64),
                    units.units_of_page,
                    BUDGET,
                    lambda ku: exp.cost(ku, units, ctx),
                )
            else:
                pt_kp = S.fill_pages(np.asarray(rank_full, dtype=np.int64), PAGE, BUDGET)
                pt_kept = S.units_of_pages(pt_kp, PER_PAGE, units.n_units)
            pt_spans = S.spans_of(pt_kept, units.bounds)
            if pt_spans == e30_pt[rid]["spans"]:
                parity_exact += 1
            else:
                parity_diffs.append({"id": rid, "task": row["task"], "e30_pages": e30_pt[rid]["pages"]})

        # Condition 3: oracle_only (hard stop if gold exceeds budget!)
        c3 = build_condition_spec(
            "oracle_only", tok, ctx, units, pre, post, gold_merged, [], is_code, gap_ids, code_meta, reserve
        )

        # Condition 4: oracle_random_16k (deterministic shuffle, prefix-stop at BUDGET)
        shuffled = list(candidate_pages)
        random.Random(stable_seed(d_seed, rid)).shuffle(shuffled)
        c4_pages: list[int] = []
        for pg in shuffled:
            trial_pages = c4_pages + [pg]
            trial_spans = gold_merged + page_spans_for(units, trial_pages, is_code)
            trial_len = assembled_length(tok, ctx, units, trial_spans, is_code, gap_len, code_meta)
            if trial_len > BUDGET:
                break
            c4_pages.append(pg)
        c4 = build_condition_spec(
            "oracle_random_16k", tok, ctx, units, pre, post, gold_merged, c4_pages, is_code, gap_ids, code_meta, reserve
        )
        target_len = c4["selected_content_tokens"]

        # Condition 5: oracle_similar_16k (strict hybrid rank order, closest length <= BUDGET)
        non_ev_ranked = [int(pg) for pg in rank_full if int(pg) not in gold_page_set]
        check(set(non_ev_ranked) == set(candidate_pages), f"ranking page mismatch for {rid}")
        best_m = 0
        best_len = c3["selected_content_tokens"]
        best_diff = abs(best_len - target_len)
        for m in range(1, len(non_ev_ranked) + 1):
            trial_pages = non_ev_ranked[:m]
            trial_spans = gold_merged + page_spans_for(units, trial_pages, is_code)
            trial_len = assembled_length(tok, ctx, units, trial_spans, is_code, gap_len, code_meta)
            if trial_len > BUDGET:
                break
            diff = abs(trial_len - target_len)
            if diff < best_diff:
                best_diff = diff
                best_m = m
                best_len = trial_len
        c5_pages = non_ev_ranked[:best_m]
        c5 = build_condition_spec(
            "oracle_similar_16k", tok, ctx, units, pre, post, gold_merged, c5_pages, is_code, gap_ids, code_meta, reserve
        )

        d_tok = c5["selected_content_tokens"] - c4["selected_content_tokens"]
        c5_minus_c4.append(d_tok)
        c5_minus_c4_by_task[row["task"]].append(d_tok)

        built_rows.append(
            {
                "id": rid,
                "task": row["task"],
                "k": int(row["k"]),
                "ordinal": int(row["ordinal"]),
                "index": int(row["index"]),
                "document": row["document"],
                "source": src,
                "file": row["file"],
                "repo": row.get("repo"),
                "depth": row.get("depth"),
                "seed": row.get("seed"),
                "reserve": reserve,
                "pilot": bool(row["ordinal"] < int(CFG["pilot_n"])),
                "order": orders[src],
                "is_code": is_code,
                "n_tokens": int(units.n_tokens),
                "n_pages": n_pages,
                "page_fingerprint": fp,
                "gold_spans_raw": gold_raw,
                "gold_spans_merged": [[int(a), int(b)] for a, b in gold_merged],
                "gold_pages": gold_pages,
                "wrapper_pre_len": len(pre),
                "wrapper_post_len": len(post),
                "ranking_hash": digest(",".join(str(p) for p in non_ev_ranked)),
                "conditions": {
                    "oracle_only": c3,
                    "oracle_random_16k": c4,
                    "oracle_similar_16k": c5,
                },
            }
        )
        if idx % 60 == 0 or idx == len(selected_rows):
            print(f"Built prompts {idx}/{len(selected_rows)}", flush=True)

    abs_d = [abs(v) for v in c5_minus_c4]
    match_stats = {
        "n": len(c5_minus_c4),
        "mean_c5_minus_c4": float(statistics.mean(c5_minus_c4)),
        "median_c5_minus_c4": float(statistics.median(c5_minus_c4)),
        "min_c5_minus_c4": int(min(c5_minus_c4)),
        "max_c5_minus_c4": int(max(c5_minus_c4)),
        "mean_abs_diff": float(statistics.mean(abs_d)),
        "median_abs_diff": float(statistics.median(abs_d)),
        "p95_abs_diff": float(np.percentile(abs_d, 95)),
        "max_abs_diff": int(max(abs_d)),
        "by_task": {
            t: {
                "mean_diff": float(statistics.mean(vs)),
                "mean_abs_diff": float(statistics.mean(abs(x) for x in vs)),
                "max_abs_diff": int(max(abs(x) for x in vs)),
            }
            for t, vs in sorted(c5_minus_c4_by_task.items())
        },
    }

    return {
        "experiment": CFG["experiment"],
        "epistemic_status": "post-hoc mechanistic diagnostic",
        "deviation": CFG["deviation"],
        "protocol": CFG["protocol"],
        "reference": CFG["reference"],
        "reader": KEY,
        "k": int(CFG["k"]),
        "budget": BUDGET,
        "distractor_seed": d_seed,
        "order_seed": int(CFG["order_seed"]),
        "pilot_n": int(CFG["pilot_n"]),
        "conditions": CONDS,
        "saved_conditions": list(CFG["saved_conditions"]),
        "gap_marker_text": CFG["gap_marker_text"],
        "gap_marker_ids": [int(v) for v in gap_ids],
        "code_header_template": HEADER,
        "code_gap_text": GAP,
        "e30_manifest_sha256": sha(E30_DIR / "manifest.json"),
        "e30_pages_sha256": sha(E30_DIR / "pages.json"),
        "e30_freeze_sha256": sha(E30_DIR / "freeze.json"),
        "embedder_revision": CFG["embedder"],
        "e30_pt_parity": {
            "exact_span_matches": parity_exact,
            "total_checked": parity_total,
            "diffs": parity_diffs,
        },
        "c5_vs_c4_length_match": match_stats,
        "rows": built_rows,
    }


def make_freeze_dict(manifest_sha: str) -> dict:
    pin_files = [
        CFG["protocol"],
        "configs/e31_h16_oracle.yaml",
        "configs/d6a_readiness.yaml",
        "configs/pcm_text_8b.yaml",
        "scripts/e31_h16_oracle_inputs.py",
        "scripts/run_e31_h16_oracle.py",
        "scripts/e31_h16_oracle_check.py",
        "scripts/d6a_inputs.py",
        "scripts/d6b_inputs.py",
        "scripts/d6b_adapter.py",
        "scripts/d6b_pages.py",
        "scripts/d6b_summary.py",
        "results/E30_native/manifest.json",
        "results/E30_native/pages.json",
        "results/E30_native/freeze.json",
    ]
    files = {p: sha(ROOT / p) for p in pin_files}
    files.update({p.relative_to(ROOT).as_posix(): sha(p) for p in sorted((ROOT / "pcm").rglob("*.py"))})
    lock = {
        "experiment": CFG["experiment"],
        "manifest": manifest_sha,
        "files": files,
        "embedder": CFG["embedder"],
        "reader": READER,
        "server": C["args"],
        "budget": BUDGET,
        "distractor_seed": int(CFG["distractor_seed"]),
        "order_seed": int(CFG["order_seed"]),
    }
    lock["signature"] = digest(json.dumps(lock, sort_keys=True))
    return lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Dry-run subset size (never writes manifest/freeze)")
    parser.add_argument("--no-cache", action="store_true", help="Recompute hybrid rankings from scratch")
    parser.add_argument("--verify-determinism", action="store_true", help="Build twice and assert identical hashes")
    args = parser.parse_args()

    tok = tokenizer(READER)
    tok.model_max_length = 10**12
    rows, pages_json = load_e30_128k_rows()
    e30_pt = load_e30_pt_spans()

    subset = rows if args.limit is None else rows[: args.limit]
    rankings = compute_hybrid_rankings(subset, tok, pages_json, use_cache=(not args.no_cache and args.limit is None))
    manifest = build_manifest_dict(rows, pages_json, rankings, tok, e30_pt=e30_pt, limit=args.limit)

    print("E30 P-T parity:", manifest["e30_pt_parity"]["exact_span_matches"], "/", manifest["e30_pt_parity"]["total_checked"], flush=True)
    if manifest["e30_pt_parity"]["diffs"]:
        print("Parity diffs (first 5):", manifest["e30_pt_parity"]["diffs"][:5], flush=True)
    ms = manifest["c5_vs_c4_length_match"]
    print(
        f"C5-C4 match (n={ms['n']}): mean={ms['mean_c5_minus_c4']:.1f} median={ms['median_c5_minus_c4']:.1f} "
        f"min={ms['min_c5_minus_c4']} max={ms['max_c5_minus_c4']} "
        f"mean|diff|={ms['mean_abs_diff']:.1f} p95|diff|={ms['p95_abs_diff']:.1f} max|diff|={ms['max_abs_diff']}",
        flush=True,
    )

    if args.limit is not None:
        print(f"Dry-run complete (--limit {args.limit}); nothing written to {OUT}", flush=True)
        return

    if args.verify_determinism:
        manifest2 = build_manifest_dict(rows, pages_json, rankings, tok, e30_pt=e30_pt, limit=None)
        b1 = json.dumps(manifest, sort_keys=True)
        b2 = json.dumps(manifest2, sort_keys=True)
        check(b1 == b2, "non-deterministic E31 manifest build")
        print("Determinism check PASSED: two full builds identical (sha256=" + digest(b1) + ")", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    m_path = OUT / "manifest.json"
    f_path = OUT / "freeze.json"
    atomic_write_json(m_path, manifest)
    m_sha = sha(m_path)
    lock = make_freeze_dict(m_sha)
    atomic_write_json(f_path, lock)
    print(f"Wrote {m_path} (sha256={m_sha})", flush=True)
    print(f"Wrote {f_path} (signature={lock['signature']})", flush=True)


if __name__ == "__main__":
    main()
