# E31 Protocol: H16 Oracle and Distractor Diagnostic (v1)

- **Status:** Frozen before any E31 inference (`2026-12-28`)
- **Experiment ID:** `E31_h16_oracle`
- **Deviation Register Entry:** `D-091` (`DEVIATIONS.md`)
- **Epistemic Classification:** **Post-hoc mechanistic diagnostic** — NOT a confirmatory amendment, re-test, or revision of `H16`. The confirmatory verdict for `H16` remains fixed as reported in `reports/D6c_native.md` and frozen in `results/E30_native/`.
- **Branch:** `paper1-submission` (base evidence freeze tag: `paper1-evidence-freeze-2026-12-28` at `337e101760d894b270f3fd2dfe6bf727dc930353`)

---

## 1. Motivation and Scope

In `E30` (`D6c`, Gemma 3 12B IT, native 131,072-token window), `PCM-T` (`P-T`, 16,384-token budget) outperformed full native 128K (`N0-G`) by `+23.06 pp` (`95% CI [+17.50, +28.61]`, `97.5% [+16.67, +29.17]`, `202/360` vs. `119/360`). Because `E30` varied both evidence selection and total context length/distractor composition simultaneously, it could not separate how much of the remaining error and advantage stems from:

1. whether the annotated gold spans alone suffice for this reader (`oracle_only`),
2. adding ~16K tokens of unrelated same-document pages around identical gold evidence (`oracle_random_16k`), versus
3. replacing random non-evidence pages with the highest-ranked (hard/similar) non-evidence pages returned by the frozen hybrid retriever at matched token length (`oracle_similar_16k`).

All `E31` analyses were designed *after* observing `E30` results and are strictly diagnostic and mechanistic.

### Prior Exposure and Limitations Disclosed Upfront

- All `200` 128K BABILong question IDs (and `400/400` across 64K + 128K in `E30`) overlap with `E20` (`results/E20_grid/runs.jsonl`).
- Code tasks `code:CR1` and `code:CR2@a2` share `40` source repository documents (`80` questions over `40` documents); paired document-level resampling preserves this clustering.
- `code:CR2@a2` missed the `E28` 8K readiness floor and is retained in the primary 9-task diagnostic mean and excluded only in the descriptive 8-task `G6` subset (mirroring `E30`).
- `E31` evaluates a single reader artifact (Gemma 3 12B IT `Q6_K` with `q8_0` KV cache), single seed (`3`), and single nominal length (`128K`). Findings do not generalize automatically to other architectures, quantizations, lengths, or untrained tasks.

---

## 2. Frozen Dataset, Reader, Runtime, and Scoring Parity with E30

`E31` never modifies `configs/d6c_native.yaml`, any `E30` script, or `results/E30_native/`. It reuses the exact frozen artifacts from `E30`:

- **Questions:** All `360` `k == 128` rows from `results/E30_native/manifest.json` (`9` tasks × `40` questions, `seed = 3`, `ordinal` `0..39`):
  - `synth:S2_multikey` (`reserve = 64`)
  - `synth:S2_multivalue` (`reserve = 128`)
  - `babilong:qa1`–`babilong:qa5` (`reserve = 20` each)
  - `code:CR1` (`reserve = 48`)
  - `code:CR2@a2` (`reserve = 1024`)
- **Source files & SHA-256 verification:** `data/cache/e30/<sha256(id)>.json`, verified against `row['file']` and `digest(context) == row['source']` at build and inference time.
- **Gold evidence spans:** Exact token spans `row['readers']['gemma3_12b_it_q6kv8']['spans']` (`[lo, hi)` half-open indices in the document tokenized standalone with `add_special_tokens=False`), verified non-empty, in bounds, and strictly non-overlapping (touching/adjacent spans where `next_lo == prev_hi` are merged without a gap marker).
- **Page & unit cuts:** Exact `E30` cutters and `results/E30_native/pages.json` fingerprints:
  - Text tasks (`synth:*`, `babilong:*`): `pcm.chunking.cut_document(tok, context, unit=128, snap=32)`, nominal pages of `4` units (`page_of[u] = u // 4`).
  - Code tasks (`code:CR1`, `code:CR2@a2`): `pcm.index.code_units.cut_code(tok, context, unit=128, snap=32, per_page=4)`, per-file pages (`units.page_of`).
  - Verified against `pages.json[id]['pages']['gemma3_12b_it_q6kv8']` and `units.n_tokens == row['readers'][key]['tokens']`.
- **Reader & server:** Exact `E30` / `E28` inventory (`google_gemma-3-12b-it-Q6_K.gguf`, SHA-256 `a1385c0fd73b8fcb560bf55f9e1870346292a096476a2b9372aa04bd0aeae1d0`; tokenizer `grimjim/gemma-3-12b-it` rev `edaaac55d952182c1473702fba0c1aa03890490d`; server `third_party/llama.cpp/b11681/llama-server.exe`), `native = 131072`, `sliding = 1024`, `global_every = 6`, `cache_type_k = q8_0`, `cache_type_v = q8_0`, `load_mode = none`, `n_gpu_layers = all`, `fit = off`, `flash_attn = on`, `parallel = 1`, `seed = 0`, no context shift.
- **Prompt wrapper:** Exact `scripts/d6b_adapter.wrapper(tok, r, x)` (`render` chat template with `add_generation_prompt=True, enable_thinking=False`, splitting at document boundary into `pre` and `post` token ID arrays). Control token sequence `[2, 105, 106, 105]` verified on every prompt.
- **Decoding:** Cold only (`cache_prompt = False`; no warm repeat pass), greedy (`temperature = 0`, `top_k = 1`, `seed = 0`), stops `[1, 106]`, exact per-task `reserve`, exact `scripts/d6b_adapter.completion` stream checks (including `D-087` final-slot EOS check).
- **Scoring:** Exact `pcm.eval.metrics.score(prediction, example)`.
- **Frozen hybrid retriever:** Exact `E30` / `D4` retrieval configuration:
  - Embedder revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` (`bfloat16`, `batch_size = 128`, left-padded last-token normalized embeddings, shipped query prompt, no document instruction).
  - BM25 `k1 = 1.5`, `b = 0.75`, `epsilon = 0.25` (identifier-split `code_terms` for code tasks, standard text BM25 for text tasks).
  - Reciprocal-rank fusion `rrf([cos, bm25], k = 60)` with `competition_ranks`, unit-to-page ranking via `page_order` (text) / `page_rank_of` (code).
  - Unfiltered top-page selection is cross-checked during build against saved `results/E30_native/runs.jsonl` `pt` rows to confirm retriever parity.

---

## 3. Experimental Conditions

Two baseline conditions are **reused directly** from `results/E30_native/runs.jsonl` (`k == 128`, cold rows, never rerun). Three new conditions are executed in `E31` on all `360` questions (`1,080` cold outputs total).

| Condition | ID | Source | Context Body Construction |
|---|---|---|---|
| Full native 128K | `native` | Saved E30 (`N0-G`) | Full formatted document (never rerun). |
| PCM-selected 16K | `pt` | Saved E30 (`P-T`) | Frozen hybrid retriever top pages (~16K budget, never rerun). |
| Gold spans only | `oracle_only` | **New E31** | Exact merged annotated gold evidence spans only, in document order, no truncation. **Evidence-sufficiency diagnostic; NOT claimed as a universal upper bound or ceiling.** |
| Gold + random 16K | `oracle_random_16k` | **New E31** | Exact merged gold evidence spans + deterministic fixed-seed random non-evidence whole pages (excluding *every* page overlapping *any* gold span), in document order, up to `selected_content_tokens <= 16,384`. |
| Gold + similar 16K | `oracle_similar_16k` | **New E31** | Exact merged gold evidence spans + highest-ranked non-evidence whole pages from the frozen hybrid retriever (excluding *every* page overlapping *any* gold span), prefix chosen to minimize `|selected_content_tokens - C4_selected_content_tokens|` subject to `selected_content_tokens <= 16,384`, in document order. |

### Exact Rationale for Gold Spans + Non-Evidence Whole Pages

Using exact merged gold spans (rather than full gold-overlapping pages) ensures two invariants:
1. Conditions 3, 4, and 5 share the **exact identical gold evidence spans**, eliminating any confound from extra neighboring sentences inside gold pages.
2. Questions with many scattered evidence spans fit far below `16,384` tokens (for example, `e30-babilong-qa3-128k-006` has `148` spans = `890` raw tokens, whereas its `106` gold-overlapping pages total `54,080` tokens and exceed the budget).

**Hard Stop Rule (No Silent Truncation):** If any question's `oracle_only` `selected_content_tokens` exceeds `16,384`, the builder must STOP and document the offending ID(s); gold evidence is never silently truncated.

### Prompt Assembly Parity (`PCMText` vs. `PCMCode`)

All three new conditions assemble merged `[a, b)` token spans (gold spans union selected non-evidence page spans, adjacent spans with `a == prev_b` merged into one contiguous run) in strict ascending document order using the exact `E30` `P-T` assembler for that task family:

- **Text tasks (`synth:*`, `babilong:*`, 7/9 tasks, 280/360 questions):** `pcm.expand.expand_text(ctx_ids, merged_spans, gap_ids)` with `gap_ids = tok.encode("\n[...]\n", add_special_tokens=False)` (`[107, 173169, 107]`, 3 tokens) and no headers.
- **Code tasks (`code:CR1`, `code:CR2@a2`, 2/9 tasks, 80/360 questions):** Exact `pcm.index.code_units.Expander` rules generalized from unit runs to arbitrary token spans `[a, b)`, with contiguous spans spanning a file boundary split at the file start so every run carries its own exact file header:
  - Before every run `[a, b)`: `# file: <path> (lines <l0>-<l1>)\n` using the exact `line_of` formula from `pcm/index/code_units.py`.
  - Between non-adjacent runs (`a > prev_b`): `# [...]\n` if the preceding character ends with `\n`, else `\n# [...]\n`. (For touching runs split at a file boundary, insert `\n` if needed before the next `# file:` header and no gap marker.)
  - This matches `E30` `P-T`'s actual code prompt assembly (`PCMCode`) exactly and prevents an artificial missing-filename confound in `code:CR1` where retrieved distractor files can share method names (e.g., `async_step_user`) with the target file.

### Deterministic Distractor Selection and Token-Length Matching

- **Non-evidence page pool:** `candidate_pages = [p for p in all_pages if p not in gold_pages]`, where `gold_pages` contains every page having at least one unit overlapping any gold token span `[lo, hi)`. Every distractor page is strictly verified to have zero token overlap with every gold span.
- **Condition 4 (`oracle_random_16k`):** `distractor_seed = 31`. For each question, derive `seed_i = int.from_bytes(sha256(f"{distractor_seed}|{id}".encode("utf8")).digest()[:8], "little")`, shuffle `candidate_pages` with `random.Random(seed_i)`, and append whole pages in shuffled order until the next page would push the assembled `selected_content_tokens` strictly above `16,384` (stop on first page that does not fit, matching `fill_pages_tokens`).
- **Condition 5 (`oracle_similar_16k`):** Let `non_ev_ranked = [p for p in hybrid_page_ranking if p not in gold_pages]` in strict descending frozen hybrid-rank order. Evaluate prefixes `m = 0, 1, 2, ...` while assembled `selected_content_tokens(m) <= 16,384`. Select `m*` minimizing `|selected_content_tokens(m) - c4_selected_content_tokens|`, breaking ties toward smaller `m` (fewer pages). No pages are skipped or reordered.

### Token Accounting (Tracked Separately on Every Row)

- `gold_span_tokens`: total tokens across merged gold evidence spans (excluding gaps/headers).
- `distractor_page_tokens`: total tokens across selected non-evidence pages (excluding gaps/headers; `0` for `oracle_only`).
- `gap_header_tokens`: `selected_content_tokens - (gold_span_tokens + distractor_page_tokens)`.
- `selected_content_tokens`: `len(body_ids)` — exact context body token count inserted between `pre` and `post` (matches `E30` `selected`). Must satisfy `<= 16,384` for all `1,080` prompts.
- `formatted_prompt_tokens`: `len(pre) + len(body_ids) + len(post)` — exact token count sent to `llama-server`.
- `formatted_reserve`: `formatted_prompt_tokens + reserve` — must satisfy `<= 131,072` for all `1,080` prompts.

Note: Because `pre` and `post` are identical across Conditions 3, 4, and 5 for a given question, `C5_formatted - C4_formatted == C5_selected - C4_selected` identically for every question.

---

## 4. Ordering, Pilot, and No-Tuning Rule

- **Order randomization:** `order_seed = 31`. For each unique document `source` (shared across `code:CR1` and `code:CR2@a2` on the same repository document), assign one of the three cyclic permutations of `["oracle_only", "oracle_random_16k", "oracle_similar_16k"]`, cycling in balanced blocks of 3 with deterministic shuffling (`random.Random(31)`), so every condition appears equally often in positions 1, 2, and 3 across documents.
- **Pilot batch:** `pilot = (ordinal < 2)` — exact `2` questions per task × `9` tasks = `18` questions × `3` conditions = **`54` outputs**.
- **Pilot purpose:** Engineering validation only (end-to-end execution, peak VRAM, measured prefill/decode throughput, ETA for the remaining `1,026` outputs). **Zero parameter, prompt, budget, or condition changes may be made in response to pilot accuracy.** All `54` pilot outputs remain in `results/E31_h16_oracle/runs.jsonl` and are included in the final `1,080`-output run without rerunning.
- **Full-run handoff rule:** The full remaining `1,026` outputs are run only after explicit human approval of the pilot throughput/ETA report (if projected duration exceeds 1 hour, hand off the PowerShell command for standalone execution).
- **Compute cap:** `cap_gpu_hours = 12` (covers pilot, server reloads, and full run).

---

## 5. Planned Contrasts and Statistical Inference

All contrasts are computed on the **360 paired 128K questions**, reporting the equally weighted 9-task macro-average as the primary diagnostic summary, alongside per-task rows and the descriptive 8-task `G6` subset (excluding `code:CR2@a2`).

- **Primary diagnostic contrast:**
  $$\Delta_{\text{similar}-\text{random}} = A(\text{oracle\_similar\_16k}) - A(\text{oracle\_random\_16k})$$
  Isolates the effect of semantic/lexical distractor similarity (hard vs. random non-evidence pages) holding gold evidence, document order, assembly markers, and approximate token length constant.
- **Secondary diagnostic contrast:**
  $$\Delta_{\text{random}-\text{oracle}} = A(\text{oracle\_random\_16k}) - A(\text{oracle\_only})$$
  *Explicit confound disclosure:* This contrast jointly bundles total context length (`~16K` vs. `<1.4K` tokens), positional separation/distance, and irrelevant distractor content. It must not be attributed to length alone or distractors alone.
- **Descriptive contrasts against saved E30 arms (reused, never rerun):**
  - `A(oracle_similar_16k) - A(pt)`: gold-evidence completeness gap under hard-distractor 16K context (note minor length/header/gap differences vs. `E30` `P-T`).
  - `A(oracle_only) - A(pt)`: total gap between `P-T` and concise gold evidence alone.
  - `A(oracle_similar_16k) - A(native)`, `A(oracle_random_16k) - A(native)`, `A(oracle_only) - A(native)`: oracle-seeded 16K and evidence-only compared against full native 128K.
- **Bootstrap method:** Exact `E30` paired whole-document cluster bootstrap (`pcm` / `scripts/d6b_summary.draws`): `10,000` resamples, `seed = 0`, stratified within task (and repository for code, keeping `code:CR1` and `code:CR2@a2` on shared repository-document draws). Report percentile **95% CI** and **97.5% sensitivity CI**. No family-wise multiplicity adjustment is applied; all contrasts are post-hoc mechanistic diagnostics.

---

## 6. Retry, Failure, Exclusion, and Clean-Source Rules

- **Clean source:** Before any GPU execution, verify clean git status over `pcm`, `scripts`, `configs`, `tests`, `DEVIATIONS.md`, and `paper/protocols`.
- **No silent substitutions or truncation:** Every question must have valid gold spans, zero distractor overlap, `selected_content_tokens <= 16,384`, and `formatted_reserve <= 131,072`.
- **Crash recovery:** Each request logs a `started` line to `attempts.jsonl` before submission and an `ok` or `failed` line to `runs.jsonl` after completion. Any attempt lacking a completion row is flagged as unresolved on resume.
- **Failures:** Ordinary runtime errors (`oom` or `error`) are logged as `status='failed'` rows with `kind` from `pcm.health.classify_failure`, preserved permanently, and require explicit `--retry-failed` to reattempt.
- **GPU loss:** `gpu_lost` writes `interrupted_<ns>.json` and exits with code `75` (`EXIT_GPU_LOST`) without marking the row failed.
- **Completeness:** Pooled diagnostic estimates require `1,080/1,080` unique `status='ok'` rows (`360 × 3`) under one frozen `signature` with `0` unresolved/failed rows and `0` duplicate successes. No pooled estimate is reported with missing cells.

---

## 7. Output Schema (`results/E31_h16_oracle/`)

| File | Description |
|---|---|
| `manifest.json` | Frozen 360 questions × 3 conditions metadata, `source`/`file` hashes, page fingerprints, gold/distractor page IDs, merged spans, exact token counts (`gold_span_tokens`, `distractor_page_tokens`, `gap_header_tokens`, `selected_content_tokens`, `formatted_prompt_tokens`, `formatted_reserve`), `prompt_hash`, `order`, `pilot` flag, C4–C5 length-match stats, and E30 `P-T` retriever-parity check summary. |
| `freeze.json` | SHA-256 hashes of `manifest.json`, `configs/e31_h16_oracle.yaml`, `paper/protocols/h16_oracle_diagnostic_v1.md`, `results/E30_native/{manifest.json,pages.json,freeze.json}`, all E31/reused scripts, `pcm/**/*.py`, reader/server/embedder identities, and the composite `signature`. |
| `loads.jsonl` | One record per server startup: `startup_s`, `loading_s`, `layout`, cold/stream `fixture`, git commit, `signature`, hardware/driver/PyTorch/Python snapshot. |
| `attempts.jsonl` | Append-only pre-submission log (`id`, `attempt`, `load`, `condition`, `example`, `task`, `source`, `signature`, `git_commit`, `status='started'`). |
| `runs.jsonl` | Append-only completion log (`id`, `attempt`, `load`, `condition`, `example`, `document`, `source`, `task`, `k`, `ordinal`, `pilot`, `first`, `status`, `prompt_hash`, `selected_content_tokens`, `formatted_prompt_tokens`, `formatted_reserve`, `gold_span_tokens`, `distractor_page_tokens`, `gap_header_tokens`, `gold_hit_all`, `distractor_gold_overlap`, `prompt`, `prefill`, `cache_hit`, `new`, `stop`, `boundary`, `prediction`, `score`, `ttft_s`, `prefill_s`, `decode_s`, `seconds`, `wall`, `peak`, `host`, `output_hash`, `signature`, `git_commit`, `git_dirty`). |
| `clock.json` | Cumulative charged and elapsed wall seconds against `cap_gpu_hours`. |
| `audit.csv` | Generated by `scripts/e31_h16_oracle_check.py`: one row per attempt with `id`, `attempt`, `load`, `status`, `error`, `resolved`. |
| `pilot_profile.json` | Generated after the 54-output pilot: per-condition throughput, prefill/decode seconds, peak VRAM, and projected ETA for the remaining `1,026` outputs (no accuracy tuning fields). |
| `summary.json` / `contrasts.csv` | Generated only after all `1,080/1,080` outputs complete (Phase 4 final reporting). |
