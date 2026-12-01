# D0 — Phase D bootstrap: readers, llama.cpp backend, data

Dates: 2026-11-30 and 2026-12-01. Machine: local workstation (RTX 3090 24 GB, 16 GB RAM, Windows 10).
No experiment was run. D0 prepares Phase D: the specification switch (version 2.0, local), the pre-registration, a
check of the Phase A numbers that version 2.0 is built on, the second engine (llama.cpp) behind one reader interface,
the five readers with their files and checks, reader tests, and an inventory of the data Phase D adds.

Every number below is read from a file under `results/`:

| File | What it holds |
|---|---|
| `results/PhaseA_review/summary.json`, `tables.md` | the Phase A review (accuracy against prompt length), `scripts/phase_a_review.py` |
| `results/D0_setup/config_check.json` | geometry and KV arithmetic of every reader, `scripts/check_config.py` |
| `results/D0_setup/tests_readers.json` | tests T6 to T9 (and T10's pointer), `tests/test_readers.py` |
| `results/D0_setup/throughput.json` | T10: throughput per reader, the reference of rule 5.5.4 |
| `results/D0_setup/smoke.json` | the smoke question on Qwen3-8B, `scripts/d0_smoke.py` |
| `results/D0_setup/data_inventory.json` | LongCodeBench, InfiniteBench code tasks, BABILong 512K and 1M, `scripts/d0_data_inventory.py` |
| `results/D0_setup/disk.json` | free space, caches, download plan, `scripts/d0_disk.py` |

**Commits.** Code for the reader tests, smoke, config check and inventory: `883216e` (clean); every record in
`tests_readers.json`, `throughput.json`, `smoke.json` and `data_inventory.json` carries it with `git_dirty: false`.
The Phase A review ran on `e029936` (clean), the disk check on `56a2698` (clean), the configuration check on `883216e`.

## 1. Specification and pre-registration

- The specification is now version 2.0; version 1.1 is kept locally. Neither is tracked.
- **D-054** (committed alone, `eebe56a`, before any Phase D result): sections 3 (H7–H14, H5) and 6.6 (Gates G4–G8)
  quoted verbatim in `DEVIATIONS.md`.
- **D-055**, the owner's four decisions: (a) Qwen3-8B Q8_0 as primary reader, with Qwen3-1.7B, 4B and 14B (Q4_K_M) as
  scale points and Qwen3-4B-Instruct-2507 as comparator — confirmed by the owner; (c) KV mode and the text graph
  parked, reported as Phase A results — confirmed by the owner; (b) section 3 as the pre-registration and (d) Phase B
  only for the dense 256K baselines, decided at Gate G8 — delegated by the owner and adopted as written.

## 2. Phase A review (finding F1)

`scripts/phase_a_review.py` rebuilds the table of finding F1 from Phase A's raw rows (rows, labels and commits as the
specification's appendix D lists them). Every value of section 1.2 is reproduced; no correction was needed.

| | Values in section 1.2 | Reproduced |
|---|---|---|
| BABILong qa1–qa5, native 0K / 2K / 8K / 16K / 32K | 60.0 / 57.8 / 57.2 / 42.6 / 43.9 | 60.0 / 57.8 / 57.2 / 42.6 / 43.9 |
| BABILong, tight oracle (8K–256K) | 55.8–58.4 | 55.8–58.4 |
| BABILong, oracle padded to 28,672 tokens | 42.0–45.4 | 42.0–45.4 |
| BABILong, dense YaRN 64K / 128K | 44.0 / 26.0 | 44.0 / 26.0 |
| BABILong, slope per doubling of prompt tokens | −3.15 | −3.15 (17 cells) |
| S2, tight oracle | 94.5–98.0 | 94.5–98.0 |
| S2, native 8K (n = 190) / 16K / 32K | 82.1 / 78.5 / 64.5 | 82.1 / 78.5 / 64.5 |
| S2, oracle padded to 28,672 | 69.5–80.0 | 69.5–80.0 |
| S2, dense YaRN 64K / 128K | 62.5 / 31.2 | 62.5 / 31.2 |
| S2, slope per doubling | −4.85 | −4.85 (23 cells) |

Mean prompt tokens also fall in the ranges the table gives (for example native BABILong 8K 7,632; S2 native 16K
16,433). The slopes are exploratory, as the specification says.

## 3. Engine: llama.cpp

- **Pinned tag b11681** (commit `5e03a1ff4`), prebuilt Windows x64 CUDA 12.4 binaries with the CUDA runtime, in
  `third_party/llama.cpp/b11681/`; the source of the same tag in `third_party/llama.cpp/b11681-src/` (converter,
  gguf-py). `llama-server --version`: "0.7.0-dev (build 11681, commit 5e03a1ff4)"; `--list-devices`: "CUDA0: NVIDIA
  GeForce RTX 3090 (24575 MiB)". This is the build the owner had installed; the newest stable release (v1.1.0,
  2026-11-26) was not used (D-056).
- **No all-quants build.** Visual Studio 2022 Build Tools are installed, a CUDA toolkit is not, so mixed K/V cache types
  (for example K q8_0 with V q4_0) are unavailable locally. `pcm/readers` refuses them rather than let attention fall
  back to the CPU. The one cell of section 4.4 that needs them (4B-2507 dense at 256K, 20.1 GiB) goes to the server.
- **Server settings** (D-058). Every argument that can change an answer is set explicitly, because this build's
  defaults would otherwise act on their own: `--fit` is on by default and changes unset arguments (layers, context) to
  fit the free memory; `-cram` keeps an 8 GiB host-RAM prompt cache by default; the number of slots is automatic.
  Each server runs with `-ngl all --fit off -fa on -np 1 -b 2048 -ub 512 -cram 0 --no-context-shift --seed 0 -lv 4`,
  the K and V types of the method, and for YaRN `--rope-scaling yarn --rope-scale F --yarn-orig-ctx 32768`.
  Environment overrides (`LLAMA_ARG_*`) are removed; the server log goes to `logs/`; the server process ends with its
  parent (Windows job object), so a killed run cannot leave a server holding the GPU.

## 4. Readers

| Key | Model | File | Source | Bytes | sha256 (first 16) |
|---|---|---|---|---|---|
| `reader_8b` | Qwen/Qwen3-8B | Q8_0 | Qwen/Qwen3-8B-GGUF @ 7c41481f | 8,709,518,112 | 408b955510e19612 |
| `reader_1p7b_gguf` | Qwen/Qwen3-1.7B | BF16 | converted from Phase A's snapshot 70d244cc (b11681 converter) | 4,069,679,520 | d5aa00916758513c |
| `reader_1p7b_q8` | Qwen/Qwen3-1.7B | Q8_0 | quantized from the BF16 file (b11681 `llama-quantize`) | 2,165,039,520 | 057a7c30d799d95c |
| `reader_4b` | Qwen/Qwen3-4B | Q8_0 | Qwen/Qwen3-4B-GGUF @ bc640142 | 4,280,404,704 | 8c2f07f26af9747e |
| `reader_14b` | Qwen/Qwen3-14B | Q4_K_M | Qwen/Qwen3-14B-GGUF @ 530227a7 | 9,001,752,960 | 500a8806e85ee9c8 |
| `reader_4b_2507` | Qwen/Qwen3-4B-Instruct-2507 | Q8_0 | ggml-org/Qwen3-4B-Instruct-2507-Q8_0-GGUF @ e6f794d4 | 4,280,403,520 | ae916ede1c010a26 |

- Full hashes, HF revisions of config and tokenizer, windows and YaRN recipes are in `configs/readers.yaml`; the keys are
  registered in `configs/assets.yaml`. Every downloaded file's sha256 equals the hash the hub records for it.
- Qwen publishes no GGUF of Qwen3-4B-Instruct-2507; the file comes from ggml-org, the llama.cpp project's organisation.
- The E17 files of D3 were already on disk (BF16 and IQ4_XS from bartowski, UD-Q4_K_XL from unsloth, Q6_K and Q4_K_M
  from Qwen); they are registered under `variants_8b` with their hashes and are not used before D3 (D-057).
- The 1.7B BF16 file is 4.07 GB rather than the 3.4 GB of section 4.6: Phase A's snapshot stores `lm_head` as a separate
  copy of the embedding (already noted in A0), and the converter keeps both tensors.
- YaRN recipe for the Qwen3 readers: original 32,768; factor = longest prompt + answer of the cell divided by 32,768,
  rounded up to one decimal; factors above 4 are beyond the validated 131,072 tokens and are labelled. None for the
  4B-2507 up to 262,144.

## 5. Configuration checks (`scripts/check_config.py`)

Every reader passes: layers, KV heads and head dimension agree with section 4.1 in the HF config, in the GGUF header and
in `configs/readers.yaml`, and the KV table of section 4.4 is reproduced cell for cell (16 of 16 for the 4B, 8B and
4B-2507; 4 of 4 for the 14B) by `pcm/memory.py`, which now holds the llama.cpp cache types (q8_0 = 34/32 bytes per
element, q4_0 = 18/32).

| Reader | Layers / KV heads / head dim | max_position_embeddings | rope_theta | KV per token f16 / q8_0 / q4_0 (KiB) |
|---|---|---|---|---|
| 1.7B | 28 / 8 / 128 | 40,960 | 1,000,000 | 112 / 59.5 / 31.5 |
| 4B | 36 / 8 / 128 | 40,960 | 1,000,000 | 144 / 76.5 / 40.5 |
| 8B | 36 / 8 / 128 | 40,960 | 1,000,000 | 144 / 76.5 / 40.5 |
| 14B | 40 / 8 / 128 | 40,960 | 1,000,000 | 160 / 85.0 / 45.0 |
| 4B-2507 | 36 / 8 / 128 | 262,144 | 5,000,000 | 144 / 76.5 / 40.5 |

Two facts for later prompts: the Qwen3 GGUF headers record a training context of 40,960, so the vendor recipe needs
`--yarn-orig-ctx 32768` explicitly (this is issue I1 of section 1.3 in the other engine); and the 4B-2507 has a RoPE base
of 5,000,000 against the 4B's 1,000,000, one more way the pair of H9 differs besides post-training.

## 6. Reader code

- `pcm/readers/`: `base.py` (interface: `generate(prompt_ids, max_new_tokens, stop_ids)` returns text, ids, timings and
  the stop reason), `hf.py` (Phase A's engine, calling the same `load_reader` and `generate_greedy`), `server.py`
  (process, health check, logs, failure classification), `llamacpp.py` (prompts as token ids to `/completion`;
  temperature 0, top_k 1, every other sampler neutral, fixed seed; the answer is the ids before the first stop id,
  decoded with the reader's HF tokenizer as the HF path decodes them).
- Failures follow Phase A: the server checks the driver before raising; a lost GPU raises `GpuLost` (exit 75, no retry);
  out of memory or another error is recorded for that example, the server is restarted once and the run goes on.
- Method configurations may carry a `backend` block (type, reader key, context, K and V types, YaRN factor, prompt
  caching, seed). `pcm.eval.runner.method_hash` hashes the configuration with the block replaced by its resolved
  identity (tag, commit, GGUF sha256, quant, every server argument, sampling). Configurations without the block hash as
  in Phase A (`configs/pcm_text.yaml` still gives `a9f9fa050cff`). The runner's native method answers through the
  server when the block says `llamacpp`.

## 7. Tests (`tests/test_readers.py`, commit `883216e`)

All 10 pass (5 CPU, 5 GPU). The 149 earlier CPU tests still pass.

| Test | What | Result |
|---|---|---|
| T6 | HF tokenizer + chat template against `/tokenize`, per segment (prefix, context, suffix: what the harness sends) and on the joined prompt | Qwen3-8B: 200 of 200 prompts identical both ways (7,205,129 tokens; S1, S2 multi-key and multi-value at 8K, BABILong qa1–qa5 at 8K, four InfiniteBench tasks); 20 of 20 for each of the 1.7B, 4B, 14B and 4B-2507 |
| T7 | Same prompt twice, prompt caching off and on (Qwen3-8B, 6 prompts of 7.7K–8.3K tokens, 128-token budget), plus a second question on a cached document | identical tokens in all 7 cases; with caching on, the second call reused 7,750–8,258 cached tokens, and the second question on the same document reused 8,232 |
| T8 | 32K prompt, Qwen3-8B Q8_0, f16 KV | 31,428 prompt tokens, every one processed; prefill 10.59 s (2,968 tokens/s); answer "The most recent location of Mary is bathroom." (target: bathroom); server 12.39 GiB above the idle baseline |
| T9 | YaRN arguments and a 100K prompt with q8_0 KV | factor 3.1 by the rule (100,000 + 64 tokens), context 101,580; the server log shows `freq_scale = 0.322581` (= 1/3.1) and "custom YaRN scaling detected"; prefill 67.9 s (1,472 tokens/s); answer 2283060 = target (S1 needle kept in the cut prompt); server 15.70 GiB |
| T10 | throughput, below | written to `results/D0_setup/throughput.json` |

T7 passing means prompt caching may be used where a method allows it (rule 5.5.3), for example to share one document's
prefill between its questions (D5).

## 8. Throughput (T10, the reference of rule 5.5.4)

f16 KV, flash attention, one slot, caching off, PG-19 validation text, 128 tokens generated (end of text ignored),
the second of two calls. Prompt tokens per second / generated tokens per second; server memory above the idle baseline.

| Reader | Quant | Prompt 512 | Prompt 8,192 | Prompt 32,640 | Server GiB (32K context) |
|---|---|---|---|---|---|
| 1.7B | BF16 | 12,002 / 169.9 | 11,183 / 144.6 | 7,380 / 96.7 | 7.07 |
| 1.7B | Q8_0 | 14,902 / 242.9 | 13,405 / 193.1 | 8,195 / 116.7 | 5.55 |
| 4B | Q8_0 | 8,295 / 132.1 | 6,640 / 111.4 | 3,822 / 75.6 | 8.87 |
| 8B | Q8_0 | 4,862 / 83.7 | 4,290 / 74.9 | 2,897 / 56.8 | 12.39 |
| 14B | Q4_K_M | 2,765 / 72.6 | 2,458 / 67.8 | 1,597 / 51.8 | 13.42 |
| 4B-2507 | Q8_0 | 8,463 / 135.2 | 6,766 / 114.8 | 3,878 / 77.3 | 8.85 |

For scale: an 8,400-token PCM prompt on the 8B prefills in about 2 s; Phase A's HF engine took about 1.9 s per P-T
question on the 1.7B (A8). Peak memory sits below section 4.4's estimates (8B with a 32K f16 window: 12.4 GiB measured
against 15.7 GiB estimated with the embedder, 14.1 without it).

**Smoke (step 12).** Qwen3-8B Q8_0, chat template with thinking off, 19 prompt tokens, greedy: "The capital of France
is Paris." (7 tokens, ended by the end-of-turn id). Server peak 12.37 GiB above the baseline (device peak 13.03 GiB,
32K f16 context).

## 9. Data inventory (`results/D0_setup/data_inventory.json`)

Nothing had to be downloaded except the LongCodeBench code (below): BABILong 512k and 1M, InfiniteBench's code tasks
and LongCodeBench's data were already in the local hub cache.

**LongCodeBench** (`Steefano/LCB`, revision `989d5eff`; Apache-2.0). Two archives: `LongCodeQA.zip` (138 MB; six JSON
files, 599 MB unpacked) and `LongSWE_Bench.zip` (168 MB; Arrow files, 100 rows per bucket; bug fixing, not used by the
specification). LongCodeQA is the task of section 6.2:

| Bucket | Items | Repositories | Prompt tokens, Qwen3: min / median / max | Answer letters A/B/C/D |
|---|---|---|---|---|
| 32K | 113 | 27 | 2,947 / 22,805 / 32,690 | 32 / 18 / 25 / 38 |
| 64K | 76 | 16 | 31,329 / 49,594 / 76,701 | 19 / 19 / 22 / 16 |
| 128K | 92 | 20 | 70,919 / 90,391 / 133,391 | 19 / 22 / 21 / 30 |
| 256K | 65 | 15 | 134,971 / 170,726 / 244,534 | 13 / 17 / 19 / 16 |
| 512K | 47 | 11 | 259,757 / 359,564 / 562,520 | 16 / 13 / 4 / 14 |
| 1M | 50 | 9 | 552,177 / 875,351 / 974,049 | 12 / 17 / 10 / 11 |

- 443 items in all; every question has 4 options (A–D); chance 25%.
- Fields: `prompt`, `repo`, `question`, `correct_letter`, `repo_text`, `prompt_goal`, `is_hard`. In every item,
  `prompt` = `prompt_goal` + "\nRepository: " + `repo_text` + "\nQuestion: " + `question` (checked on all 443), so a
  loader can rebuild the prompt around the repository text and treat `repo_text` as the context. `repo_text` is the
  repository's files, each between "[start of <path>]" and "[end of <path>]" markers (2,526 files in the 32K bucket). `is_hard` is a free-text judgement
  ending in "Yes" or "No" (whether the question needs repository-specific knowledge), not a boolean.
- **Tokenizer behind the bucket names**: tiktoken's `o200k_base` encoding (`third_party/long-code-bench` at commit
  `c4039249`, `src/long_code_bench/data/count_tokens.py`), not Qwen's. In Qwen3 tokens the buckets overlap (the 64K
  bucket reaches 76,701, the 128K bucket starts at 70,919) and the "1M" bucket stays below 974,049. Phase D must place
  LongCodeQA items by their measured Qwen3 length, and items above 32,768 tokens cannot run natively on the 32K readers.
- Official answer parsing (`codeqa_eval.py`): "Final Answer: X", else a letter A–D at the end of the response.
- The repositories are few and repeat (for example 25 of the 113 32K items come from one repository): questions on one
  repository share a context, so LongCodeQA bootstraps must resample by repository (rule 5.5.6).

**InfiniteBench code tasks** (`xinrongzhang2022/InfiniteBench`, revision `90f03943`; same Features spec as Phase A:
`id, context, input, answer, options`):

| Task | Rows | Context tokens, Qwen3: min / median / max | Options | Answer |
|---|---|---|---|---|
| code_debug | 394 | 75,371 / 110,972 / 202,537 | 4 function names | one name |
| code_run | 400 | 84,728 / 95,570 / 98,279 | none | one integer |

Both are above every 32K reader's window. The official answer budget for both is 5 tokens
(`DATA_NAME_TO_MAX_NEW_TOKENS`); A3 found that such budgets cut chat answers before the value (D-030), so D2 must
decide the budget before any row.

**BABILong qa1–qa5 at 512k and 1M** (`RMT-team/babilong`, revision `ee0d5887`): 100 rows per file, fields `input,
question, target`; 205–207 MB per 512k file, 400–401 MB per 1M file. Qwen3 tokens of the input on the first 10 rows:
512k 485,868–507,240; 1M 947,906–990,822 (the nominal lengths are counted with another tokenizer, as A2 found for the
shorter lengths).

## 10. Disk (`results/D0_setup/disk.json`)

| Drive | Holds | Free |
|---|---|---|
| C: | project, HF cache, the 8B Q8_0 | 75.1 GiB of 465 |
| D: | every other GGUF, the new readers' config and tokenizer files | 71.9 GiB of 932 |

Every GGUF file of section 4.6 is already on disk, the E17 files included; what remains of the plan is D2's code
repositories and the new documents and index caches, 15 GB at the specification's upper estimates, which leaves about
61 GiB free on the project drive: above the 25 GB threshold, so nothing has to be deleted.

Regenerable caches, largest first: the text-graph entity edges of Phase A (17.30 GiB), the per-document embeddings
reused by every reader (14.22 GiB), the synthetic sets (2.29 GiB), the spaCy entity edges (1.21 GiB), the semantic
edges (0.67 GiB), the codec calibration and PG-19 token caches (0.11 GiB each). The three graph caches (19.2 GiB)
belong to the parked text graph; they could be deleted if space runs short, only with the owner's yes.

## 11. Deviations recorded

D-054 (pre-registration), D-055 (the owner's decisions), D-056 (llama.cpp b11681; no all-quants build), D-057 (reader
files already on disk; 4B-2507 from ggml-org; 1.7B conversion; sentencepiece added for the converter), D-058 (server
settings, sampling, method hash, test scope), D-059 (`check_config.py` checks the Phase D readers by default).

## 12. Open for the next prompts

- D1 can start: the 1.7B BF16 and Q8_0 GGUF files exist, tokenization is identical to the HF path (T6), greedy decoding is
  deterministic with and without prompt caching (T7).
- D2: the answer budgets of Code.Debug and Code.Run (5 tokens officially); LongCodeQA placed by Qwen3 length and
  resampled by repository.
- Mixed K/V types need a CUDA toolkit and an all-quants build, or the server.

## Files added outside the folder tree of the specification

`scripts/d0_smoke.py`, `scripts/d0_data_inventory.py`, `scripts/d0_disk.py` (D0 steps 5, 11, 12);
`third_party/long-code-bench/` (git-ignored, LongCodeBench's code at `c4039249`, read for its tokenizer and answer
parsing).
