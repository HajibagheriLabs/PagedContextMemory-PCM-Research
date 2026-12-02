# D3 — Readers: weights control, floors, code validity

Date: 2026-12-02. Machine: local workstation (RTX 3090 24 GB, 16 GB RAM, Windows 10). Engine: llama.cpp b11681.

**Status.**

| Gate | Result | Numbers |
|---|---|---|
| G5 weights | **PASSES** | Qwen3-8B Q8_0 - BF16, pooled over 1,600 paired answers: **-0.1 points [-0.5, +0.3]**; 98.3% identical answers |
| G6 floors | **FAILS** | the 8B at 8K passes 5 families (S1, S2, BABILong, BABILong-ext, CR1); **CR2 4.0% [1.0, 8.0]** against a threshold of 50% |
| G7 code-suite validity | **PASSES** (by its rule; read the caveat in section 8) | no-context 0% on CR1-CR4; tight oracle at 128K >= native 8K - 5 points on all four |
| (G4 engine bridge) | failed, accepted under D-063 | every D3 number comes from llama.cpp |

The **consumer-hardware variant** of the 8B is **Q4_K_M** (5.03 GB): +0.2 points [-0.9, +1.3] against BF16 on the native 8K
cells. After G6 failed, the owner decided to proceed with the rest of D3 (D-066); E18 then ran its 16K and 32K curves on the
families each reader retains, and its 128K validity cells in full.

Every number below is read from `results/D3_readers/summary.json` (`scripts/d3_summary.py`), except the Phase A references
of section 5, which come from `results/A3_floor/summary.json`.

| File | What it holds |
|---|---|
| `results/E17_weights/runs.jsonl` | E17: 7,600 rows (stage 1: 3,200; stage 2: 4,400), all `ok` |
| `results/E18_floors/runs.jsonl` | E18: 10,260 rows (10,254 `ok`, 6 `skipped`: BABILong 32K prompts longer than the window) |
| `results/D3_readers/summary.json`, `tables.md` | every table of this report |
| `results/E17_weights/projection_*.json`, `results/E18_floors/projection_*.json` | pilots: seconds per example, peak device memory, throughput checks |

**Commits.** Code `2f2dfdd` (design, D-065), `59b1fa6` (load mode), `b4938ba` (reader order), `589d9c3` (D-066). Rows were
measured on clean trees: 159 E17 pilot rows on `59b1fa6`, 7,441 E17 rows and 5,765 E18 rows on `b4938ba`, 4,495 E18 rows
on `589d9c3`. Between these commits the measured code (runner, readers, tasks) is identical: `b4938ba` changed only the
order of the two readers in stage 1, `589d9c3` only the curve rule of D-066 and the summary script. Method hashes are the
same across them.

## 1. What was run

**Engine.** llama-server b11681 (D-056; D-063): f16 KV cache, flash attention, greedy decoding (temperature 0, top-k 1),
seed 0, one slot, prompt caching off, the GGUF read with load mode none. Prompts are token ids built with the Hugging Face
tokenizer and chat template, thinking off. Server context = method window: 16,384 tokens for every 8K cell and for P-T at
128K; 32,768 for the 16K and 32K cells and the 128K oracle cells. A prompt plus answer budget longer than the window is
skipped, never cut.

**Readers.**

| Short name | Model | File | Source | Bytes |
|---|---|---|---|---|
| 8b-bf16 | Qwen3-8B | BF16 | bartowski/Qwen_Qwen3-8B-GGUF | 16,388,044,064 |
| 8b-q8 | Qwen3-8B | Q8_0 | Qwen/Qwen3-8B-GGUF | 8,709,518,112 |
| 8b-q6k | Qwen3-8B | Q6_K | Qwen/Qwen3-8B-GGUF | 6,725,899,040 |
| 8b-q4km | Qwen3-8B | Q4_K_M | Qwen/Qwen3-8B-GGUF | 5,027,783,488 |
| 8b-udq4kxl | Qwen3-8B | UD-Q4_K_XL | unsloth/Qwen3-8B-GGUF | 5,135,722,304 |
| 8b-iq4xs | Qwen3-8B | IQ4_XS | bartowski/Qwen_Qwen3-8B-GGUF | 4,561,839,648 |
| 4b | Qwen3-4B | Q8_0 | Qwen/Qwen3-4B-GGUF | 4,280,404,704 |
| 4b-2507 | Qwen3-4B-Instruct-2507 | Q8_0 | ggml-org/Qwen3-4B-Instruct-2507-Q8_0-GGUF | 4,280,403,520 |

**Methods.** N0: the reader on the whole document (native). P-T: PCM text mode, the selection of `configs/pcm_text.yaml`
(512-token pages, an 8,192-token budget, hybrid ranking, document order); on code, code units and per-file pages with file
headers counted against the budget (D-064). M3t: the tight oracle (the gold evidence units with one neighbouring unit on each
side; on code with file headers). No-context: the task's question alone, with its system message, no document.

**Cells** (N = 100, the first 100 examples of each cell; code: test documents 0-99 of the length, with their question of
the task).

| Experiment | Readers | Cells |
|---|---|---|
| E17 stage 1 | 8b-q8, 8b-bf16 | N0 at 8K on S1, S2 multi-key, S2 multi-value, S3 3-hop, BABILong qa1-qa5, CR1, CR2; P-T at 128K on S2 multi-key, S2 multi-value, BABILong qa1, qa2, CR2 |
| E17 stage 2 | 8b-q6k, 8b-q4km, 8b-udq4kxl, 8b-iq4xs | the 11 N0 8K cells, paired with BF16 |
| E18 floors | 8b-q8, 4b, 4b-2507 | N0 at 8K on S1, S2 (2 tasks), S3 (2, 3, 4 hops), S4 (count, most frequent), BABILong qa1-qa10, CR1-CR4: 22 cells per reader (the 8B's 11 E17 cells are its rows, not rerun) |
| E18 curves | 8b-q8, 4b-2507 | N0 at 16K and 32K on the retained core families: S2 multi-key, S2 multi-value, BABILong qa1-qa5, CR1 (D-066) |
| E18 validity | 8b-q8 | at 128K: no-context on CR1-CR4; tight oracle on CR1-CR4 and on S2 (2 tasks), BABILong qa1-qa5 |
| E18 context check | 8b-q8 | N0 at 8K with a 32,768-token server context, first 20 examples of S2 multi-key and qa1 (exploratory) |

InfiniteBench (and Code.Debug, Code.Run) has no row that fits 32,768 tokens, so it has no native run (D-022). S3 3-hop
joins the curves only for a reader that retains S3; no reader does.

**Answer budgets** (every method and reader; D-065 item 2): S1 64 tokens, S2 multi-key 64, S2 multi-value 128, S3 and S4 64,
BABILong 20 (official), CR1, CR2, CR4 48, CR3 96.

**Statistics.** Accuracies and paired differences with 95% percentile intervals from 10,000 bootstrap resamples (seed 0).
The four questions of one code document form one cluster and are resampled together (rule 5.5.6); other examples are their
own cluster. A family's accuracy is the unweighted mean of its tasks' accuracies (D-027); its interval resamples each task
separately.

## 2. E17 — Q8_0 against BF16 (Gate G5)

| Condition | Task | BF16 | Q8_0 | Q8_0 - BF16 | 95% CI | Identical answers |
|---|---|---|---|---|---|---|
| N0 8K | S1 | 100.0 | 100.0 | 0.0 | [0.0, 0.0] | 100% |
| N0 8K | S2 multi-key | 97.0 | 98.0 | +1.0 | [0.0, +3.0] | 99% |
| N0 8K | S2 multi-value | 100.0 | 100.0 | 0.0 | [0.0, 0.0] | 99% |
| N0 8K | S3 3-hop | 39.0 | 37.0 | -2.0 | [-5.0, 0.0] | 96% |
| N0 8K | BABILong qa1 | 87.0 | 86.0 | -1.0 | [-3.0, 0.0] | 99% |
| N0 8K | BABILong qa2 | 54.0 | 54.0 | 0.0 | [0.0, 0.0] | 100% |
| N0 8K | BABILong qa3 | 28.0 | 29.0 | +1.0 | [0.0, +3.0] | 97% |
| N0 8K | BABILong qa4 | 59.0 | 57.0 | -2.0 | [-5.0, 0.0] | 98% |
| N0 8K | BABILong qa5 | 80.0 | 80.0 | 0.0 | [0.0, 0.0] | 100% |
| N0 8K | CR1 | 95.0 | 95.0 | 0.0 | [0.0, 0.0] | 100% |
| N0 8K | CR2 | 2.0 | 4.0 | +2.0 | [0.0, +5.0] | 94% |
| P-T 128K | S2 multi-key | 95.0 | 95.0 | 0.0 | [0.0, 0.0] | 100% |
| P-T 128K | S2 multi-value | 100.0 | 100.0 | 0.0 | [0.0, 0.0] | 100% |
| P-T 128K | BABILong qa1 | 78.0 | 77.0 | -1.0 | [-3.0, 0.0] | 97% |
| P-T 128K | BABILong qa2 | 9.0 | 9.0 | 0.0 | [0.0, 0.0] | 97% |
| P-T 128K | CR2 | 0.0 | 0.0 | 0.0 | [0.0, 0.0] | 97% |

Pooled: N0 8K -0.1 [-0.6, +0.5] (1,100 pairs, 98.4% identical); P-T 128K -0.2 [-0.6, 0.0] (500 pairs, 98.2% identical).
**All 1,600 pairs (1,500 clusters): -0.1 [-0.5, +0.3], 98.3% identical. G5 passes**: the difference is above -1.0 points and
its interval contains 0. Q8_0 stays the 8B's format.

## 3. E17 stage 2 — weight formats against BF16

Pooled over the 11 N0 8K cells (1,100 pairs each):

| Format | GB | Format - BF16 | 95% CI | Identical answers | 4-bit |
|---|---|---|---|---|---|
| Q8_0 | 8.71 | -0.1 | [-0.6, +0.5] | 98.4% | no |
| Q6_K | 6.73 | -0.3 | [-1.1, +0.5] | 96.1% | no |
| UD-Q4_K_XL | 5.14 | -0.5 | [-1.7, +0.8] | 91.5% | yes |
| Q4_K_M | 5.03 | +0.2 | [-0.9, +1.3] | 92.6% | yes |
| IQ4_XS | 4.56 | **-1.4** | [-2.6, -0.2] | 91.1% | yes |

By the rule of D-065 item 8, the 4-bit files are taken by size, smallest first: IQ4_XS misses the -1.0 limit; Q4_K_M
passes it. **The consumer-hardware variant is Q4_K_M.** Single cells move by up to 6 points in either direction (Q4_K_M on
qa4: -6.0; IQ4_XS on S3 3-hop: -6.0), which is within what 100 examples allow; only the pooled differences are read.
Identical answers fall from 98% (Q8_0) to 91-93% (4-bit) while pooled accuracy stays within 1.4 points of BF16.

## 4. E18 — floors at native 8K (Gate G6)

Accuracy per task, % [95% CI]:

| Task | Chance | 4B | 8B (Q8_0) | 4B-2507 |
|---|---|---|---|---|
| S1 | 0 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| S2 multi-key | 0 | 96.0 [92.0, 99.0] | 98.0 [95.0, 100.0] | 99.0 [97.0, 100.0] |
| S2 multi-value | 0 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 98.0 [95.0, 100.0] |
| S3 2 hops | 0 | 74.0 [65.0, 83.0] | 63.0 [54.0, 72.0] | 73.0 [64.0, 82.0] |
| S3 3 hops | 0 | 40.0 [31.0, 50.0] | 37.0 [28.0, 47.0] | 46.0 [36.0, 56.0] |
| S3 4 hops | 0 | 26.0 [18.0, 35.0] | 20.0 [12.0, 28.0] | 19.0 [12.0, 27.0] |
| S4 count | 0 | 4.0 [1.0, 8.0] | 7.0 [2.0, 12.0] | 5.0 [1.0, 10.0] |
| S4 most frequent | 20 | 71.0 [62.0, 80.0] | 75.0 [66.0, 83.0] | 88.0 [81.0, 94.0] |
| BABILong qa1 | 16.7 | 82.0 [74.0, 89.0] | 86.0 [79.0, 92.0] | 86.0 [79.0, 92.0] |
| BABILong qa2 | 16.7 | 42.0 [32.0, 52.0] | 54.0 [44.0, 64.0] | 42.0 [32.0, 52.0] |
| BABILong qa3 | 16.7 | 32.0 [23.0, 41.0] | 29.0 [20.0, 38.0] | 28.0 [19.0, 37.0] |
| BABILong qa4 | 16.7 | 52.0 [42.0, 62.0] | 57.0 [47.0, 67.0] | 59.0 [49.0, 69.0] |
| BABILong qa5 | 14.3 | 76.0 [67.0, 84.0] | 80.0 [72.0, 87.0] | 82.0 [74.0, 89.0] |
| BABILong qa6 | 50 | 81.0 [73.0, 88.0] | 89.0 [83.0, 95.0] | 89.0 [82.0, 95.0] |
| BABILong qa7 | (D-028) | 23.0 [15.0, 31.0] | 12.0 [6.0, 19.0] | 35.0 [26.0, 44.0] |
| BABILong qa8 | | 44.0 [34.0, 54.0] | 50.0 [40.0, 60.0] | 56.0 [46.0, 66.0] |
| BABILong qa9 | 50 | 87.0 [80.0, 93.0] | 95.0 [90.0, 99.0] | 92.0 [86.0, 97.0] |
| BABILong qa10 | | 66.0 [56.0, 75.0] | 56.0 [46.0, 66.0] | 61.0 [51.0, 70.0] |
| CR1 | 0 | 98.0 [95.0, 100.0] | 95.0 [90.0, 99.0] | 98.0 [95.0, 100.0] |
| CR2 | 0 | 17.0 [10.0, 24.0] | 4.0 [1.0, 8.0] | 2.0 [0.0, 5.0] |
| CR3 | 0 | 1.0 [0.0, 3.0] | 2.0 [0.0, 5.0] | 4.0 [1.0, 8.0] |
| CR4 | 9.1 | 0.0 [0.0, 0.0] | 9.0 [4.0, 15.0] | 4.0 [1.0, 8.0] |

Families by the floor rule (D-027: a task's threshold is 50% if its chance is 0, else min(50%, 2 x chance); a family passes
when the mean of its tasks' accuracies reaches the mean of their thresholds). Family accuracy % [CI] / threshold %:

| Family | Threshold | 4B | 8B (Q8_0) | 4B-2507 |
|---|---|---|---|---|
| S1 | 50.0 | 100.0 pass | 100.0 pass | 100.0 pass |
| S2 | 50.0 | 98.0 [96.0, 99.5] pass | 99.0 [97.5, 100.0] pass | 98.5 [96.5, 100.0] pass |
| S3 | 50.0 | 46.7 [41.3, 52.0] fail | 40.0 [35.0, 45.0] fail | 46.0 [41.0, 51.0] fail |
| S4 | 45.0 | 37.5 [32.5, 42.0] fail | 41.0 [36.0, 46.0] fail | 46.5 [42.5, 50.0] **pass** |
| BABILong (qa1-qa5) | 32.4 | 56.8 [52.8, 60.8] pass | 61.2 [57.2, 65.2] pass | 59.4 [55.6, 63.2] pass |
| BABILong-ext (qa6-qa10) | 50.0 | 60.2 [56.4, 64.0] pass | 60.4 [57.0, 63.8] pass | 66.6 [63.0, 70.2] pass |
| CR1 | 50.0 | 98.0 pass | 95.0 pass | 98.0 pass |
| CR2 | 50.0 | 17.0 fail | **4.0 fail** | 2.0 fail |
| CR3 | 50.0 | 1.0 fail | 2.0 fail | 4.0 fail |
| CR4 | 18.2 | 0.0 fail | 9.0 fail | 4.0 fail |

**Retained families.** 4B: S1, S2, BABILong, BABILong-ext, CR1. 8B: S1, S2, BABILong, BABILong-ext, CR1. 4B-2507: S1, S2, S4,
BABILong, BABILong-ext, CR1 (S4 by 1.5 points over its threshold, on point estimates as the rule reads them).

**G6 fails**: the 8B passes 5 families (at least 4 are needed), but CR2 is not among them. By section 6.6: continue with the
passing families; a code task's wording may be fixed once, on the train split only; a code family that still fails is
reported as a limit of the reader. No wording fix was made (D-066: the owner's call). The three readers fail CR2, CR3 and
CR4 alike, at 0-17%.

## 5. Native 8K references for ECL90

The reference of H7 (section 3) is a reader's native 8K accuracy on a retained family, with the floor max(30%, 2 x chance):

| Family | 4B | 8B (Q8_0) | 4B-2507 | ECL90 floor |
|---|---|---|---|---|
| S1 | 100.0 | 100.0 | 100.0 | 30.0 |
| S2 | 98.0 [96.0, 99.5] | 99.0 [97.5, 100.0] | 98.5 [96.5, 100.0] | 30.0 |
| S4 | - | - | 46.5 [42.5, 50.0] | 30.0 |
| BABILong | 56.8 [52.8, 60.8] | 61.2 [57.2, 65.2] | 59.4 [55.6, 63.2] | 32.4 |
| BABILong-ext | 60.2 [56.4, 64.0] | 60.4 [57.0, 63.8] | 66.6 [63.0, 70.2] | 73.3 |
| CR1 | 98.0 [95.0, 100.0] | 95.0 [90.0, 99.0] | 98.0 [95.0, 100.0] | 30.0 |

BABILong-ext's floor (73.3%, from qa6 and qa9 at chance 50%) is above every reader's 8K accuracy, so it has no ECL90, as in
Phase A (D-032). For comparison only: Phase A's Qwen3-1.7B (Hugging Face stack, bfloat16) scored S2 82.5 and BABILong 57.2 at
8K (`results/A3_floor/summary.json`); the engine difference measured on the 1.7B is S2 -0.2 and BABILong -0.7 points with the
BF16 file (D-063). The 8B is 16.5 points above the 1.7B on S2 and 4.0 on BABILong.

## 6. Native curves at 16K and 32K

Family accuracy % [CI], and the ratio to the reader's 8K reference:

| Reader | Family | 8K | 16K | 32K |
|---|---|---|---|---|
| 8B (Q8_0) | S2 | 99.0 [97.5, 100.0] | 97.0 [94.5, 99.0] (0.980) | 94.5 [91.5, 97.5] (0.955) |
| 8B (Q8_0) | BABILong | 61.2 [57.2, 65.2] | 58.4 [54.4, 62.4] (0.954) | 54.7 [50.5, 58.9] (0.894) |
| 8B (Q8_0) | CR1 | 95.0 [90.0, 99.0] | 85.0 [78.0, 92.0] (0.895) | 77.0 [69.0, 85.0] (0.811) |
| 4B-2507 | S2 | 98.5 [96.5, 100.0] | 97.5 [95.0, 99.5] (0.990) | 97.0 [94.5, 99.0] (0.985) |
| 4B-2507 | BABILong | 59.4 [55.6, 63.2] | 56.4 [52.4, 60.4] (0.949) | 53.3 [49.2, 57.3] (0.897) |
| 4B-2507 | CR1 | 98.0 [95.0, 100.0] | 96.0 [92.0, 99.0] (0.980) | 91.0 [85.0, 96.0] (0.929) |

Per task (8B / 4B-2507), 16K and 32K: S2 multi-key 97 / 95 and 95 / 96; S2 multi-value 97 / 100 and 94 / 98; qa1 80 / 74 and
68.7 / 67.7; qa2 50 / 42 and 46.5 / 34.3; qa3 29 / 26 and 31.3 / 28.3; qa4 61 / 64 and 56 / 61; qa5 72 / 76 and 71 / 75; CR1 85 /
96 and 77 / 91. At 32K, qa1-qa3 hold 99 examples (one prompt each runs past the window, the same rows for both readers).

Exploratory reading (decides nothing): both readers lose accuracy inside their windows. On BABILong the native run falls
below 90% of the 8K reference at 32K for both (0.894 and 0.897); on CR1 the 8B falls below it already at 16K (0.895), while
the 4B-2507 keeps 0.929 at 32K. On CR1 the 4B-2507, trained to 262,144 tokens, holds up better inside 32K than the 8B (91.0
[85.0, 96.0] against 77.0 [69.0, 85.0] at 32K); on BABILong the two lose alike. These are native curves, not ECL90 (H7's ECL90 is read on PCM's curve in D4).

## 7. Evidence-only ceilings (8B, tight oracle at 128K)

| Task | Tight oracle at 128K | Native 8K | Oracle prompt tokens, mean (max) |
|---|---|---|---|
| S2 multi-key | 100.0 [100.0, 100.0] | 98.0 [95.0, 100.0] | 462 (499) |
| S2 multi-value | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 1,630 (1,728) |
| BABILong qa1 | 90.0 [84.0, 95.0] | 86.0 [79.0, 92.0] | 2,406 (4,205) |
| BABILong qa2 | 47.0 [37.0, 57.0] | 54.0 [44.0, 64.0] | 6,245 (12,655) |
| BABILong qa3 | 29.0 [20.0, 38.0] | 29.0 [20.0, 38.0] | 17,299 (29,325) |
| BABILong qa4 | 63.0 [53.0, 72.0] | 57.0 [47.0, 67.0] | 936 (993) |
| BABILong qa5 | 79.0 [71.0, 87.0] | 80.0 [72.0, 87.0] | 7,081 (19,354) |
| CR1 | 95.0 [90.0, 99.0] | 95.0 [90.0, 99.0] | 507 (777) |
| CR2 | 10.0 [5.0, 16.0] | 4.0 [1.0, 8.0] | 1,204 (1,787) |
| CR3 | 17.0 [10.0, 24.0] | 2.0 [0.0, 5.0] | 1,440 (2,740) |
| CR4 | 5.0 [1.0, 10.0] | 9.0 [4.0, 15.0] | 4,567 (7,543) |

Families: S2 100.0 [100.0, 100.0] against 99.0 natively; BABILong 61.6 [57.8, 65.4] against 61.2 [57.2, 65.2].

Unlike Phase A's 1.7B (S2: 82.5 natively at 8K, 94.5-98.0 with the evidence alone at 8K-256K,
`results/PhaseA_review/summary.json`; Hugging Face engine, D-063), the 8B loses almost nothing to the
filler of an 8K document: its native 8K accuracy equals its evidence-only ceiling on S2, BABILong and CR1. BABILong's ceiling
is about 61%: what the 8B misses there it misses with only the facts in front of it. On BABILong the tight oracle keeps every
located fact sentence (D-037), so on qa3 and qa5 it is not a short prompt (up to 29,325 tokens).

## 8. Code-suite validity (Gate G7)

The 8B; no-context and tight oracle on the 100 test documents at 128K, native at 8K:

| Task | Chance | No-context | Limit (chance + 5) | Tight oracle 128K | Native 8K | Limit (native - 5) | Both hold |
|---|---|---|---|---|---|---|---|
| CR1 | 0 | 0.0 [0.0, 0.0] | 5.0 | 95.0 [90.0, 99.0] | 95.0 | 90.0 | yes |
| CR2 | 0 | 0.0 [0.0, 0.0] | 5.0 | 10.0 [5.0, 16.0] | 4.0 | -1.0 | yes |
| CR3 | 0 | 0.0 [0.0, 0.0] | 5.0 | 17.0 [10.0, 24.0] | 2.0 | -3.0 | yes |
| CR4 | 9.1 | 0.0 [0.0, 0.0] | 14.1 | 5.0 [1.0, 10.0] | 9.0 | 4.0 | yes |

**G7 passes by its rule.** The injected names and values are out of reach of memory: no answer was right without the
document. **Caveat:** the second condition was meant to show that the evidence is enough to answer. That holds on CR1 only.
On CR2-CR4 the condition holds because the native 8K accuracy it is compared with is near zero: with nothing but the evidence
in front of it, the 8B answers 10% of CR2, 17% of CR3 and 5% of CR4 (below CR4's chance of 9.1%). So these three tasks, as
worded, measure the reader's reading and arithmetic, not whether paging finds the code.

## 9. Typical errors on the CR tasks

Counts of 100 (`cr_errors` in the summary; categories defined in `d3_summary.classify_cr`):

**CR1 (lookup of an injected default).** The 8B errs on 5 of 100 at 8K; 4 of them give the repository's *original* default
(for example `False` where the file now says `89190`): the reader answers from memory of the library rather than from the
document. Same at 128K with the tight oracle (4 of 5). 4B: 2 of 2 errors; 4B-2507: 1 of 2.

**CR2 (chain of k = 2-4 functions, each returning the next one plus a constant).**

| Answer | 8B 8K | 8B oracle 128K | 4B 8K | 4B-2507 8K |
|---|---|---|---|---|
| correct | 4 | 10 | 17 | 2 |
| the asked function's own `+ c` constant | 48 | 41 | 46 | 78 |
| the last function's constant (no step added) | 25 | 13 | 11 | 7 |
| the last constant plus some of the steps | 2 | 1 | 7 | 0 |
| a later function's value | 0 | 1 | 0 | 0 |
| a deeper function's `+ c` constant | 0 | 0 | 1 | 0 |
| another integer within 100 of the answer | 5 | 3 | 1 | 0 |
| another integer | 16 | 30 | 17 | 10 |
| no integer | 0 | 1 | 0 | 3 |

The readers do not compute the chain. Half of the 8B's answers are the constant written in the asked function itself
(`return next_fn() + 59` answered "59"); a quarter are the deepest function's constant, i.e. they find the end of the chain
but add nothing. With the evidence alone the 8B improves only to 10%.

**CR3 (the 2-4 functions that call an injected helper).** The 8B names some callers in most answers but adds other functions:
mean recall 0.44, precision 0.22 at 8K; 64 answers hold some callers plus other names, 22 none of the callers, 11 every caller
plus others. With the tight oracle: recall 0.73, precision 0.69, 17 exact. 36 of the 8B's 8K answers reached the 96-token
budget, and 35 of those had already named a function that is not a caller, so the budget cost at most one point.

**CR4 (how many functions carry a marker, n = 5-15).** The readers do not count: the 8B answers 14 in 53 of 100 cases and 5 in
31; the 4B answers 3 in 66 and the 4B-2507 3 in 63. With the tight oracle the 8B's answers cluster on 5 (34), 14 (33) and 4 (21).

## 10. Checks

- **Throughput (rule 5.5.4)**, median prompt tokens/s over the answered rows with prompts of at least 4,096 tokens, against
  D0's reference at 8,192 tokens: 8B Q8_0 4,205 (D0 4,290); BF16 3,313 (1.30x slower); Q6_K 3,782; Q4_K_M 4,082; UD-Q4_K_XL
  4,071; IQ4_XS 4,396; 4B 6,522 (D0 6,640); 4B-2507 6,517 (D0 6,766); 8B at 16K-32K prompts 3,620; 4B-2507 5,229. No method
  is more than 1.31x slower: no CPU fallback.
- **Context check** (exploratory): the 8B with a 32,768-token server context gives the same answer as with 16,384 on 40 of 40
  prompts (S2 multi-key 20 of 20, qa1 20 of 20). The 8K references (16,384 context) and the 16K/32K curves (32,768) are
  comparable on this account.
- **Answers at the budget** above 10% of a cell (flagged, D-060): 8B CR3 8K 36%; 4B S3 4 hops 15%, CR3 27%; 4B-2507 S3 3 hops
  17%, S3 4 hops 22%, CR2 30%, CR3 38%, BABILong qa2 at 32K 16%; 8B no-context CR3 27%. The 4B-2507 explains before it answers
  ("To determine what integer the function ... returns"), so its CR2 and S3 scores may be understated by the budget. Budgets
  were set before any row and are not changed after seeing answers. All other cells: at most 9%.
- **Skipped**: 6 rows (BABILong 32K, one prompt each in qa1, qa2, qa3 for the 8B and the 4B-2507, 33,115-33,312 tokens).
- **Failed**: none in the rows used. One E17 BF16 P-T row failed in the stage-1 pilot (llama-server connection reset); the
  full run answered it again (`--retry-failed`, D-065 item 5); `runs.jsonl` keeps both rows and the summary reads the last.
- **Peak device memory** (llama-server and the Python process together, from the pilots' projection files): stage 2
  6.95-8.80 GiB; 4B and 4B-2507 at 8K 7.16 GiB; 8B at 32K 12.97 GiB; 4B-2507 at 32K 9.43 GiB; 128K oracle cells 12.98 GiB.
  The record of the stage-1 pilot (BF16 with the embedder) was overwritten by a later invocation whose pilot ran nothing; the
  run script now also appends every projection to `projections.jsonl`. That pilot put the BF16 server beside the first
  embedding of the 128K code documents close to the card's 24 GiB, which is why stage 1 ran Q8_0 first (configuration
  comment, `b4938ba`).
- **Not used**: the pilot rows of CR2 at 16K and 32K (5 per cell, both readers), written before G6 removed CR2 from the curves.

## 11. What this means for the hypotheses

- **Weights (G5).** Q8_0 reproduces BF16 on the 8B (-0.1 [-0.5, +0.3] points, 98.3% identical): every Phase D number on the
  8B holds for its BF16 weights to within that interval. A Q4_K_M 8B (5.0 GB) is within +0.2 [-0.9, +1.3] of BF16 at 8K.
- **H7 (extension on the 8B).** Read on retained families only (D-067): S1, S2, BABILong and CR1. The weak form needs a code
  family, which can only be CR1. The 8B's references are high (S2 99.0, BABILong 61.2, CR1 95.0) and its native curve already
  falls below 90% of the reference at 32K on BABILong and at 16K on CR1, so PCM has a reference to hold that the native reader
  does not hold inside its own window.
- **Core set (section 6.3).** It names CR2 unconditionally and S3 3-hop "where retained". No reader retains CR2 or S3. Whether
  D4's pooled tests (H8, H11c) keep CR2 in the core set is open for the owner (section 13).
- **H13 (code graph, on CR2 at 128K and 256K).** P-T scores 0% on CR2 at 128K, and the 8B reaches only 10% with the evidence
  alone. A graph that finds every definition of the chain cannot raise accuracy past what the reader computes from them, so
  H13 as worded is close to untestable on this reader unless CR2's wording changes.
- **H5 (aggregation on S4 and CR4, for readers that pass their floor).** CR4 passes for no reader and S4 only for the 4B-2507
  (46.5 against 45.0): on the 8B, H5 has no task; on the 4B-2507, S4 only.
- **H9, H10 (4B against 4B-2507).** Both retain S1, S2, BABILong, BABILong-ext and CR1; their 8K references differ by
  little (BABILong 56.8 and 59.4, S2 98.0 and 98.5, CR1 98.0 and 98.0).
- **H11 (budget = effective window; exploratory here).** The native curves point the same way as Phase A: accuracy falls
  with prompt length inside the window. The 8B loses 4.6% of its BABILong reference by 16K and 10.6% by 32K; D4 measures
  L_eff with FR-PCM.
- Beside the gates, for D4: P-T at 128K on the 8B scores 77% on qa1 and 9% on qa2 (native 8K: 86% and 54%), and 95% and
  100% on S2. qa2's loss at 128K is the selection problem of Phase A (F3) on a stronger reader.

## 12. What is uncertain

- **N = 100 per cell.** Cell intervals are 10-20 points wide on mid-range tasks; only pooled differences are read for
  G5 and stage 2. Single-cell differences between formats of up to 6 points are within that noise.
- **The BF16 reference** is a published conversion (bartowski), not Qwen's own file; its sha256 is recorded. Its header says
  context_length 32,768 where Qwen's Q8_0 says 40,960; without YaRN this changes no computation.
- **CR2-CR4 measure the reader, not paging.** With the evidence alone the 8B scores 10%, 17% and 5%. The prompts ask for "the
  number only" or "the function names only", with thinking off, which leaves no room to work through a chain or a count;
  whether one wording fix (train split only) would raise them is untested.
- **CR1 competes with memory.** The injected default replaces a real one; 4 of the 8B's 5 errors return the original. The
  no-context control (0%) does not measure this pull, which is likely stronger for well-known repositories.
- **G7's second condition is weak on CR2-CR4**, as section 8 explains; G7 passes by its rule, not because the evidence
  suffices there.
- **The 4B-2507's verbosity** meets the budgets on CR2 (30% at the budget), CR3 (38%), S3 (17-22%) and BABILong qa2 at 32K
  (16%); its scores there may be understated. CR3's cut answers were wrong before the cut (35 of 38).
- **Engine.** Every number is llama.cpp's (G4 failed, accepted under D-063). Where this report sets the 8B beside Phase A's
  1.7B (section 5), the 1.7B's engine difference is stated.
- **The stage-1 pilot's memory and throughput record** was overwritten (section 10). Throughput is recomputed from the rows;
  the BF16 stage's peak device memory is in the pilot's log only and is not quoted here.

## 13. Decisions for the owner

1. **CR2 after G6** (section 6.6): either one wording fix of CR2 (and, if wanted, CR3 and CR4), tuned on the train split
   only, then their floors measured again; or CR2-CR4 reported as a limit of these readers. H13 depends on this choice.
2. **D4's core set**: keep CR2 in the pooled core-set tests as section 6.3 lists it, or drop it as a non-retained family
   (G6's "continue with the passing families"). Either reading should be written down before D4's rows.
3. **Formats**: Q8_0 stays the 8B's format (G5 passed). Q4_K_M is the consumer-hardware variant.

## 14. Deviations

D-065 (D3's cells, methods, answer budgets, pairing, gate readings; amended before any row with the load mode), D-066 (the
owner's decision after G6: the curves on retained families only, the validity cells in full), D-067 (correction of D-066's
stated effect on H7).

## Files added or changed

Added: `configs/d3_readers.yaml`, `scripts/run_d3.py`, `scripts/d3_summary.py`, `tests/test_d3.py`. Changed:
`pcm/eval/runner.py` (methods `no_context` and `oracle_code`), `pcm/readers/__init__.py` (weight variants resolve to their
base reader; optional `load_mode`), `pcm/readers/server.py` (`-lm` when a load mode is set), `configs/readers.yaml` (`base`
of each 8B weight variant). Phase A and D0-D2 method hashes are unchanged (tested). Tests: `tests/test_d3.py` 15 pass; the
CPU suite passed before the first D3 row (197 pass, 28 GPU tests skipped).
