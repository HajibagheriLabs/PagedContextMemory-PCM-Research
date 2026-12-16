# D4 | How far does a 32K reader reach with selected pages?

**Qwen3-8B Q8_0, one RTX 3090, seed 0.** At one million tokens the fixed budget recovers every single needle and scores 96% on look-alikes. The same reader answers only 6% of two-function code questions. At 256K, forcing the evidence into the same budget lifts that code score from 14.3% to 92.0%. The two code tasks point to different problems. CR2 needs better selection. On CR1 the reader often has the evidence and still returns the wrong constant.

**H7 fails** in both forms at 256K and 1M. **H11(c) passes** on the registered pool. Adaptive selection saves 70.3% of prompt tokens at a measured accuracy cost of 1.44 points. That trade is much worse on the main BABILong set.

## 1. What was measured

E19 separates selection from reading at 128K. E20 measures extension from 16K through 1M. The reader uses llama.cpp b11681, f16 KV, greedy decoding, one slot and no prompt caching. The native window is 32,768. P-T ranks units with BM25 and embeddings, fills pages and restores document order. Selection runs even inside the native window. Text uses nominal 512-token pages. Code pages stay within files and pay for headers. FR forces gold units and their neighbours in first, then fills from the ranking. M3t reads those gold neighbourhoods alone. Both are diagnostics. M0 keeps the tail that fits. N0 reads the full document where it fits.

Rules and provenance are in [D-065 to D-070](../DEVIATIONS.md), [D3](D3_readers.md) and the [D4 configuration](../configs/d4_extension_8b.yaml). The owner continued after G6. The retained-family scope matters for interpreting H7.

## 2. Coverage and retries

| Stage | Cells | Requested observations |
|---|---:|---:|
| E19 screen | 135 | 6,750 |
| Train calibration | 54 | 1,620 |
| E19 adaptive | 9 | 450 |
| E20 including external code | 241 | 27,260 |

The [audit](../results/D4_extension_8b/audit.json) checks the requested count and final status of each cell by method hash, task, length and split. These counts overlap. E20 reuses E19 rows and the oracle uses earlier experiments. The three append-only logs retain 8,123, 1,740 and 23,885 attempts respectively (decomposition, tuning and grid, including pilots). Three server failures in decomposition and five in the grid were followed by successful retries. Every final ID is successful. None of the D4 rows in the summary carries a dirty flag.

## 3. Code validity and sample sizes

The train-only wording check (D-068, D-070) changed CR2 from 0% to 96% on train. Both alternatives tied and a2 won by order. Its test scores were 100% native at 8K, 0% without context and 100% with the tight oracle at 128K. CR3 and CR4 had no improvement and remain limits. The [wording table](../results/D4_extension_8b/tables.md) retains the superseded short-answer runs.

E20 uses 100 examples per task, 300 at 256K for S1, both S2 tasks, CR1 and CR2, and 50 at 512K and 1M. BABILong-ext (qa6-10) stops at 256K. Native qa1-3 at 32K each have one D3 skip (99 scored). Family means weight tasks equally. Intervals use 10,000 cluster bootstrap resamples with seed 0. Questions on one code document stay together. See [task scores, denominators and 95% intervals](../results/D4_extension_8b/measurements.md).

## 4. Choosing the fixed budget

E19 uses the first 50 examples per core task at 128K. The nine tasks are both S2 variants, BABILong qa1-5, CR1 and CR2 a2. The highest mean wins, with ties going to the smaller budget. The 128-token page checks at 4K and 8K have no vote.

| Budget | 2,048 | 4,096 | 8,192 | 16,384 | 24,576 |
|---|---:|---:|---:|---:|---:|
| Fixed accuracy (%) | 53.33 | 58.22 | 60.67 | **61.78** | 59.56 |

B* is 16,384. The full E20 128K point reuses the selection half. On examples 50-99 alone the mean is **58.22%**. This split isolates selection overlap at this length only.

| Held-out task | Accuracy (%) [95% CI] |
|---|---:|
| S2 multi-key | 90 [82, 98] |
| S2 multi-value | 96 [90, 100] |
| qa1 | 76 [64, 88] |
| qa2 | 18 [8, 30] |
| qa3 | 20 [10, 32] |
| qa4 | 46 [32, 60] |
| qa5 | 74 [62, 86] |
| CR1 | 76 [64, 88] |
| CR2 a2 | 28 [16, 40] |

## 5. What the budget buys

For each family the effective window is the largest grid budget at which FR retains at least 90% of M3t at that and every smaller grid point. The core window is 16,384. Selection loss is FR minus P-T. Distraction loss is M3t minus FR. The gaps are paired percentage points. Text P-T counts nominal pages while FR counts tokens, so a small fill difference also enters selection loss.

![Selection and distraction by budget with effective windows marked](../results/D4_extension_8b/figures/decomposition.png)

| At B* | Effective window | P-T % | FR % | M3t % | Selection [95% CI] | Distraction [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| S2 | 24,576 | 93 | 93 | 100 | 0 [-4, 4] | 7 [2, 12] |
| BABILong | 16,384 | 54 | 59.2 | 64.4 | 5.2 [-0.8, 11.2] | 5.2 [0, 10.4] |
| CR1 | 2,048 | 74 | 80 | 96 | 6 [0, 14] | 16 [6, 26] |
| CR2 | 24,576 | 26 | 92 | 100 | 66 [52, 78] | 8 [2, 16] |
| Core | 16,384 | 61.8 | 72.7 | 79.8 | 10.9 [6.7, 15.0] | 7.1 [3.6, 10.5] |

## 6. Adaptive calibration

P-A reranks 64 units and fills from 2,048 to 16,384 tokens. The train pool has 30 examples per core task, synthetic and code at 128K (seed 1000), BABILong at 64K. Fixed accuracy was 64.81%. No candidate came within one point. The fallback selected the most accurate threshold, -4, at 61.11% and 4,416 prompt tokens. P-A scored 56.89% on E19's screen. Both [fixed](../configs/pcm_text_8b.yaml) and [adaptive](../configs/pcm_adaptive_8b.yaml) settings are copies of the pre-E20 files.

## 7. Accuracy against length

Percent correct, with dashes for unavailable cells. M3t is the evidence diagnostic. N0 at 8K supplies every reference.

### S1

| method | 8k | 16k | 32k | 64k | 128k | 256k | 512k | 1M |
|---|---|---|---|---|---|---|---|---|
| N0 | 100.0 | - | - | - | - | - | - | - |
| P-T | - | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| P-A | - | - | - | - | 100.0 | 100.0 | - | 100.0 |
| FR | - | - | - | - | 100.0 | 100.0 | - | - |
| M3t | - | - | - | - | 100.0 | 100.0 | - | - |
| M0 | - | - | - | - | 25.0 | 10.7 | - | - |

### S2

| method | 8k | 16k | 32k | 64k | 128k | 256k | 512k | 1M |
|---|---|---|---|---|---|---|---|---|
| N0 | 99.0 | 97.0 | 94.5 | - | - | - | - | - |
| P-T | - | 97.0 | 96.5 | 94.0 | 93.0 | 95.3 | 97.0 | 96.0 |
| P-A | - | - | - | - | 99.0 | 98.7 | - | 100.0 |
| FR | - | - | - | - | 94.0 | 94.8 | - | - |
| M3t | - | - | - | - | 100.0 | 100.0 | - | - |
| M0 | - | - | - | - | 12.5 | 6.0 | - | - |

### BABILong

| method | 8k | 16k | 32k | 64k | 128k | 256k | 512k | 1M |
|---|---|---|---|---|---|---|---|---|
| N0 | 61.2 | 58.4 | 54.7 | - | - | - | - | - |
| P-T | - | 58.4 | 56.4 | 55.0 | 50.4 | 50.0 | 49.6 | 44.4 |
| P-A | - | - | - | - | 43.4 | 41.8 | - | 39.6 |
| FR | - | - | - | - | 55.6 | 58.2 | - | - |
| M3t | - | - | - | - | 61.6 | 62.8 | - | - |
| M0 | - | - | - | - | 41.4 | 31.4 | - | - |

### BABILong-ext

| method | 8k | 16k | 32k | 64k | 128k | 256k | 512k | 1M |
|---|---|---|---|---|---|---|---|---|
| N0 | 60.4 | - | - | - | - | - | - | - |
| P-T | - | 49.8 | 53.8 | 53.6 | 53.2 | 52.6 | - | - |
| P-A | - | - | - | - | 60.6 | 60.2 | - | - |
| FR | - | - | - | - | 51.0 | 50.0 | - | - |
| M3t | - | - | - | - | 59.4 | 60.0 | - | - |
| M0 | - | - | - | - | 39.2 | 36.0 | - | - |

### CR1

| method | 8k | 16k | 32k | 64k | 128k | 256k | 512k | 1M |
|---|---|---|---|---|---|---|---|---|
| N0 | 95.0 | 85.0 | 77.0 | - | - | - | - | - |
| P-T | - | 85.0 | 81.0 | 81.0 | 75.0 | 78.0 | 74.0 | 76.0 |
| P-A | - | - | - | - | 78.0 | 79.7 | - | 76.0 |
| FR | - | - | - | - | 79.0 | 79.0 | - | - |
| M3t | - | - | - | - | 95.0 | 97.3 | - | - |
| M0 | - | - | - | - | 21.0 | 8.0 | - | - |

### CR2

| method | 8k | 16k | 32k | 64k | 128k | 256k | 512k | 1M |
|---|---|---|---|---|---|---|---|---|
| N0 | 100.0 | - | - | - | - | - | - | - |
| P-T | - | 98.0 | 70.0 | 50.0 | 27.0 | 14.3 | 8.0 | 6.0 |
| P-A | - | - | - | - | 21.0 | 16.0 | - | 8.0 |
| FR | - | - | - | - | 94.0 | 92.0 | - | - |
| M3t | - | - | - | - | 100.0 | 98.7 | - | - |
| M0 | - | - | - | - | 2.0 | 0.3 | - | - |

## 8. H7 and the first crossing

| Family | N0 8K % | 90% target | Floor % | ECL90 | First failure |
|---|---:|---:|---:|---|---|
| S1 | 100 | 90 | 30 | 1M | None observed |
| S2 | 99 | 89.1 | 30 | 1M | None observed |
| BABILong | 61.2 | 55.08 | 32.4 | 32K | 55.0 at 64K |
| BABILong-ext | 60.4 | 54.36 | 73.3 | Undefined | Reference below floor |
| CR1 | 95 | 85.5 | 30 | 8K | 85 at 16K |
| CR2 | 100 | 90 | 30 | 16K | 70 at 32K |

Each successive point must retain 90% of N0 at 8K and clear the floor. Later recovery cannot undo a crossing. BABILong misses by only 0.08 point at 64K and falls further at 128K. CR1 also misses early by a narrow margin. These are point-estimate decisions. Only S1 and S2 reach either target. The strong form requires all five eligible families. The weak form needs at least three including BABILong and a code family. Both fail twice. Dense YaRN belongs to D5.

## 9. H11(c) passes with a measurable loss

Across 3,050 matched core questions in 2,600 clusters at 128K, 256K and 1M, P-A minus P-T is **-1.44 points** (95% CI **[-2.73, -0.20]**). The lower bound exceeds -3. Mean prompt length falls from 16,525 to 4,904 tokens (ratio 0.297, below 0.75). The interval excludes zero. Each pair counts once, so large 256K cells weigh more. At 256K S2 gains 3.4 points on rounded scores while qa1-5 loses 8.2. The pooled result cannot guarantee a small loss on each task.

## 10. External code

LongCodeQA has 100, 76, 92, 65, 47 and 50 scored questions in increasing bucket order, with intervals clustered by repository. Each InfiniteBench task uses 100 spread over its file. The buckets contain different questions. The 512K difference remains uncertain and Code.Run stays near zero.

| task length | P-T | M0 | P-T - M0 [CI] |
|---|---|---|---|
| lcb:longcodeqa 32K | 62.0 | 62.0 | 0.0 [-2.0, 3.6] |
| lcb:longcodeqa 64K | 65.8 | 46.1 | 19.7 [8.6, 28.2] |
| lcb:longcodeqa 128K | 69.6 | 39.1 | 30.4 [19.3, 44.4] |
| lcb:longcodeqa 256K | 52.3 | 27.7 | 24.6 [8.1, 37.6] |
| lcb:longcodeqa 512K | 59.6 | 29.8 | 29.8 [-3.3, 45.0] |
| lcb:longcodeqa 1M | 82.0 | 50.0 | 32.0 [12.5, 51.7] |
| infbench:code_debug full | 33.0 | 28.0 | 5.0 [-2.0, 12.0] |
| infbench:code_run full | 2.0 | 0.0 | 2.0 [0.0, 5.0] |

## 11. Cost and memory

Mean over tasks, with the mean over successful questions within each task. TFLOP = 10^12 operations.

| Method and length | Prompt | Generated | Seconds | Reader TFLOP | Index tokens | Index TFLOP | Total TFLOP |
|---|---:|---:|---:|---:|---:|---:|---:|
| FR 128k | 16394 | 34.0 | 4.57 | 348.7 | 117633 | 140.2 | 488.9 |
| FR 256k | 16400 | 34.3 | 4.74 | 348.9 | 235668 | 280.8 | 629.7 |
| M0 128k | 32666 | 17.8 | 11.68 | 850.5 | 0 | 0.0 | 850.5 |
| M0 256k | 32666 | 14.3 | 11.60 | 850.3 | 0 | 0.0 | 850.3 |
| M3t 128k | 3549 | 32.8 | 1.39 | 69.5 | 0 | 0.0 | 69.5 |
| M3t 256k | 3614 | 33.3 | 1.70 | 71.1 | 0 | 0.0 | 71.1 |
| N0 16k | 15780 | 9.3 | 4.47 | 332.3 | 0 | 0.0 | 332.3 |
| N0 32k | 31559 | 9.7 | 11.07 | 811.4 | 0 | 0.0 | 811.4 |
| N0 8k | 7836 | 33.9 | 2.32 | 147.3 | 0 | 0.0 | 147.3 |
| P-A 128k | 3671 | 38.1 | 1.96 | 67.0 | 117633 | 140.2 | 207.2 |
| P-A 1M | 5475 | 56.6 | 5.32 | 104.6 | 904768 | 1078.1 | 1182.7 |
| P-A 256k | 4035 | 37.8 | 2.06 | 74.3 | 235668 | 280.8 | 355.1 |
| P-T 128k | 16599 | 37.3 | 5.21 | 354.1 | 117633 | 140.2 | 494.3 |
| P-T 16k | 15727 | 34.8 | 5.43 | 331.7 | 14465 | 17.2 | 348.9 |
| P-T 1M | 16577 | 54.9 | 31.39 | 354.0 | 904768 | 1078.1 | 1432.1 |
| P-T 256k | 16607 | 37.4 | 5.77 | 354.4 | 235668 | 280.8 | 635.2 |
| P-T 32k | 16514 | 34.1 | 5.21 | 351.8 | 29152 | 34.7 | 386.6 |
| P-T 512k | 16581 | 57.3 | 18.67 | 354.2 | 458006 | 545.7 | 899.9 |
| P-T 64k | 16574 | 35.9 | 5.31 | 353.5 | 58652 | 69.9 | 423.3 |

Reader work uses the forward cost at each prompt plus generated length, averaged within task then across tasks. Index work charges one embedding pass per document, shared by CR1 and CR2 on the same document, once per method and length. Total here is reader plus embedding only. Reranking, sparse search and host work are outside this FLOP model. The [measurements](../results/D4_extension_8b/measurements.md) supersede the prompt-only approximation in the summary tables for accounting. Seconds use the recorded larger of total and preparation time. Cache reuse and run order can affect them, especially at 1M. The substantial 1M index cost is paid once when a document serves many queries. These task means use a different weighting and task set from H11(c).

Peak device use recorded in server pilots was 17.40 GiB for decomposition, 19.98 for tuning and 19.68 for the grid. Python peaks across the logs were 3.60, 5.14 and 5.48 GiB respectively. The device reading includes other allocations. It cannot isolate the server process or establish a full-run peak.

## 12. Diagnosing errors

At 256K a missing item takes precedence. With evidence kept, a correct tight oracle indicates distraction and an incorrect one indicates reading difficulty. For qa1 and qa2 the story replay identifies support when it reproduces the target. Elsewhere in BABILong counting every fact makes missing evidence an upper bound. At 1M there was no oracle split. These labels describe comparisons, with no claim of a unique mechanism.

| Family | 256K missed | Distraction | Reading | 1M missed | 1M kept |
|---|---:|---:|---:|---:|---:|
| S1 | 0 | 0 | 0 | 0 | 0 |
| S2 | 0 | 28 | 0 | 0 | 4 |
| BABILong | 189 | 22 | 39 | 115 | 24 |
| BABILong-ext | 227 | 5 | 5 | - | - |
| CR1 | 9 | 51 | 6 | 2 | 10 |
| CR2 | 255 | 2 | 0 | 47 | 0 |

## 13. Ten 256K failures

D-069 cycles through causes and families in fixed order, taking the earliest remaining index. Answers below are shortened. Full questions and outputs are in [summary.json](../results/D4_extension_8b/summary.json) under `failures.ten`.

| Example ID | Cause | Evidence and answer |
|---|---|---|
| babilong-qa1-256k-008 | Missed page | Supporting page ranked 39. Mary was in the kitchen. The answer named Rodman. |
| babilong-qa6-256k-010 | Missed page | A quarter of the facts kept. Predicted no for yes. |
| code-CR1-256k-s0-0034 | Missed page | No evidence kept. Returned 1e-6 for 7539992. |
| code-CR2@a2-256k-s0-0002 | Missed page | Half the evidence kept. The answer used zero and returned 90 for 4383. |
| S2_multikey-256k-s0-0004 | Distraction | Full recall. Chose 4052643 for 1100208. |
| babilong-qa1-256k-003 | Distraction | Supporting page ranked 10 and was kept. John was in the kitchen. The answer named the garden. |
| babilong-qa6-256k-049 | Distraction | Full recall. Predicted no for yes. |
| code-CR1-256k-s0-0004 | Distraction | Full recall. Returned 4 for 80908. |
| code-CR2@a2-256k-s0-0088 | Distraction | Full recall. Computed 1199 + 99 and returned 1298 for 1350. |
| babilong-qa1-256k-006 | Reading | Supporting page ranked 4. Both prompts failed. Mary was in the garden and P-T said bathroom. |

## 14. Interpretation and reproduction

The two code tasks separate cleanly at 256K. CR2 loses 77.7 points between forced and ordinary selection. A graph that finds dependencies has scope to help here. CR1 gains only one point from forcing recall, but the tight oracle reaches 97.3%. Adding more pages could expose more distractors. Neither observation tests the graph itself. This is one reader, one data seed and a selected budget. The results leave the other reader sizes and dense comparisons open.

Run the following from the repository root with the project interpreter and local data. The first command checks the derived files and native reference handling. The other two rebuild the tables and figure from existing logs without inference.

~~~text
python -m pytest tests/test_d4.py -q
python scripts/d4_summary.py
python scripts/d4_audit.py
~~~
