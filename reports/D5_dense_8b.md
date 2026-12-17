# D5 | Dense extension and KV precision on Qwen3-8B

**H8 fails the token requirement.** On 720 paired questions, PCM-T answered 467 correctly and dense YaRN (M1) answered 409. The accuracy difference was **+8.1 percentage points** (paired 95% CI **+4.1 to +12.0**). Dense used **5.769×** as many logical prompt tokens. H8 required at least **10×** as well as a lower accuracy bound above −5 points. Only the accuracy condition passed.

The main exception to PCM-T’s accuracy advantage was CR2, which asks the reader to follow a link between functions. At 128K, dense answered 19 of 40 correctly and PCM-T answered 8. On all eight questions where PCM-T selected every annotated evidence item, it got the answer right.

[Registered decision D-071](../DEVIATIONS.md) · [Measured comparisons](../results/E21_dense_8b/summary.json) · [Independent checks and costs](../results/E21_dense_8b/diagnostics.json) · [Full audit](../results/E21_dense_8b/audit_full.json)

## Paired accuracy and prompt length

Both methods used the same Qwen3-8B Q8_0 reader in llama.cpp b11681, greedy decoding and seed 0. PCM-T (P-T in the logs) selects 512-token pages with the [D4](D4_extension_8b.md) budget of 16,384 tokens. M1 reads the full document with YaRN, matching f16 keys and values at 64K and q8_0 at 128K. G4 failed and the engine was accepted under D-063. G5 passed. All contrasts here stay within the same engine.

Each of nine tasks contributes the first 40 matched questions at each length. S2 includes multi-key and multi-value retrieval. BABILong includes qa1–5. CR1 asks for a constant and CR2 uses the revised a2 wording. Each question counts once, so BABILong contributes five ninths of the pooled score. Differences are PCM-T minus M1, in percentage points. The intervals use 10,000 paired bootstrap draws with seed 0, keeping CR1 and CR2 for the same document together within length (640 clusters). Only the pooled row decides H8. Subgroup intervals are descriptive and unadjusted for multiplicity.

| Panel | Pairs | PCM-T % | Dense % | Δ pp [95% CI] | M1 / PCM-T |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Pooled** | 720 | 64.9 | 56.8 | +8.1 [4.1, 12.0] | 5.769× |
| 64K | 360 | 68.6 | 61.7 | +6.9 [1.9, 12.1] | 3.848× |
| 128K | 360 | 61.1 | 51.9 | +9.2 [3.1, 15.1] | 7.690× |
| S2 | 160 | 93.1 | 84.4 | +8.8 [2.5, 15.6] | 5.937× |
| BABILong | 400 | 55.5 | 45.0 | +10.5 [5.0, 16.0] | 5.603× |
| CR1 | 80 | 83.8 | 58.8 | +25.0 [13.8, 36.3] | 6.035× |
| CR2 | 80 | 36.3 | 58.8 | -22.5 [-35.0, -10.0] | 6.018× |

![Paired differences favor PCM-T on CR1 and dense YaRN on CR2 at both lengths](../results/E21_dense_8b/paired.png)

| Panel | Pairs | PCM-T % | Dense % | Δ pp [95% CI] | M1 / PCM-T |
| --- | ---: | ---: | ---: | ---: | ---: |
| S2 64K | 80 | 93.8 | 90.0 | +3.8 [-3.8, 11.3] | 3.962× |
| S2 128K | 80 | 92.5 | 78.8 | +13.8 [3.8, 23.8] | 7.909× |
| BABILong 64K | 200 | 58.0 | 47.5 | +10.5 [3.5, 17.5] | 3.737× |
| BABILong 128K | 200 | 53.0 | 42.5 | +10.5 [2.0, 19.0] | 7.467× |
| CR1 64K | 40 | 87.5 | 67.5 | +20.0 [5.0, 35.0] | 4.022× |
| CR1 128K | 40 | 80.0 | 50.0 | +30.0 [12.5, 47.5] | 8.052× |
| CR2 64K | 40 | 52.5 | 70.0 | -17.5 [-35.0, 0.0] | 4.010× |
| CR2 128K | 40 | 20.0 | 47.5 | -27.5 [-42.5, -12.5] | 8.031× |

PCM-T alone was right on 136 pairs and dense alone on 78. BABILong accounts for 42 of the 58 net gains. The code results nearly cancel in aggregate, with 20 net gains on CR1 and 18 net losses on CR2. All 360 primary 128K pairs overlap E19 budget selection. These intervals condition on the chosen budget and do not account for selection. The 64K estimate is useful separately. The 128K code group also used **YaRN factor 4.1**, beyond the vendor-validated range of 4.0.

### Where CR2 loses accuracy

This exploratory split groups the same pairs by whether PCM-T kept each annotated evidence span in full. At 64K, PCM-T scored 21/22 with complete evidence and 0/18 otherwise. Dense scored 17/22 and 11/18 on those same groups. At 128K the corresponding counts were 8/8 and 0/32 for PCM-T, 7/8 and 12/32 for dense. The high rate of incomplete selection makes linked-page retrieval a concrete target for improvement. The split is observational and cannot establish what forcing those pages into the prompt would have changed.

## How far does accuracy hold?

ECL90 is the last consecutive grid length with at least 90% of native 8K accuracy and accuracy above the absolute floor. The ratio threshold is higher for all four families. Percentages below use [D4 native references and PCM-T curves](../results/D4_extension_8b/summary.json) and the E21 dense cells. D4 uses its full sample sizes, so these curves differ from the matched 40-question subsets above.

| Family | 90% threshold | Native 8K | 16K | 32K | M1 64K | M1 128K | Dense ECL90 | PCM-T ECL90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S2 | 89.10 | 99.00 | 97.00 | 94.50 | 90.00 | 78.75 | 64K | 1M |
| BABILong | 55.08 | 61.20 | 58.40 | 54.69 | 47.50 | 42.50 | 16K | 32K |
| CR1 | 85.50 | 95.00 | 85.00 | 77.00 | 67.50 | 50.00 | 8K | 8K |
| CR2 | 90.00 | 100.00 | — | — | 70.00 | 47.50 | 8K* | 16K |

\* CR2 a2 has no native 16K or 32K measurements. The [common first-gap rule](../pcm/eval/metrics.py) certifies only 8K. This is a coverage limit, not a measured failure at 16K. Neither the old wording nor selected-page results fill the gap. BABILong falls just below threshold at 32K and CR1 at 16K. Later scores cannot undo an earlier crossing. Dense evaluation ends at 128K.

## What the KV controls tell us

Each row pairs 40 identical prompts with unchanged weights, capacity and YaRN factor. Differences here are **lower precision minus higher precision**. At 64K the comparison is q8_0 minus f16. At 128K it is q4_0 minus q8_0. Gains and losses count changes in correctness. The last column counts changed answer strings.

| Length and task | Higher % | Lower % | Δ pp [95% CI] | Gains / losses | Answers changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64K S2 multi-value | 87.5 | 87.5 | 0.0 [0.0, 0.0] | 0 / 0 | 1 |
| 64K qa1 | 55.0 | 57.5 | 2.5 [0.0, 7.5] | 1 / 0 | 1 |
| 128K S2 multi-value | 77.5 | 77.5 | 0.0 [-15.0, 15.0] | 5 / 5 | 26 |
| 128K qa1 | 35.0 | 37.5 | 2.5 [-7.5, 12.5] | 3 / 2 | 19 |

At 64K the q8_0 control changed just two strings across 80 pairs. At 128K the q4_0 control changed 45, including ten correctness flips on S2 that canceled exactly. The zero-width bootstrap interval at 64K reflects zero observed discordant scores. It cannot certify equivalence. With only two tasks and wide 128K intervals there is no basis to assume negligible q4_0 loss at 256K. A 256K dense comparison should identify cache precision separately, preferably with f16 on larger hardware as the reference. No 256K dense accuracy was measured here.

## Diagnostics outside H8

**CR3** asks for the exact set of callers. M1 had zero exact matches at both lengths. Mean per-question precision and recall were 5.4% and 14.8% at 64K, then 3.9% and 3.8% at 128K. Empty predictions score zero precision. Of the 28 and 33 answers that hit the 96-token cap, 27 and 28 already included a non-caller. Longer generation alone would leave those extra names in the answer.

**Code.Run** uses the first 40 of E20’s fixed external panel at their actual lengths, with q8_0 KV for M1. PCM-T scored 2/40 and M1 0/40, a difference of +5.0 points [0.0, 12.5]. Both hit the 256-token limit on 14/40 answers. The sample gives little evidence of a reliable advantage and neither method performed well.

## Time, memory and work per question

Mean logical prompt tokens, measured seconds and modeled trillion floating-point operations per question are reported separately. M1 used 68,742,492 prompt tokens and PCM-T used 11,915,182 across the 720 pairs. Actual M1 prefill was 60,914,336 tokens after cache reuse. Only logical prompt counts enter H8. Measured time averaged **5.62 s for PCM-T and 61.34 s for M1**. Peak device memory across E21 was **19.28 GiB** on one RTX 3090.

| Panel | Method | Prompt | Seconds | Reader TFLOP | Embed TFLOP | Reader after reuse TFLOP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | PCM-T | 16,546 | 5.69 | 353 | 67 | — |
| 64K | M1 | 63,664 | 28.70 | 2242 | 0 | 1984 |
| 128K | PCM-T | 16,552 | 5.55 | 354 | 134 | — |
| 128K | M1 | 127,288 | 93.97 | 6872 | 0 | 6077 |
| pooled | PCM-T | 16,549 | 5.62 | 353 | 101 | — |
| pooled | M1 | 95,476 | 61.34 | 4557 | 0 | 4030 |
| Code.Run | PCM-T | 16,137 | 10.34 | 347 | 105 | — |
| Code.Run | M1 | 88,609 | 65.71 | 3786 | 0 | 3786 |

Seconds follow D4 and take the larger of recorded total and preparation time per row. They reflect observed cache state, run order and the index available at the time. They exclude downtime and are not a controlled cold-start latency test. The [cost model](../pcm/cost.py) evaluates each prompt plus its actual generation. The final column subtracts the modeled forward work for the cached prefix while retaining new tokens’ attention to it. PCM-T embedding cost is shared across the paired code questions on a document. These estimates omit sparse search and host work.

CR1 pays the initial prefill. Across 80 documents, all 160 CR2 and CR3 requests passed the prefix-reuse check. At 128K, CR1 processed 129,814–130,783 prompt tokens, CR2 processed 52–80 and CR3 processed 48–60. The short follow-up times depend on asking the three questions in order.

## Dense measurements by cell

Each row contains 40 answers. The cap column counts length stops. The cells above the 10% flag in D-060 are CR3 at both lengths, CR1 at 128K (10/40, one correct among the ten) and Code.Run. The CR1 gap at 128K may partly reflect the 48-token answer limit. No limits changed and all capped answers retain their original scores. Percentile intervals that collapse at zero describe this sample only.

| Dense cell and KV | YaRN | Accuracy % [95% CI] | At cap / 40 | Mean prompt | Seconds / question |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64K S2 multi-key f16 | 2.1 | 92.5 [82.5, 100.0] | 0 | 65,484 | 32.82 |
| 64K S2 multi-value f16 | 2.1 | 87.5 [77.5, 97.5] | 0 | 65,487 | 33.26 |
| 64K S2 multi-value q8_0 | 2.1 | 87.5 [77.5, 97.5] | 0 | 65,487 | 35.07 |
| 64K qa1 f16 | 2.0 | 55.0 [40.0, 70.0] | 0 | 62,456 | 30.32 |
| 64K qa1 q8_0 | 2.0 | 57.5 [42.5, 72.5] | 0 | 62,456 | 31.86 |
| 64K qa2 f16 | 2.0 | 40.0 [25.0, 55.0] | 0 | 62,481 | 30.29 |
| 64K qa3 f16 | 2.0 | 25.0 [12.5, 40.0] | 0 | 62,348 | 30.25 |
| 64K qa4 f16 | 2.0 | 50.0 [35.0, 65.0] | 1 | 62,123 | 29.92 |
| 64K qa5 f16 | 2.0 | 67.5 [52.5, 82.5] | 0 | 62,011 | 29.85 |
| 64K CR1 f16 | 2.1 | 67.5 [52.5, 82.5] | 3 | 65,282 | 32.98 |
| 64K CR2 f16 | 2.1 | 70.0 [55.0, 85.0] | 0 | 65,300 | 8.63 |
| 64K CR3 f16 | 2.1 | 0.0 [0.0, 0.0] | 28 | 65,285 | 2.07 |
| 128K S2 multi-key q8_0 | 4.0 | 80.0 [67.5, 92.5] | 0 | 130,888 | 108.97 |
| 128K S2 multi-value q8_0 | 4.0 | 77.5 [65.0, 90.0] | 1 | 130,891 | 110.46 |
| 128K S2 multi-value q4_0 | 4.0 | 77.5 [65.0, 90.0] | 4 | 130,891 | 110.84 |
| 128K qa1 q8_0 | 4.0 | 35.0 [20.0, 50.0] | 0 | 124,458 | 99.87 |
| 128K qa1 q4_0 | 4.0 | 37.5 [22.5, 52.5] | 0 | 124,458 | 99.94 |
| 128K qa2 q8_0 | 4.0 | 27.5 [15.0, 42.5] | 0 | 124,601 | 99.86 |
| 128K qa3 q8_0 | 4.0 | 35.0 [20.0, 50.0] | 0 | 124,506 | 99.94 |
| 128K qa4 q8_0 | 4.0 | 50.0 [35.0, 65.0] | 2 | 124,770 | 99.93 |
| 128K qa5 q8_0 | 3.9 | 65.0 [50.0, 80.0] | 0 | 124,618 | 99.97 |
| 128K CR1 q8_0 | 4.1 | 50.0 [35.0, 65.0] | 10 | 130,420 | 110.21 |
| 128K CR2 q8_0 | 4.1 | 47.5 [32.5, 62.5] | 0 | 130,438 | 16.55 |
| 128K CR3 q8_0 | 4.1 | 0.0 [0.0, 0.0] | 33 | 130,422 | 4.77 |
| Code.Run q8_0 | 2.9 | 0.0 [0.0, 0.0] | 14 | 88,609 | 65.71 |

## Coverage and reproducibility

The [configuration](../configs/d5_dense_8b.yaml) and [input plan](../results/E21_dense_8b/plan.json) fixed the panel before scoring. The longest prompt plus answer allowance set each factor, rounded up to tenths from a 32,768-token base. Code questions on one document used a common maximum and a single slot. The 128K code maximum was 131,844 tokens. The [pilot](../results/E21_dense_8b/projection.json) covered five examples per cell and passed all 21 cold-throughput checks, with a worst slowdown of 2.46× against the 3× limit. It selected N = 40, the largest eligible sample, at a projected 16.60 hours before the interruption allowance.

The [answer journal](../results/E21_dense_8b/runs.jsonl) contains 1,000 unique successful rows, 125 from clean commit `384fcf3` and 875 from `7115137`. All 16 method files match the plan. Every delivered prompt length agrees with its planned count, all KV pairs have equal prompt hashes and all PCM-T pairs match by ID, question, target and document token count. The 720 core rows, 160 additional KV rows, 80 CR3 rows and 40 external rows exhaust the panel. The [usage ledger](../results/E21_dense_8b/usage.jsonl) has 840 entries because each code triple shares one entry.

- The [pilot interruption](../results/E21_dense_8b/pilot_recovery.json) followed 100 answers. The runner retained those rows and completed 25 more after the restart. The accounting includes a 115-second reserve for the interrupted request.
- A separate [power outage](../results/E21_dense_8b/before_full_resume/checkpoint.json) interrupted the full stage after 962 answers. The restart completed one intact code triple and 35 Code.Run questions. All three journal prefixes match their checkpoint hashes. Two additional environment records correspond to starts without a saved answer. Neither interruption contributed a score.
- The ledger totals 58,964.30 seconds. Including the pilot reserve gives **16.411 hours** plus any unlogged work before the power cut. Even adding the entire 8,858-second gap between adjacent ledger entries, including downtime and double-counting the first resumed entry, gives an upper bound of **18.872 hours** rounded up, below the 30-hour cap.

To reproduce the analysis from the local data, run these commands from the repository root in the project environment. The audit checks the raw journals and the D4 comparison rows, then regenerates the figure. No new inference is needed.

~~~powershell
.\.venv\Scripts\python.exe scripts/run_d5.py --stage audit
.\.venv\Scripts\python.exe scripts/d5_summary.py
.\.venv\Scripts\python.exe scripts/d5_audit.py
~~~
