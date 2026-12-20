# D6 reader study

## Findings

Both 4B readers met the pooled noninferiority criterion against native Qwen3-4B-Instruct-2507. On the same 720 questions, base PCM-T scored 65.83%, Instruct PCM-T 65.14% and native Instruct 65.28%. Each PCM-T arm used about 82.7% fewer prompt tokens. Both pooled intervals include zero. Neither 64K-only interval clears the margin, so the pooled result does not establish noninferiority at each length.

At 1M, Instruct retained useful accuracy on multi-key and multi-value retrieval (S2) and CR1. CR2 fell from 95% at 8K to 4% at 1M. The evidence supports task-specific extension. The broad three-family criterion failed.

## Scope and coverage

E22 contributed 17,220 unique rows and E23 contributed 9,035. All latest records succeeded. D-075 retains the failed connection attempt in the journal. Recorded active time was 49.70 hours including pilots and recovery. Native Instruct used 12.44 of 25 hours. The optional 14B 128K dense projection was 15.0295 hours, above the strict 15-hour cutoff. Its nine five-example pilots are excluded from inference about accuracy. All 1,540 eligible new dense pairs matched. D4 and D5 supply the frozen 8B results.

Each core panel contains two S2 tasks, BABILong qa1–5 and CR1 and CR2 a2. Native 8K floors and both 4B PCM-T curves through 256K use 100 examples per task. Instruct uses 50 at 512K and 1M. The 14B curve uses 30 at 64K and 100 at 128K and 256K. At 256K the nine-task means were 58.00% (base 4B), 60.00% (Instruct) and 63.11% (14B). Dense comparisons use only matched IDs. Code questions sharing a document and length form one bootstrap cluster.

PCM-T selects 512-token pages. B* maximizes mean accuracy over the 128K screen of 50 examples per task excluding CR1, with ties favoring smaller budgets. L_eff is the last consecutive budget where forced recall retained at least 90% of tight-oracle accuracy. The budget grid is 4,096, 8,192 and 16,384. These are reader budgets, distinct from source lengths. The screen overlaps the 128K comparisons, including the entire 1.7B text panel.

## H9-R and H10(a) — matched native comparisons

D-074 fixes the panels. Differences are P-T minus dense in percentage points. Each interval uses 10,000 paired cluster bootstrap draws with seed 0. The lower 95% bound must exceed −5 points. Prompt token ratios are descriptive. The 128K screen overlaps evaluation. The 64K rows show sensitivity to that overlap.

| Contrast | N | Difference [95% CI] | Dense / P-T tokens | Decision |
|---|---:|---:|---:|---|
| H9-R base 4B vs 2507 pooled | 720 | +0.56 [-3.00, +4.18] | 5.77 | Supported |
| H9-R base 4B vs 2507 128k | 360 | +3.61 [-1.97, +9.42] | 7.69 | — |
| H9-R base 4B vs 2507 64k | 360 | -2.50 [-6.96, +1.96] | 3.85 | — |
| H10(a) 2507 vs 2507 pooled | 720 | -0.14 [-3.67, +3.41] | 5.77 | Supported |
| H10(a) 2507 vs 2507 128k | 360 | +3.33 [-2.17, +8.84] | 7.69 | — |
| H10(a) 2507 vs 2507 64k | 360 | -3.61 [-8.09, +0.85] | 3.85 | — |

## H10(b) — stacking through 1M

Not supported. Three eligible families must retain 90% of the 8K reference and meet both absolute floors at every length.

| Family | G6 | 8K | 16K | 32K | 64K | 128K | 256K | 512K | 1M | Through 1M |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| S2 | True | 98.5% | 97.5% | 97.0% | 96.5% | 96.5% | 94.0% | 98.0% | 99.0% | True |
| BABILong | True | 59.4% | 56.4% | 53.0% | 50.8% | 49.2% | 47.6% | 46.8% | 46.0% | False |
| CR1 | True | 98.0% | 97.0% | 93.0% | 96.0% | 91.0% | 95.0% | 92.0% | 90.0% | True |
| CR2 | True | 95.0% | 98.0% | 71.0% | 49.0% | 27.0% | 19.0% | 8.0% | 4.0% | False |

## H11(a) and (b) — effective windows

H11(a) — Supported. H11(b) — Not supported. The ladder excludes Instruct. D4 supplies the original 8B B* and the three common E19 budgets. The last column measures the next BABILong P-T change in points. Censored windows have no next comparison.

| Reader | S2 L_eff | BABILong L_eff | CR2 L_eff | B* | Change [95% CI] |
|---|---:|---:|---:|---:|---:|
| 1.7B | 4096 | 8192 | <4096 | 4096 | -4.80 [-10.40, +0.80] |
| 4B | ≥16384 | 8192 | ≥16384 | 16384 | +5.60 [+0.40, +10.80] |
| 8B | ≥16384 | ≥16384 | ≥16384 | 16384 | — |
| 14B | ≥16384 | ≥16384 | ≥16384 | 16384 | — |
| 4B Instruct 2507 | ≥16384 | ≥16384 | ≥16384 | 16384 | — |

Figure 1. Each block spans 4,096 tokens. Four blocks mark the grid ceiling. A less-than sign marks a window below the grid.

```
Reader            S2    BABI  CR2   B*
1.7B              █     ██    <     █
4B                ████  ██    ████  ████
8B                ████  ████  ████  ████
14B               ████  ████  ████  ████
4B Instruct 2507  ████  ████  ████  ████
```

## H12 — P-T minus M1 by size

1.7B uses the E16 text IDs with fresh llama.cpp BF16 answers on both sides. 8B retains D5. The 14B 128K CR2 a2 prompt needs 4.1x YaRN, above the 4x recipe. The panels differ by length and task, so the size trend is descriptive. The 14B 128K arm missed the pilot cutoff.

| Contrast | N | Difference [95% CI] | Dense / P-T tokens | Decision |
|---|---:|---:|---:|---|
| 1.7B pooled | 280 | +29.29 [+22.14, +36.08] | 29.41 | Supported |
| 1.7B 128k | 280 | +29.29 [+22.14, +36.08] | 29.41 | — |
| 4B pooled | 270 | +7.04 [+1.11, +12.93] | 3.85 | Supported |
| 4B 64k | 270 | +7.04 [+1.11, +12.93] | 3.85 | — |
| 8B pooled | 720 | +8.06 [+4.11, +12.04] | 5.77 | Supported |
| 8B 64k | 360 | +6.94 [+1.90, +12.12] | 3.85 | — |
| 8B 128k | 360 | +9.17 [+3.11, +15.08] | 7.69 | — |
| 14B pooled | 270 | -0.74 [-5.49, +4.44] | 3.85 | Not supported |
| 14B 64k | 270 | -0.74 [-5.49, +4.44] | 3.85 | — |

## Interpretation

**H10(b).** D-027 compares family means. QA3 missed its individual 33.34% floor on base 4B (32%), Instruct (28%) and 14B (31%). Instruct BABILong still cleared the family floor of 32.388%. At 32K, BABILong reached 53.0% against a 53.46% retention target, and CR2 reached 71% against 85.5%. Both fail there even though BABILong remains above the absolute floor. No task was dropped from a pooled comparison.

**H11.** The observed S2 and BABILong windows were nondecreasing across the base ladder, with strict gains from 1.7B to 8B. The ceiling prevents distinguishing larger true windows. Only 1.7B and base 4B had a next BABILong budget. Moving from 8,192 to 16,384 helped base 4B by 5.60 points, contradicting the predicted decline. Neither reader had an interval wholly below zero. H11(c)-R remains the D4 result.

**H12 is not supported across all four sizes.** The largest observed PCM-T advantage came on the 1.7B text-only panel. The middle effects were similar, then the 14B lower bound missed the margin by 0.49 points. This leaves 14B inconclusive. Different lengths, task mixes, weights (1.7B BF16, 4B Q8_0 and 14B Q4_K_M) and budget selection prevent a causal scaling claim. Both 4B variants use Q8_0 weights. The 64K dense runs use f16 KV. At 128K the 1.7B dense run uses f16 KV and native Instruct uses q8_0.

Costs below average each measured panel, so the PCM-T and dense sample counts can differ. Seconds reflect recorded row timings and exclude unrecorded setup. Reader FLOPs exclude document indexing. The token ratio in each comparison uses only matched questions.

## Cost per question

Means by method and nominal length. Reader FLOPs are estimates.

| Reader | Method and length | Prompt tokens | Seconds | Reader TFLOPs |
|---|---|---:|---:|---:|
| 1.7B | M1 128k | 126390 | 40.42 | 2267.00 |
| 1.7B | P-T 128k | 4298 | 0.64 | 16.91 |
| 4B | M1 64k | 63668 | 26.65 | 1707.66 |
| 4B | N0 8k | 7910 | 1.65 | 82.07 |
| 4B | P-T 128k | 16560 | 3.88 | 214.10 |
| 4B | P-T 16k | 15854 | 3.65 | 201.67 |
| 4B | P-T 256k | 16564 | 3.91 | 214.15 |
| 4B | P-T 32k | 16480 | 3.82 | 212.68 |
| 4B | P-T 64k | 16539 | 3.83 | 213.71 |
| 8B | N0 16k | 15780 | 4.47 | 331.91 |
| 8B | N0 32k | 31559 | 11.07 | 810.67 |
| 8B | N0 8k | 7836 | 2.32 | 146.47 |
| 8B | P-T 128k | 16599 | 5.21 | 353.15 |
| 8B | P-T 16k | 15727 | 5.43 | 330.57 |
| 8B | P-T 1M | 16577 | 31.39 | 352.60 |
| 8B | P-T 256k | 16607 | 5.77 | 353.38 |
| 8B | P-T 32k | 16514 | 5.21 | 350.92 |
| 8B | P-T 512k | 16581 | 18.67 | 352.68 |
| 8B | P-T 64k | 16574 | 5.31 | 352.49 |
| 8B | M1 64k | 63664 | 28.70 | 2238.17 |
| 8B | M1 128k | 127288 | 93.97 | 6863.31 |
| 14B | M1 64k | 63668 | 59.77 | 3540.90 |
| 14B | N0 8k | 7910 | 4.16 | 259.23 |
| 14B | P-T 128k | 16560 | 9.21 | 601.45 |
| 14B | P-T 256k | 16564 | 9.21 | 601.58 |
| 14B | P-T 64k | 16554 | 9.29 | 601.19 |
| 4B Instruct 2507 | M1n 128k | 127284 | 95.46 | 5801.84 |
| 4B Instruct 2507 | M1n 64k | 63660 | 26.80 | 1707.25 |
| 4B Instruct 2507 | N0 8k | 7906 | 1.74 | 82.02 |
| 4B Instruct 2507 | P-T 128k | 16556 | 4.15 | 214.03 |
| 4B Instruct 2507 | P-T 16k | 15850 | 3.71 | 201.60 |
| 4B Instruct 2507 | P-T 1M | 16572 | 5.58 | 214.31 |
| 4B Instruct 2507 | P-T 256k | 16560 | 4.15 | 214.08 |
| 4B Instruct 2507 | P-T 32k | 16476 | 3.93 | 212.60 |
| 4B Instruct 2507 | P-T 512k | 16576 | 4.17 | 214.37 |
| 4B Instruct 2507 | P-T 64k | 16535 | 4.07 | 213.64 |
