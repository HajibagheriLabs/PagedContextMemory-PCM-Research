# D5 | Dense extension and KV precision on Qwen3-8B

**Status — input audit complete, inference pending.** The registered H8 token condition is out of reach on the planned panels. The accuracy contrast, KV effects, ECL90, seconds per question and peak device memory still require E21 measurements.

## What the prompt counts establish

H8 requires both a paired 95% lower bound above −5 percentage points for P-T minus dense YaRN (M1) and a ratio of mean prompt tokens of at least 10. Each of the nine D4 core tasks contributes the same number of questions at 64K and 128K. The ratio uses whole logical prompts, including the repeated context in a cached request. The [input audit](../results/E21_dense_8b/panel.json) matches tokenized M1 prompts to the saved P-T questions by ID.

| N per task and length | Pairs | Planned M1 tokens | Recorded P-T tokens | M1 / P-T |
|---:|---:|---:|---:|---:|
| 40 | 720 | 68,742,492 | 11,915,182 | 5.769 |
| 35 | 630 | 60,150,948 | 10,429,663 | 5.767 |
| 30 | 540 | 51,561,951 | 8,941,072 | 5.767 |

Those ratios fall below 10 for every eligible N. The D4 budget stays fixed at 16,384 tokens. All primary 128K pairs overlap the data used to choose it. We will check delivered prompt lengths against the plan before reading the accuracy comparison. No accuracy conclusion follows from the counts alone.

## What the pilot must establish

The [plan](../results/E21_dense_8b/plan.json) fixes the first 40 inputs per cell and their answer allowances. The 64K code group needs 66,627 tokens and the 128K group needs 131,844. Their YaRN factors are 2.1 and **4.1** respectively. The latter exceeds the vendor-validated range. All three code questions share one document prefix in one slot. The pilot checks the server's incremental prefill counts separately from logical prompt length.

The five-question pilot for each of 25 cells contains 9,936,580 cold prompt tokens assuming prefix reuse. At the [D0 T9](../results/D0_setup/tests_readers.json) measured rate of 1,472.1 tokens/s for 100K, that implies about 1.87 hours before suffixes, decoding and startup. This planning scenario does not establish actual E21 throughput. The pilot must establish whether N = 40, 35 or 30 fits the 30 GPU-hour cap. Both KV control arms and Code.Run retain 40 questions. See [D-071](../DEVIATIONS.md) and the [configuration](../configs/d5_dense_8b.yaml).
