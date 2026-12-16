# D5 | Dense extension and KV precision on Qwen3-8B

**Pilot complete, full evaluation pending.** All 125 planned pilot questions succeeded. The registered H8 token condition is out of reach on the planned panels. The paired accuracy contrast, KV effects and ECL90 still require the full evaluation.

## What the prompt counts establish

H8 requires both a paired 95% lower bound above −5 percentage points for P-T minus dense YaRN (M1) and a ratio of mean prompt tokens of at least 10. Each of the nine D4 core tasks contributes the same number of questions at 64K and 128K. The ratio uses whole logical prompts, including the repeated context in a cached request. The [input audit](../results/E21_dense_8b/panel.json) matches tokenized M1 prompts to the saved P-T questions by ID.

| N per task and length | Pairs | Planned M1 tokens | Recorded P-T tokens | M1 / P-T |
|---:|---:|---:|---:|---:|
| 40 | 720 | 68,742,492 | 11,915,182 | 5.769 |
| 35 | 630 | 60,150,948 | 10,429,663 | 5.767 |
| 30 | 540 | 51,561,951 | 8,941,072 | 5.767 |

Those ratios fall below 10 for every eligible N. The D4 budget stays fixed at 16,384 tokens. All primary 128K pairs overlap the data used to choose it. We will check delivered prompt lengths against the plan before reading the accuracy comparison. No accuracy conclusion follows from the counts alone.

## Pilot findings

The [plan](../results/E21_dense_8b/plan.json) fixes the first 40 inputs per cell and their answer allowances. The 64K code group needs 66,627 tokens and the 128K group needs 131,844. Their YaRN factors are 2.1 and **4.1** respectively. The latter exceeds the vendor-validated range. All three code questions share one document prefix in one slot. The pilot checks the server's incremental prefill counts separately from logical prompt length.

The [pilot audit](../results/E21_dense_8b/audit_pilot.json) confirms five questions in each of 25 cells. All 125 unique IDs succeeded on clean commit 384fcf3. There were no skips, recorded failures, duplicate answers or prompt-length mismatches. The [journal](../results/E21_dense_8b/runs.jsonl) records 20 follow-up code questions. At 128K the first question on each document required 129,940–130,783 prefill tokens. The next two required only 50–70 each. The 21 cold-prefill comparisons passed. The largest slowdown relative to the nearest D0 reference was 2.46× for 128K code, within the 3× limit. Peak device usage reached 18.89 GiB.

### Recovery and runtime

After [100 answers](../results/E21_dense_8b/before_resume/audit_pilot.json), llama.cpp lost access to the GPU during 128K qa5. The [interruption record](../results/E21_dense_8b/before_resume/interrupted_d1d1933f3290.json) documents the driver failure. That attempt produced no answer. After the system restarted, the same command completed the remaining 25 questions. The [usage log](../results/E21_dense_8b/usage.jsonl) covers 2.075 hours. The [recovery audit](../results/E21_dense_8b/pilot_recovery.json) charges another 115 seconds from the preceding answer to the interruption, excluding downtime.

| N per task | Projected hours from pilot |
|---:|---:|
| 40 | 16.60 |
| 35 | 15.40 |
| 30 | 14.19 |

The [projection](../results/E21_dense_8b/projection.json) uses the mean seconds per question in each cell and the observed overhead. Both KV control arms and Code.Run keep 40 questions. The largest eligible N is **40**. Including the interruption allowance gives 16.63 hours against the 30-hour cap, with about **14.52 hours left to run** for 875 of 1,000 questions. These estimates depend on sustained throughput and continued prefix reuse. See [D-071](../DEVIATIONS.md) and the [configuration](../configs/d5_dense_8b.yaml).
