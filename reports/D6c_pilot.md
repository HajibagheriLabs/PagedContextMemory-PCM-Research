# D6c · Gemma inside its native window

**H16 — Pending full coverage.** The primary endpoint is the equal-task cold accuracy difference at 128K. Only a strictly positive lower 95% bound demonstrates superiority. Intervals spanning zero leave direction uncertain. The 97.5% interval gives the conservative sensitivity check. The 64K panel is descriptive.

Gemma 3 12B IT with Q6_K weights and Q8_0 keys and values uses its native local/global attention in both arms. N0-G sees every formatted token. P-T selects a 16,384-token budget. CR2 remains in the nine-task panel despite the E28 floor miss. The G6 subset excludes it. Document resampling uses 10,000 draws with seed 0 within task and repository, keeping shared code questions together.

Attempts by outcome {'ok': 180}. [Audit](../results/E30_native/pilot_audit/audit.csv) · [Input IDs and exclusions](../results/E30_native/manifest.json) · [Lengths and pins](../results/E30_native/freeze.json) · [Loads](../results/E30_native/loads.jsonl)

## Pilot audit and decision to continue

These are pilot estimates only. The 45 pairs at 128K are included in the fixed 360-pair endpoint. No H16 decision is available yet. All 400 BABILong IDs in the planned panel had prior exposure in E20. No task, order or budget changed after the pilot.

The [attempt journal](../results/E30_native/attempts.jsonl) matches all 180 cold responses in order on 90 questions and 80 documents. Each of the 36 cells has five successes, with two or three first positions. No missing, duplicate, retried or failed cold attempts occurred. All cold prefill counts equal prompt lengths with zero reuse. Under D-041 the 70 text selections each had 32 nominal pages. Sentence snapping put 37 above 16,384 source tokens, up to 16,535. Code uses variable page costs. Logical prompt totals include gaps and formatting.

All repeats had cache hits. Seven changed decoded answers, six on CR2 and one on S2 multivalue. Excluding these from paired warm timing leaves 42 pairs at 64K and 43 at 128K. The 64K multivalue warm subset was empty in at least one bootstrap draw, so its interval and the corresponding aggregated warm contrasts are omitted. No cold scores were excluded. All-repeat means below include the cost of disagreements. The paired estimates later in this report require both answers to match their respective cold outputs.

| Length | Arm | Cold mean (s) | All repeats (s) | Valid repeats | Index mean (s) |
|---|---|---:|---:|---:|---:|
| 64K | N0-G | 28.541 | 0.818 | 43/45 | 0 |
| 64K | P-T | 9.504 | 1.049 | 43/45 | 1.867 |
| 128K | N0-G | 65.937 | 1.000 | 44/45 | 0 |
| 128K | P-T | 11.391 | 0.789 | 43/45 | 3.532 |

The [cell forecast](../results/E30_native/pilot.json) includes cold and repeat work, ingestion and a 92.625-second reload allowance. Seven times the measured row time plus reload gives 10.46 hours for the remaining 1,260 answers. With 1.54 hours charged this projects to 12.00 of 24 GPU-hours. Peak cold device use was 21.625 GiB. Continue at the frozen sample size. The [checkpoint](../results/E30_native/pilot_audit/prefix.json) identifies the exact initial journal rows used by every figure.

## Cold accuracy

| K | Task | Pairs | N0-G | P-T | P-T minus N0-G | 95% | 97.5% | Savings |
|---|---|---:|---:|---:|---:|---|---|---:|
| 64 | synth:S2_multikey | 5 | 0.6000 | 0.8000 | +0.2000 | [0.0000, 0.6000] | [0.0000, 0.6000] | — |
| 64 | synth:S2_multivalue | 5 | 0.4000 | 0.8000 | +0.4000 | [0.0000, 0.8000] | [0.0000, 0.8000] | — |
| 64 | babilong:qa1 | 5 | 0.6000 | 0.6000 | +0.0000 | [-0.6000, 0.6000] | [-0.6000, 0.6000] | — |
| 64 | babilong:qa2 | 5 | 0.4000 | 0.4000 | +0.0000 | [-0.6000, 0.6000] | [-0.6000, 0.6000] | — |
| 64 | babilong:qa3 | 5 | 0.2000 | 0.2000 | +0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] | — |
| 64 | babilong:qa4 | 5 | 0.4000 | 0.4000 | +0.0000 | [-0.6000, 0.6000] | [-0.6000, 0.6000] | — |
| 64 | babilong:qa5 | 5 | 0.8000 | 1.0000 | +0.2000 | [0.0000, 0.6000] | [0.0000, 0.6000] | — |
| 64 | code:CR1 | 5 | 1.0000 | 1.0000 | +0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] | — |
| 64 | code:CR2@a2 | 5 | 0.4000 | 0.4000 | +0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] | — |
| 64 | panel | 45 | 0.5333 | 0.6222 | +0.0889 | [-0.0444, 0.2222] | [-0.0667, 0.2444] | — |
| 64 | G6 | 40 | 0.5500 | 0.6500 | +0.1000 | [-0.0500, 0.2500] | [-0.0750, 0.2750] | — |
| 128 | synth:S2_multikey | 5 | 0.4000 | 0.6000 | +0.2000 | [-0.4000, 0.8000] | [-0.6000, 0.8000] | — |
| 128 | synth:S2_multivalue | 5 | 0.2000 | 0.4000 | +0.2000 | [-0.4000, 0.8000] | [-0.6000, 0.8000] | — |
| 128 | babilong:qa1 | 5 | 0.2000 | 0.8000 | +0.6000 | [0.2000, 1.0000] | [0.2000, 1.0000] | — |
| 128 | babilong:qa2 | 5 | 0.4000 | 0.0000 | -0.4000 | [-0.8000, 0.0000] | [-0.8000, 0.0000] | — |
| 128 | babilong:qa3 | 5 | 0.2000 | 0.8000 | +0.6000 | [0.2000, 1.0000] | [0.2000, 1.0000] | — |
| 128 | babilong:qa4 | 5 | 0.2000 | 0.2000 | +0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] | — |
| 128 | babilong:qa5 | 5 | 0.6000 | 0.8000 | +0.2000 | [0.0000, 0.6000] | [0.0000, 0.6000] | — |
| 128 | code:CR1 | 5 | 0.4000 | 1.0000 | +0.6000 | [0.6000, 0.6000] | [0.6000, 0.6000] | — |
| 128 | code:CR2@a2 | 5 | 0.0000 | 0.8000 | +0.8000 | [0.8000, 0.8000] | [0.8000, 0.8000] | — |
| 128 | panel | 45 | 0.2889 | 0.6000 | +0.3111 | [0.1778, 0.4444] | [0.1556, 0.4667] | — |
| 128 | G6 | 40 | 0.3250 | 0.5750 | +0.2500 | [0.1000, 0.4000] | [0.0750, 0.4250] | — |

![Cold accuracy](../results/E30_native/pilot_audit/score.png)

[Source rows](../results/E30_native/runs.jsonl) paired on example and document. [Estimates](../results/E30_native/pilot_audit/contrasts.csv) filtered to score.

At 128K this estimate is higher for P-T.

## Logical prompt tokens

| K | Task | Pairs | N0-G | P-T | P-T minus N0-G | 95% | 97.5% | Savings |
|---|---|---:|---:|---:|---:|---|---|---:|
| 64 | synth:S2_multikey | 5 | 64320.6000 | 16557.4000 | -47763.2000 | [-48485.6000, -46811.4000] | [-48489.0000, -46765.8000] | 74.26% |
| 64 | synth:S2_multivalue | 5 | 64973.2000 | 16548.4000 | -48424.8000 | [-48698.0000, -47999.6000] | [-48710.6000, -47974.2000] | 74.53% |
| 64 | babilong:qa1 | 5 | 61450.8000 | 16514.4000 | -44936.4000 | [-45869.8000, -43750.2000] | [-45876.4000, -43553.8000] | 73.13% |
| 64 | babilong:qa2 | 5 | 61868.8000 | 16666.0000 | -45202.8000 | [-45459.2000, -44832.4000] | [-45467.6000, -44810.4000] | 73.06% |
| 64 | babilong:qa3 | 5 | 61730.2000 | 16759.8000 | -44970.4000 | [-45553.0000, -44286.4000] | [-45639.0000, -44231.4000] | 72.85% |
| 64 | babilong:qa4 | 5 | 61172.8000 | 16537.0000 | -44635.8000 | [-45553.6000, -43118.2000] | [-45595.0000, -43076.8000] | 72.97% |
| 64 | babilong:qa5 | 5 | 61082.4000 | 16634.6000 | -44447.8000 | [-45001.4000, -43851.8000] | [-45094.2000, -43804.6000] | 72.77% |
| 64 | code:CR1 | 5 | 63338.4000 | 16202.0000 | -47136.4000 | [-47136.4000, -47136.4000] | [-47136.4000, -47136.4000] | 74.42% |
| 64 | code:CR2@a2 | 5 | 63356.4000 | 16146.0000 | -47210.4000 | [-47210.4000, -47210.4000] | [-47210.4000, -47210.4000] | 74.52% |
| 64 | panel | 45 | 62588.1778 | 16507.2889 | -46080.8889 | [-46299.4900, -45826.7522] | [-46326.6667, -45789.3333] | 73.63% |
| 64 | G6 | 40 | 62492.1500 | 16552.4500 | -45939.7000 | [-46185.6263, -45653.7963] | [-46216.2000, -45611.7000] | 73.51% |
| 128 | synth:S2_multikey | 5 | 129128.4000 | 16595.4000 | -112533.0000 | [-113941.4000, -110699.8000] | [-114062.4000, -110641.2000] | 87.15% |
| 128 | synth:S2_multivalue | 5 | 129521.8000 | 16527.6000 | -112994.2000 | [-114111.0000, -111654.6000] | [-114219.6000, -111586.4000] | 87.24% |
| 128 | babilong:qa1 | 5 | 120533.0000 | 16704.8000 | -103828.2000 | [-106662.2000, -98508.0000] | [-106683.2000, -98415.2000] | 86.14% |
| 128 | babilong:qa2 | 5 | 120776.8000 | 16625.2000 | -104151.6000 | [-105087.0000, -103167.6000] | [-105093.6000, -102879.8000] | 86.23% |
| 128 | babilong:qa3 | 5 | 122091.6000 | 16691.0000 | -105400.6000 | [-107353.8000, -103039.0000] | [-107612.8000, -102762.4000] | 86.33% |
| 128 | babilong:qa4 | 5 | 122452.6000 | 16664.2000 | -105788.4000 | [-107272.6000, -104304.2000] | [-107279.2000, -104099.4000] | 86.39% |
| 128 | babilong:qa5 | 5 | 123625.4000 | 16703.4000 | -106922.0000 | [-108024.9350, -105735.6000] | [-108228.2000, -105545.4000] | 86.49% |
| 128 | code:CR1 | 5 | 127497.8000 | 16281.0000 | -111216.8000 | [-111216.8000, -111216.8000] | [-111216.8000, -111216.8000] | 87.23% |
| 128 | code:CR2@a2 | 5 | 127511.4000 | 16306.0000 | -111205.4000 | [-111205.4000, -111205.4000] | [-111205.4000, -111205.4000] | 87.21% |
| 128 | panel | 45 | 124793.2000 | 16566.5111 | -108226.6889 | [-108804.4722, -107519.8400] | [-108881.2003, -107408.6661] | 86.72% |
| 128 | G6 | 40 | 124453.4250 | 16599.0750 | -107854.3500 | [-108504.3563, -107059.1450] | [-108590.6753, -106934.0744] | 86.66% |

![Logical prompt tokens](../results/E30_native/pilot_audit/prompt.png)

[Source rows](../results/E30_native/runs.jsonl) paired on example and document. [Estimates](../results/E30_native/pilot_audit/contrasts.csv) filtered to prompt.

At 128K this estimate is lower for P-T.

## Cold seconds including ingestion

| K | Task | Pairs | N0-G | P-T | P-T minus N0-G | 95% | 97.5% | Savings |
|---|---|---:|---:|---:|---:|---|---|---:|
| 64 | synth:S2_multikey | 5 | 29.0428 | 9.0577 | -19.9851 | [-20.4509, -19.4811] | [-20.4569, -19.4318] | 68.81% |
| 64 | synth:S2_multivalue | 5 | 29.8869 | 9.4151 | -20.4717 | [-20.6879, -20.0975] | [-20.6959, -20.0839] | 68.50% |
| 64 | babilong:qa1 | 5 | 27.6717 | 8.8858 | -18.7859 | [-19.2799, -18.1956] | [-19.2881, -18.0767] | 67.89% |
| 64 | babilong:qa2 | 5 | 27.8255 | 8.9492 | -18.8763 | [-19.0355, -18.6793] | [-19.0479, -18.6617] | 67.84% |
| 64 | babilong:qa3 | 5 | 27.7946 | 9.0112 | -18.7833 | [-19.1056, -18.4430] | [-19.1435, -18.3974] | 67.58% |
| 64 | babilong:qa4 | 5 | 27.3439 | 8.7853 | -18.5587 | [-19.0412, -17.9016] | [-19.0697, -17.8543] | 67.87% |
| 64 | babilong:qa5 | 5 | 27.2946 | 8.8225 | -18.4721 | [-18.7688, -18.1927] | [-18.8001, -18.1653] | 67.68% |
| 64 | code:CR1 | 5 | 28.5491 | 8.4696 | -20.0795 | [-20.0795, -20.0795] | [-20.0795, -20.0795] | 70.33% |
| 64 | code:CR2@a2 | 5 | 31.4622 | 14.1379 | -17.3243 | [-17.3243, -17.3243] | [-17.3243, -17.3243] | 55.06% |
| 64 | panel | 45 | 28.5413 | 9.5038 | -19.0374 | [-19.1535, -18.9085] | [-19.1676, -18.8884] | 66.70% |
| 64 | G6 | 40 | 28.1761 | 8.9246 | -19.2516 | [-19.3821, -19.1066] | [-19.3981, -19.0839] | 68.33% |
| 128 | synth:S2_multikey | 5 | 68.5685 | 11.0821 | -57.4864 | [-58.4776, -56.2091] | [-58.5653, -56.1575] | 83.84% |
| 128 | synth:S2_multivalue | 5 | 69.1559 | 11.4981 | -57.6577 | [-58.2835, -56.7903] | [-58.3566, -56.7173] | 83.37% |
| 128 | babilong:qa1 | 5 | 62.7769 | 10.8916 | -51.8853 | [-53.6513, -48.5774] | [-53.6537, -48.5120] | 82.65% |
| 128 | babilong:qa2 | 5 | 62.8911 | 10.8048 | -52.0862 | [-52.6756, -51.4248] | [-52.6853, -51.2795] | 82.82% |
| 128 | babilong:qa3 | 5 | 63.8405 | 10.9260 | -52.9144 | [-54.1742, -51.4340] | [-54.3256, -51.2496] | 82.89% |
| 128 | babilong:qa4 | 5 | 63.9084 | 10.7906 | -53.1178 | [-54.1330, -52.1026] | [-54.1701, -51.9355] | 83.12% |
| 128 | babilong:qa5 | 5 | 64.6584 | 10.8079 | -53.8505 | [-54.5805, -53.0443] | [-54.7106, -52.9139] | 83.28% |
| 128 | code:CR1 | 5 | 67.3376 | 10.1402 | -57.1975 | [-57.1975, -57.1975] | [-57.1975, -57.1975] | 84.94% |
| 128 | code:CR2@a2 | 5 | 70.2956 | 15.5814 | -54.7142 | [-54.7142, -54.7142] | [-54.7142, -54.7142] | 77.83% |
| 128 | panel | 45 | 65.9370 | 11.3914 | -54.5456 | [-54.9177, -54.0946] | [-54.9666, -54.0295] | 82.72% |
| 128 | G6 | 40 | 65.3922 | 10.8677 | -54.5245 | [-54.9431, -54.0172] | [-54.9981, -53.9439] | 83.38% |

![Cold seconds including ingestion](../results/E30_native/pilot_audit/cold_s.png)

[Source rows](../results/E30_native/runs.jsonl) paired on example and document. [Estimates](../results/E30_native/pilot_audit/contrasts.csv) filtered to cold_s.

At 128K this estimate is lower for P-T.

## Valid paired repeat seconds

| K | Task | Pairs | N0-G | P-T | P-T minus N0-G | 95% | 97.5% | Savings |
|---|---|---:|---:|---:|---:|---|---|---:|
| 64 | synth:S2_multikey | 5 | 0.4423 | 0.4210 | -0.0213 | [-0.0828, 0.0403] | [-0.0875, 0.0418] | 4.81% |
| 64 | babilong:qa1 | 5 | 0.4874 | 0.4034 | -0.0841 | [-0.1059, -0.0524] | [-0.1069, -0.0496] | 17.24% |
| 64 | babilong:qa2 | 5 | 0.4346 | 0.3702 | -0.0644 | [-0.0773, -0.0475] | [-0.0782, -0.0456] | 14.83% |
| 64 | babilong:qa3 | 5 | 0.4941 | 0.4812 | -0.0129 | [-0.0832, 0.0573] | [-0.0862, 0.0637] | 2.62% |
| 64 | babilong:qa4 | 5 | 0.3172 | 0.2865 | -0.0307 | [-0.0680, 0.0358] | [-0.0690, 0.0372] | 9.67% |
| 64 | babilong:qa5 | 5 | 0.3107 | 0.2639 | -0.0468 | [-0.0645, -0.0331] | [-0.0656, -0.0329] | 15.06% |
| 64 | code:CR1 | 5 | 0.4059 | 0.3542 | -0.0517 | [-0.0517, -0.0517] | [-0.0517, -0.0517] | 12.73% |
| 64 | code:CR2@a2 | 3 | 2.9461 | 2.5926 | -0.3536 | [-0.3536, -0.3536] | [-0.3536, -0.3536] | 12.00% |
| 128 | synth:S2_multikey | 5 | 0.6791 | 0.4106 | -0.2685 | [-0.2838, -0.2563] | [-0.2868, -0.2562] | 39.54% |
| 128 | synth:S2_multivalue | 5 | 1.0042 | 0.8609 | -0.1433 | [-0.3857, 0.0414] | [-0.4117, 0.0666] | 14.27% |
| 128 | babilong:qa1 | 5 | 0.6501 | 0.4477 | -0.2025 | [-0.2421, -0.1700] | [-0.2452, -0.1687] | 31.14% |
| 128 | babilong:qa2 | 5 | 0.6679 | 0.4084 | -0.2594 | [-0.2886, -0.2373] | [-0.2917, -0.2366] | 38.84% |
| 128 | babilong:qa3 | 5 | 0.7174 | 0.5904 | -0.1270 | [-0.1730, -0.0878] | [-0.1828, -0.0850] | 17.70% |
| 128 | babilong:qa4 | 5 | 0.5542 | 0.3006 | -0.2536 | [-0.3332, -0.2095] | [-0.3350, -0.2086] | 45.75% |
| 128 | babilong:qa5 | 5 | 0.5132 | 0.2979 | -0.2153 | [-0.2241, -0.2045] | [-0.2249, -0.2027] | 41.96% |
| 128 | code:CR1 | 5 | 0.5554 | 0.3863 | -0.1690 | [-0.1690, -0.1690] | [-0.1690, -0.1690] | 30.43% |
| 128 | code:CR2@a2 | 3 | 2.0532 | 2.5654 | +0.5122 | [0.5122, 0.5122] | [0.5122, 0.5122] | -24.94% |
| 128 | panel | 43 | 0.8216 | 0.6965 | -0.1251 | [-0.1547, -0.1013] | [-0.1594, -0.0989] | 15.23% |
| 128 | G6 | 40 | 0.6677 | 0.4629 | -0.2048 | [-0.2380, -0.1780] | [-0.2433, -0.1753] | 30.68% |

![Valid paired repeat seconds](../results/E30_native/pilot_audit/warm_s.png)

[Source rows](../results/E30_native/runs.jsonl) paired on example and document. [Estimates](../results/E30_native/pilot_audit/contrasts.csv) filtered to warm_s.

At 128K this estimate is lower for P-T.

## Evidence and system cost

[Recall and conditional accuracy](../results/E30_native/pilot_audit/recall.csv) · [Detailed timing, memory and failures](../results/E30_native/pilot_audit/costs.csv)

Recall groups are descriptive. Repeats require identical output tokens and positive cache reuse. Missing or invalid repeats do not change cold scores. A paired warm interval is omitted if a resample has no valid pairs. Ingestion amortization divides cutting plus embedding time by actual questions on that document. This is an estimate. Each measured cold query pays full cost. TTFT in the cost file starts at server submission. FLOPs are unmeasured.

| K | Arm | Regime | Valid | Excluded | Median s | p95 s | Mean prefill | Mean cached | Peak GiB | Host GiB | Index s | Amortized s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | native | cold | 45 | 0 | 28.171 | 31.229 | 62588.178 | 0 | 21.258 | 10.07 | 0.0 | 0.0 |
| 64 | native | repeat | 43 | 2 | 0.442 | 2.896 | 1 | 62500.767 | 21.258 | 10.231 | 0 | 0 |
| 64 | pt | cold | 45 | 0 | 8.977 | 10.867 | 16507.289 | 0 | 21.258 | 10.067 | 1.867 | 1.83 |
| 64 | pt | repeat | 43 | 2 | 0.392 | 1.942 | 1 | 16518.977 | 21.258 | 10.239 | 0 | 0 |
| 128 | native | cold | 45 | 0 | 65.232 | 69.835 | 124793.2 | 0 | 21.625 | 9.771 | 0.0 | 0.0 |
| 128 | native | repeat | 44 | 1 | 0.668 | 1.936 | 1 | 124709.318 | 21.625 | 9.941 | 0 | 0 |
| 128 | pt | cold | 45 | 0 | 10.915 | 12.329 | 16566.511 | 0 | 21.625 | 9.773 | 3.532 | 3.493 |
| 128 | pt | repeat | 43 | 2 | 0.411 | 2.065 | 1 | 16582.953 | 21.625 | 9.942 | 0 | 0 |

| K | Task | Recall group | N | Mean recall | Accuracy |
|---|---|---|---:|---:|---:|
| 64 | synth:S2_multikey | all | 5 | 1.0 | 0.8 |
| 64 | synth:S2_multikey | all_hit | 5 | 1.0 | 0.8 |
| 64 | synth:S2_multikey | miss | 0 | None | None |
| 64 | synth:S2_multivalue | all | 5 | 1.0 | 0.8 |
| 64 | synth:S2_multivalue | all_hit | 5 | 1.0 | 0.8 |
| 64 | synth:S2_multivalue | miss | 0 | None | None |
| 64 | babilong:qa1 | all | 5 | 0.7066666666666667 | 0.6 |
| 64 | babilong:qa1 | all_hit | 1 | 1.0 | 0.0 |
| 64 | babilong:qa1 | miss | 4 | 0.6333333333333333 | 0.75 |
| 64 | babilong:qa2 | all | 5 | 0.4148051948051948 | 0.4 |
| 64 | babilong:qa2 | all_hit | 0 | None | None |
| 64 | babilong:qa2 | miss | 5 | 0.4148051948051948 | 0.4 |
| 64 | babilong:qa3 | all | 5 | 0.42658456486042695 | 0.2 |
| 64 | babilong:qa3 | all_hit | 0 | None | None |
| 64 | babilong:qa3 | miss | 5 | 0.42658456486042695 | 0.2 |
| 64 | babilong:qa4 | all | 5 | 1.0 | 0.4 |
| 64 | babilong:qa4 | all_hit | 5 | 1.0 | 0.4 |
| 64 | babilong:qa4 | miss | 0 | None | None |
| 64 | babilong:qa5 | all | 5 | 0.5854116059379217 | 1.0 |
| 64 | babilong:qa5 | all_hit | 0 | None | None |
| 64 | babilong:qa5 | miss | 5 | 0.5854116059379217 | 1.0 |
| 64 | code:CR1 | all | 5 | 1.0 | 1.0 |
| 64 | code:CR1 | all_hit | 5 | 1.0 | 1.0 |
| 64 | code:CR1 | miss | 0 | None | None |
| 64 | code:CR2@a2 | all | 5 | 0.7 | 0.4 |
| 64 | code:CR2@a2 | all_hit | 2 | 1.0 | 1.0 |
| 64 | code:CR2@a2 | miss | 3 | 0.5 | 0.0 |
| 128 | synth:S2_multikey | all | 5 | 1.0 | 0.6 |
| 128 | synth:S2_multikey | all_hit | 5 | 1.0 | 0.6 |
| 128 | synth:S2_multikey | miss | 0 | None | None |
| 128 | synth:S2_multivalue | all | 5 | 1.0 | 0.4 |
| 128 | synth:S2_multivalue | all_hit | 5 | 1.0 | 0.4 |
| 128 | synth:S2_multivalue | miss | 0 | None | None |
| 128 | babilong:qa1 | all | 5 | 0.5333333333333333 | 0.8 |
| 128 | babilong:qa1 | all_hit | 0 | None | None |
| 128 | babilong:qa1 | miss | 5 | 0.5333333333333333 | 0.8 |
| 128 | babilong:qa2 | all | 5 | 0.2625974025974026 | 0.0 |
| 128 | babilong:qa2 | all_hit | 0 | None | None |
| 128 | babilong:qa2 | miss | 5 | 0.2625974025974026 | 0.0 |
| 128 | babilong:qa3 | all | 5 | 0.3063273125342091 | 0.8 |
| 128 | babilong:qa3 | all_hit | 0 | None | None |
| 128 | babilong:qa3 | miss | 5 | 0.3063273125342091 | 0.8 |
| 128 | babilong:qa4 | all | 5 | 1.0 | 0.2 |
| 128 | babilong:qa4 | all_hit | 5 | 1.0 | 0.2 |
| 128 | babilong:qa4 | miss | 0 | None | None |
| 128 | babilong:qa5 | all | 5 | 0.5592879256965945 | 0.8 |
| 128 | babilong:qa5 | all_hit | 0 | None | None |
| 128 | babilong:qa5 | miss | 5 | 0.5592879256965945 | 0.8 |
| 128 | code:CR1 | all | 5 | 1.0 | 1.0 |
| 128 | code:CR1 | all_hit | 5 | 1.0 | 1.0 |
| 128 | code:CR1 | miss | 0 | None | None |
| 128 | code:CR2@a2 | all | 5 | 0.9 | 0.8 |
| 128 | code:CR2@a2 | all_hit | 4 | 1.0 | 1.0 |
| 128 | code:CR2@a2 | miss | 1 | 0.5 | 0.0 |
