# D6c · Gemma inside its native window

**H16 — Supported.** The primary endpoint is the equal-task cold accuracy difference at 128K. Only a strictly positive lower 95% bound demonstrates superiority. Intervals spanning zero leave direction uncertain. The 97.5% interval gives the conservative sensitivity check. The 64K panel is descriptive.

Gemma 3 12B IT with Q6_K weights and Q8_0 keys and values uses its native local/global attention in both arms. N0-G sees every formatted token. P-T selects a 16,384-token budget. CR2 remains in the nine-task panel despite the E28 floor miss. The G6 subset excludes it. Document resampling uses 10,000 draws with seed 0 within task and repository, keeping shared code questions together.

Attempts by outcome {'ok': 1440}. [Audit](../results/E30_native/audit.csv) · [Input IDs and exclusions](../results/E30_native/manifest.json) · [Lengths and pins](../results/E30_native/freeze.json) · [Loads](../results/E30_native/loads.jsonl)

## Finding and scope

On 360 paired 128K questions, P-T answered 202 correctly and full-input Gemma answered 119. The equal-task difference was +23.06 percentage points (95% paired interval +17.50 to +28.61, 97.5% interval +16.67 to +29.17). This meets H16 on cold accuracy alone. At 64K the descriptive gain was 10.28 points (5.00 to 15.56). The largest 128K gain was on S2 multivalue (+55 points). qa2 remained at 12.5% in both arms. CR2 rose from 17.5% to 30%, but its interval reaches zero. Individual task intervals are descriptive. This is evidence for selection on this panel with this reader and seed. It does not establish general context extension or isolate an architectural cause.

At 128K, mean logical prompt size fell by 108,575 tokens and mean synchronized cold latency fell by 55.07 seconds including fresh ingestion. Both paired intervals exclude zero. Valid repeated queries saved only 0.183 seconds on average at 128K. At 64K the warm interval includes both gains and losses. These are conditional comparisons. All 1,440 repeats reused prompt positions, but 103 changed output tokens, including 78 on CR2. Requiring matching output in both arms left 322 paired repeats at 64K and 317 at 128K. The per-arm latency tails below use each arm's own valid subset. Reusing an index across code questions is an amortization estimate, not a measured cold speedup.

P-T answered 129/177 correctly when every annotated span was retained at 128K and 73/183 otherwise. At 64K the counts were 146/200 and 71/160. These groups mix tasks and difficulty. Recall is associated with accuracy but this comparison cannot identify a causal effect. All 400 BABILong IDs had appeared in E20. Benchmark lengths including reserve ranged from 56,927 to 63,987 and 109,967 to 126,667. Generated examples ranged from 62,672 to 65,531 and 126,017 to 131,067. Median [source bytes](../results/E30_native/pages.json) per question were 253,880 and 511,964. D-041 uses 32 nominal text pages with sentence snapping. Code uses variable page costs.

## Verification and compute

The [pilot prefix](../results/E30_native/pilot_audit/prefix.json) is intact. All 36 cells have 40 distinct cold successes in the frozen order, split 20/20 first. No failed attempts, missing rows, retries or truncated inputs. The first 180 rows used d99b9be and the remaining 1,260 used b5e7434 under one signature. The [ledger](../results/E30_native/clock.json) charged 12.18 of 24 GPU-hours. The console forecast reprints pilot averages. All tables here use the full journal.

[Logical compute](../results/E30_native/compute.json) averaged 1.770 versus 0.493 PFLOP per cold question at 64K and 4.056 versus 0.568 at 128K (native versus paged). The [estimator](../scripts/d6c_cost.py) uses twice the GGUF parameter count per prompt and output token, plus four times query width per causal pair across eight global and forty local layers with span 1,024. P-T adds twice the embedder parameter count per source token. These estimates omit retrieval overhead and kernel effects. Wall times include selection.

## Cold accuracy

| K | Task | Pairs | N0-G | P-T | P-T minus N0-G | 95% | 97.5% | Savings |
|---|---|---:|---:|---:|---:|---|---|---:|
| 64 | synth:S2_multikey | 40 | 0.5500 | 0.7500 | +0.2000 | [0.0500, 0.3500] | [0.0250, 0.3750] | — |
| 64 | synth:S2_multivalue | 40 | 0.3750 | 0.8000 | +0.4250 | [0.2250, 0.6250] | [0.2000, 0.6500] | — |
| 64 | babilong:qa1 | 40 | 0.4250 | 0.5250 | +0.1000 | [-0.0750, 0.2750] | [-0.1000, 0.3000] | — |
| 64 | babilong:qa2 | 40 | 0.2500 | 0.2750 | +0.0250 | [-0.1500, 0.2250] | [-0.1750, 0.2500] | — |
| 64 | babilong:qa3 | 40 | 0.3500 | 0.3250 | -0.0250 | [-0.2000, 0.1500] | [-0.2250, 0.1750] | — |
| 64 | babilong:qa4 | 40 | 0.4000 | 0.5500 | +0.1500 | [0.0000, 0.3000] | [-0.0250, 0.3250] | — |
| 64 | babilong:qa5 | 40 | 0.7500 | 0.7750 | +0.0250 | [-0.0750, 0.1250] | [-0.1000, 0.1500] | — |
| 64 | code:CR1 | 40 | 0.9000 | 1.0000 | +0.1000 | [0.0250, 0.1750] | [0.0250, 0.2000] | — |
| 64 | code:CR2@a2 | 40 | 0.5000 | 0.4250 | -0.0750 | [-0.2250, 0.0750] | [-0.2500, 0.1000] | — |
| 64 | panel | 360 | 0.5000 | 0.6028 | +0.1028 | [0.0500, 0.1556] | [0.0444, 0.1639] | — |
| 64 | G6 | 320 | 0.5000 | 0.6250 | +0.1250 | [0.0719, 0.1812] | [0.0625, 0.1875] | — |
| 128 | synth:S2_multikey | 40 | 0.4500 | 0.8250 | +0.3750 | [0.2000, 0.5500] | [0.1750, 0.5750] | — |
| 128 | synth:S2_multivalue | 40 | 0.0500 | 0.6000 | +0.5500 | [0.3750, 0.7250] | [0.3500, 0.7500] | — |
| 128 | babilong:qa1 | 40 | 0.2500 | 0.5500 | +0.3000 | [0.1000, 0.5000] | [0.0750, 0.5250] | — |
| 128 | babilong:qa2 | 40 | 0.1250 | 0.1250 | +0.0000 | [-0.1000, 0.1000] | [-0.1000, 0.1000] | — |
| 128 | babilong:qa3 | 40 | 0.2750 | 0.3250 | +0.0500 | [-0.1500, 0.2500] | [-0.1750, 0.2750] | — |
| 128 | babilong:qa4 | 40 | 0.3250 | 0.6000 | +0.2750 | [0.1000, 0.4500] | [0.1000, 0.4750] | — |
| 128 | babilong:qa5 | 40 | 0.7250 | 0.7750 | +0.0500 | [-0.1250, 0.2250] | [-0.1500, 0.2500] | — |
| 128 | code:CR1 | 40 | 0.6000 | 0.9500 | +0.3500 | [0.2250, 0.4750] | [0.2250, 0.5000] | — |
| 128 | code:CR2@a2 | 40 | 0.1750 | 0.3000 | +0.1250 | [0.0000, 0.2500] | [0.0000, 0.2750] | — |
| 128 | panel | 360 | 0.3306 | 0.5611 | +0.2306 | [0.1750, 0.2861] | [0.1667, 0.2917] | — |
| 128 | G6 | 320 | 0.3500 | 0.5938 | +0.2438 | [0.1844, 0.3031] | [0.1750, 0.3094] | — |

![Cold accuracy](../results/E30_native/score.png)

[Source rows](../results/E30_native/runs.jsonl) paired on example and document. [Estimates](../results/E30_native/contrasts.csv) filtered to score.

At 128K this estimate is higher for P-T.

## Logical prompt tokens

| K | Task | Pairs | N0-G | P-T | P-T minus N0-G | 95% | 97.5% | Savings |
|---|---|---:|---:|---:|---:|---|---|---:|
| 64 | synth:S2_multikey | 40 | 64759.1500 | 16515.8750 | -48243.2750 | [-48408.6525, -48056.9744] | [-48428.9013, -48025.0453] | 74.50% |
| 64 | synth:S2_multivalue | 40 | 64892.7000 | 16535.8500 | -48356.8500 | [-48486.8538, -48220.3956] | [-48504.0253, -48199.7984] | 74.52% |
| 64 | babilong:qa1 | 40 | 61373.7000 | 16599.5250 | -44774.1750 | [-45125.5781, -44406.7094] | [-45164.2506, -44350.7081] | 72.95% |
| 64 | babilong:qa2 | 40 | 61593.4000 | 16654.2250 | -44939.1750 | [-45294.9362, -44551.0681] | [-45342.6297, -44498.1944] | 72.96% |
| 64 | babilong:qa3 | 40 | 61208.1000 | 16701.9250 | -44506.1750 | [-44880.4019, -44110.6419] | [-44926.7278, -44049.5134] | 72.71% |
| 64 | babilong:qa4 | 40 | 61158.4000 | 16590.1000 | -44568.3000 | [-44980.2525, -44136.5488] | [-45028.7084, -44069.2937] | 72.87% |
| 64 | babilong:qa5 | 40 | 61105.6000 | 16643.3000 | -44462.3000 | [-44862.4356, -44028.5156] | [-44909.7622, -43960.2444] | 72.76% |
| 64 | code:CR1 | 40 | 63210.5000 | 16230.3250 | -46980.1750 | [-47087.1263, -46875.6744] | [-47101.5753, -46861.4969] | 74.32% |
| 64 | code:CR2@a2 | 40 | 63227.4500 | 16280.8500 | -46946.6000 | [-47058.5500, -46838.6481] | [-47073.5547, -46823.0000] | 74.25% |
| 64 | panel | 360 | 62503.2222 | 16527.9972 | -45975.2250 | [-46077.6331, -45868.7293] | [-46091.3029, -45854.6469] | 73.56% |
| 64 | G6 | 320 | 62412.6937 | 16558.8906 | -45853.8031 | [-45965.2341, -45737.1098] | [-45979.5482, -45719.1504] | 73.47% |
| 128 | synth:S2_multikey | 40 | 129508.4250 | 16535.4000 | -112973.0250 | [-113302.4781, -112631.5500] | [-113347.7553, -112577.0728] | 87.23% |
| 128 | synth:S2_multivalue | 40 | 129574.2000 | 16539.1000 | -113035.1000 | [-113315.6056, -112741.2900] | [-113354.5359, -112703.0722] | 87.24% |
| 128 | babilong:qa1 | 40 | 122162.0500 | 16636.5000 | -105525.5500 | [-106446.8644, -104464.1712] | [-106566.3047, -104306.5809] | 86.38% |
| 128 | babilong:qa2 | 40 | 122269.1000 | 16681.6250 | -105587.4750 | [-106292.1906, -104882.3481] | [-106390.5559, -104771.7953] | 86.36% |
| 128 | babilong:qa3 | 40 | 122280.1500 | 16705.9750 | -105574.1750 | [-106346.7000, -104711.9506] | [-106459.5194, -104568.2734] | 86.34% |
| 128 | babilong:qa4 | 40 | 122212.0500 | 16608.4250 | -105603.6250 | [-106353.4531, -104788.7194] | [-106468.4516, -104665.7956] | 86.41% |
| 128 | babilong:qa5 | 40 | 122480.6750 | 16657.2750 | -105823.4000 | [-106452.3837, -105185.4631] | [-106547.0100, -105107.9419] | 86.40% |
| 128 | code:CR1 | 40 | 127742.9500 | 16215.5000 | -111527.4500 | [-111698.1006, -111344.9413] | [-111722.1544, -111320.3244] | 87.31% |
| 128 | code:CR2@a2 | 40 | 127759.4250 | 16232.0000 | -111527.4250 | [-111702.6019, -111343.0494] | [-111727.7522, -111322.3722] | 87.29% |
| 128 | panel | 360 | 125109.8917 | 16534.6444 | -108575.2472 | [-108784.7839, -108364.7375] | [-108811.5561, -108330.1872] | 86.78% |
| 128 | G6 | 320 | 124778.7000 | 16572.4750 | -108206.2250 | [-108437.9008, -107972.6340] | [-108469.4589, -107935.0199] | 86.72% |

![Logical prompt tokens](../results/E30_native/prompt.png)

[Source rows](../results/E30_native/runs.jsonl) paired on example and document. [Estimates](../results/E30_native/contrasts.csv) filtered to prompt.

At 128K this estimate is lower for P-T.

## Cold seconds including ingestion

| K | Task | Pairs | N0-G | P-T | P-T minus N0-G | 95% | 97.5% | Savings |
|---|---|---:|---:|---:|---:|---|---|---:|
| 64 | synth:S2_multikey | 40 | 29.3872 | 9.0360 | -20.3512 | [-20.4479, -20.2426] | [-20.4597, -20.2246] | 69.25% |
| 64 | synth:S2_multivalue | 40 | 29.8877 | 9.4724 | -20.4152 | [-20.4953, -20.3279] | [-20.5066, -20.3139] | 68.31% |
| 64 | babilong:qa1 | 40 | 27.6703 | 8.9627 | -18.7076 | [-18.8796, -18.5276] | [-18.9002, -18.4985] | 67.61% |
| 64 | babilong:qa2 | 40 | 27.7292 | 8.9299 | -18.7993 | [-18.9781, -18.6097] | [-19.0029, -18.5851] | 67.80% |
| 64 | babilong:qa3 | 40 | 27.5984 | 9.0202 | -18.5781 | [-18.7639, -18.3809] | [-18.7917, -18.3519] | 67.32% |
| 64 | babilong:qa4 | 40 | 27.3804 | 8.8022 | -18.5782 | [-18.7752, -18.3734] | [-18.7963, -18.3396] | 67.85% |
| 64 | babilong:qa5 | 40 | 27.3600 | 8.8304 | -18.5296 | [-18.7227, -18.3163] | [-18.7454, -18.2866] | 67.73% |
| 64 | code:CR1 | 40 | 28.5694 | 8.5019 | -20.0675 | [-20.1448, -19.9915] | [-20.1557, -19.9809] | 70.24% |
| 64 | code:CR2@a2 | 40 | 32.2704 | 13.7491 | -18.5213 | [-19.8345, -17.1173] | [-19.9945, -16.8557] | 57.39% |
| 64 | panel | 360 | 28.6503 | 9.4783 | -19.1720 | [-19.3255, -19.0088] | [-19.3455, -18.9835] | 66.92% |
| 64 | G6 | 320 | 28.1978 | 8.9445 | -19.2533 | [-19.3085, -19.1952] | [-19.3165, -19.1861] | 68.28% |
| 128 | synth:S2_multikey | 40 | 69.0651 | 11.1292 | -57.9359 | [-58.2309, -57.6630] | [-58.2802, -57.6239] | 83.89% |
| 128 | synth:S2_multivalue | 40 | 69.4741 | 11.6195 | -57.8546 | [-58.1341, -57.5811] | [-58.1684, -57.5374] | 83.28% |
| 128 | babilong:qa1 | 40 | 64.0093 | 10.9780 | -53.0313 | [-53.6259, -52.3576] | [-53.6973, -52.2600] | 82.85% |
| 128 | babilong:qa2 | 40 | 64.0790 | 10.9177 | -53.1612 | [-53.6372, -52.6827] | [-53.6987, -52.6185] | 82.96% |
| 128 | babilong:qa3 | 40 | 64.1133 | 10.9874 | -53.1258 | [-53.6253, -52.5632] | [-53.7000, -52.4669] | 82.86% |
| 128 | babilong:qa4 | 40 | 63.8421 | 10.7965 | -53.0456 | [-53.5366, -52.5137] | [-53.6085, -52.4322] | 83.09% |
| 128 | babilong:qa5 | 40 | 64.0068 | 10.7795 | -53.2272 | [-53.6323, -52.8142] | [-53.6925, -52.7593] | 83.16% |
| 128 | code:CR1 | 40 | 67.6277 | 10.2559 | -57.3718 | [-57.4939, -57.2418] | [-57.5108, -57.2244] | 84.83% |
| 128 | code:CR2@a2 | 40 | 72.6110 | 15.7027 | -56.9083 | [-58.9841, -54.8351] | [-59.3191, -54.5594] | 78.37% |
| 128 | panel | 360 | 66.5365 | 11.4629 | -55.0735 | [-55.3457, -54.8034] | [-55.3881, -54.7634] | 82.77% |
| 128 | G6 | 320 | 65.7772 | 10.9330 | -54.8442 | [-54.9984, -54.6889] | [-55.0194, -54.6652] | 83.38% |

![Cold seconds including ingestion](../results/E30_native/cold_s.png)

[Source rows](../results/E30_native/runs.jsonl) paired on example and document. [Estimates](../results/E30_native/contrasts.csv) filtered to cold_s.

At 128K this estimate is lower for P-T.

## Valid paired repeat seconds

| K | Task | Pairs | N0-G | P-T | P-T minus N0-G | 95% | 97.5% | Savings |
|---|---|---:|---:|---:|---:|---|---|---:|
| 64 | synth:S2_multikey | 39 | 0.4509 | 0.3823 | -0.0686 | [-0.0803, -0.0548] | [-0.0820, -0.0524] | 15.21% |
| 64 | synth:S2_multivalue | 36 | 0.8774 | 0.8423 | -0.0351 | [-0.0791, 0.0083] | [-0.0849, 0.0141] | 4.00% |
| 64 | babilong:qa1 | 37 | 0.5019 | 0.4180 | -0.0839 | [-0.0972, -0.0687] | [-0.0988, -0.0664] | 16.72% |
| 64 | babilong:qa2 | 39 | 0.4486 | 0.3951 | -0.0535 | [-0.0718, -0.0338] | [-0.0741, -0.0310] | 11.93% |
| 64 | babilong:qa3 | 40 | 0.5039 | 0.4422 | -0.0617 | [-0.0766, -0.0443] | [-0.0783, -0.0418] | 12.25% |
| 64 | babilong:qa4 | 38 | 0.3255 | 0.2787 | -0.0468 | [-0.0604, -0.0314] | [-0.0622, -0.0286] | 14.38% |
| 64 | babilong:qa5 | 40 | 0.3215 | 0.2786 | -0.0428 | [-0.0548, -0.0288] | [-0.0561, -0.0266] | 13.32% |
| 64 | code:CR1 | 40 | 0.4003 | 0.3542 | -0.0461 | [-0.0564, -0.0350] | [-0.0578, -0.0336] | 11.52% |
| 64 | code:CR2@a2 | 13 | 3.6585 | 4.5103 | +0.8518 | [-0.7709, 2.8692] | [-0.8883, 3.1883] | -23.28% |
| 64 | panel | 322 | 0.8320 | 0.8780 | +0.0459 | [-0.1348, 0.2698] | [-0.1480, 0.3047] | -5.52% |
| 64 | G6 | 309 | 0.4787 | 0.4239 | -0.0548 | [-0.0621, -0.0476] | [-0.0630, -0.0464] | 11.45% |
| 128 | synth:S2_multikey | 40 | 0.6914 | 0.4522 | -0.2392 | [-0.2568, -0.2201] | [-0.2588, -0.2177] | 34.60% |
| 128 | synth:S2_multivalue | 37 | 1.0428 | 0.9115 | -0.1313 | [-0.2304, -0.0020] | [-0.2395, 0.0249] | 12.59% |
| 128 | babilong:qa1 | 36 | 0.6816 | 0.4771 | -0.2045 | [-0.2301, -0.1793] | [-0.2339, -0.1753] | 30.01% |
| 128 | babilong:qa2 | 37 | 0.6689 | 0.4400 | -0.2289 | [-0.2488, -0.2065] | [-0.2516, -0.2029] | 34.21% |
| 128 | babilong:qa3 | 39 | 0.7227 | 0.5180 | -0.2047 | [-0.2262, -0.1818] | [-0.2291, -0.1788] | 28.32% |
| 128 | babilong:qa4 | 38 | 0.5392 | 0.3212 | -0.2179 | [-0.2384, -0.1960] | [-0.2417, -0.1926] | 40.42% |
| 128 | babilong:qa5 | 40 | 0.5253 | 0.3365 | -0.1888 | [-0.2068, -0.1686] | [-0.2090, -0.1656] | 35.94% |
| 128 | code:CR1 | 40 | 0.5879 | 0.4131 | -0.1748 | [-0.1909, -0.1583] | [-0.1927, -0.1560] | 29.73% |
| 128 | code:CR2@a2 | 10 | 3.4244 | 3.3703 | -0.0540 | [-0.5174, 0.4158] | [-0.5909, 0.4955] | 1.58% |
| 128 | panel | 317 | 0.9871 | 0.8044 | -0.1827 | [-0.2363, -0.1274] | [-0.2450, -0.1189] | 18.51% |
| 128 | G6 | 307 | 0.6825 | 0.4837 | -0.1988 | [-0.2133, -0.1815] | [-0.2152, -0.1784] | 29.12% |

![Valid paired repeat seconds](../results/E30_native/warm_s.png)

[Source rows](../results/E30_native/runs.jsonl) paired on example and document. [Estimates](../results/E30_native/contrasts.csv) filtered to warm_s.

At 128K this estimate is lower for P-T.

## Evidence and system cost

[Recall and conditional accuracy](../results/E30_native/recall.csv) · [Detailed timing, memory and failures](../results/E30_native/costs.csv)

Recall groups are descriptive. Repeats require identical output tokens and positive cache reuse. Missing or invalid repeats do not change cold scores. A paired warm interval is omitted if a resample has no valid pairs. Ingestion amortization divides cutting plus embedding time by actual questions on that document. This is an estimate. Each measured cold query pays full cost. TTFT in the cost file starts at server submission. FLOPs are unmeasured.

| K | Arm | Regime | Valid | Excluded | Median s | p95 s | Mean prefill | Mean cached | Peak GiB | Host GiB | Index s | Amortized s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | native | cold | 360 | 0 | 28.244 | 31.839 | 62503.222 | 0 | 21.825 | 11.479 | 0.0 | 0.0 |
| 64 | native | repeat | 336 | 24 | 0.454 | 2.609 | 1 | 62462.875 | 21.711 | 11.674 | 0 | 0 |
| 64 | pt | cold | 360 | 0 | 8.977 | 12.127 | 16527.997 | 0 | 21.711 | 12.037 | 1.864 | 1.825 |
| 64 | pt | repeat | 336 | 24 | 0.383 | 2.845 | 1.012 | 16538.161 | 21.681 | 11.666 | 0 | 0 |
| 128 | native | cold | 360 | 0 | 65.943 | 71.766 | 125109.892 | 0 | 22.394 | 11.343 | 0.0 | 0.0 |
| 128 | native | repeat | 332 | 28 | 0.668 | 2.444 | 1 | 124997.464 | 21.723 | 12.335 | 0 | 0 |
| 128 | pt | cold | 360 | 0 | 10.968 | 13.804 | 16534.644 | 0 | 22.375 | 12.589 | 3.577 | 3.525 |
| 128 | pt | repeat | 333 | 27 | 0.445 | 2.321 | 1.012 | 16550.114 | 22.375 | 12.703 | 0 | 0 |

| K | Task | Recall group | N | Mean recall | Accuracy |
|---|---|---|---:|---:|---:|
| 64 | synth:S2_multikey | all | 40 | 1.0 | 0.75 |
| 64 | synth:S2_multikey | all_hit | 40 | 1.0 | 0.75 |
| 64 | synth:S2_multikey | miss | 0 | None | None |
| 64 | synth:S2_multivalue | all | 40 | 1.0 | 0.8 |
| 64 | synth:S2_multivalue | all_hit | 40 | 1.0 | 0.8 |
| 64 | synth:S2_multivalue | miss | 0 | None | None |
| 64 | babilong:qa1 | all | 40 | 0.67125 | 0.525 |
| 64 | babilong:qa1 | all_hit | 9 | 1.0 | 0.4444444444444444 |
| 64 | babilong:qa1 | miss | 31 | 0.5758064516129032 | 0.5483870967741935 |
| 64 | babilong:qa2 | all | 40 | 0.4314260739260739 | 0.275 |
| 64 | babilong:qa2 | all_hit | 1 | 1.0 | 0.0 |
| 64 | babilong:qa2 | miss | 39 | 0.4168472553087938 | 0.28205128205128205 |
| 64 | babilong:qa3 | all | 40 | 0.44718668245675036 | 0.325 |
| 64 | babilong:qa3 | all_hit | 0 | None | None |
| 64 | babilong:qa3 | miss | 40 | 0.44718668245675036 | 0.325 |
| 64 | babilong:qa4 | all | 40 | 0.975 | 0.55 |
| 64 | babilong:qa4 | all_hit | 38 | 1.0 | 0.5263157894736842 |
| 64 | babilong:qa4 | miss | 2 | 0.5 | 1.0 |
| 64 | babilong:qa5 | all | 40 | 0.664229519405603 | 0.775 |
| 64 | babilong:qa5 | all_hit | 4 | 1.0 | 0.75 |
| 64 | babilong:qa5 | miss | 36 | 0.6269216882284477 | 0.7777777777777778 |
| 64 | code:CR1 | all | 40 | 1.0 | 1.0 |
| 64 | code:CR1 | all_hit | 40 | 1.0 | 1.0 |
| 64 | code:CR1 | miss | 0 | None | None |
| 64 | code:CR2@a2 | all | 40 | 0.8645833333333334 | 0.425 |
| 64 | code:CR2@a2 | all_hit | 28 | 1.0 | 0.6071428571428571 |
| 64 | code:CR2@a2 | miss | 12 | 0.5486111111111112 | 0.0 |
| 128 | synth:S2_multikey | all | 40 | 1.0 | 0.825 |
| 128 | synth:S2_multikey | all_hit | 40 | 1.0 | 0.825 |
| 128 | synth:S2_multikey | miss | 0 | None | None |
| 128 | synth:S2_multivalue | all | 40 | 1.0 | 0.6 |
| 128 | synth:S2_multivalue | all_hit | 40 | 1.0 | 0.6 |
| 128 | synth:S2_multivalue | miss | 0 | None | None |
| 128 | babilong:qa1 | all | 40 | 0.5641666666666667 | 0.55 |
| 128 | babilong:qa1 | all_hit | 6 | 1.0 | 0.3333333333333333 |
| 128 | babilong:qa1 | miss | 34 | 0.4872549019607843 | 0.5882352941176471 |
| 128 | babilong:qa2 | all | 40 | 0.31172261766011766 | 0.125 |
| 128 | babilong:qa2 | all_hit | 0 | None | None |
| 128 | babilong:qa2 | miss | 40 | 0.31172261766011766 | 0.125 |
| 128 | babilong:qa3 | all | 40 | 0.3195237247415287 | 0.325 |
| 128 | babilong:qa3 | all_hit | 0 | None | None |
| 128 | babilong:qa3 | miss | 40 | 0.3195237247415287 | 0.325 |
| 128 | babilong:qa4 | all | 40 | 0.9375 | 0.6 |
| 128 | babilong:qa4 | all_hit | 35 | 1.0 | 0.5428571428571428 |
| 128 | babilong:qa4 | miss | 5 | 0.5 | 1.0 |
| 128 | babilong:qa5 | all | 40 | 0.5601502351277893 | 0.775 |
| 128 | babilong:qa5 | all_hit | 2 | 1.0 | 1.0 |
| 128 | babilong:qa5 | miss | 38 | 0.5370002475029361 | 0.7631578947368421 |
| 128 | code:CR1 | all | 40 | 0.925 | 0.95 |
| 128 | code:CR1 | all_hit | 37 | 1.0 | 1.0 |
| 128 | code:CR1 | miss | 3 | 0.0 | 0.3333333333333333 |
| 128 | code:CR2@a2 | all | 40 | 0.70625 | 0.3 |
| 128 | code:CR2@a2 | all_hit | 17 | 1.0 | 0.7058823529411765 |
| 128 | code:CR2@a2 | miss | 23 | 0.4891304347826087 | 0.0 |
