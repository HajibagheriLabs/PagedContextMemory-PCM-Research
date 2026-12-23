# D6b · Transfer to GLM

**H15 failed.** Both readers reached 256K on S1. Only Qwen reached 256K on S2. All four paired advantages over truncation were positive at both confidence levels. The missing condition was continuous retention of GLM’s S2 accuracy. The 256K comparison alone would have hidden that failure.

## What transferred

| Reader | Family | 8K native | Required | 16K P-T | 32K | 64K | 128K | 256K | 256K M0 | Gain in points [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GLM | S1 | 100 | 90 | 100 | 100 | 100 | 100 | 100 | 10 | +90 [80, 97.5] |
| GLM | S2 | 95 | 85.5 | 62.5 | 60 | 71.25 | 66.25 | 61.25 | 3.75 | +57.5 [45, 68.75] |
| Qwen | S1 | 100 | 90 | 100 | 100 | 100 | 100 | 100 | 10 | +90 [80, 97.5] |
| Qwen | S2 | 97.5 | 87.75 | 97.5 | 95 | 93.75 | 100 | 97.5 | 5 | +92.5 [86.25, 97.5] |

Accuracy is in percent. S1 has 40 pairs per reader and length. S2 averages multi-key and multi-value with 40 pairs each. Both 32K-native readers used Q6_K weights, Q8_0 keys and values, and no YaRN. P-T selected pages at every tested length with B = 16,384. M0 retained the final native window after allowing for formatting and generation. The comparison at 256K therefore measures selection against truncation. The full source was never passed to a 256K dense reader.

Each point must reach the larger of the absolute floor and 90% of that reader’s native 8K reference. GLM S2 first missed at 16K, leaving 8K as its last qualifying point. At 16K and 32K even native GLM scored only 63.75% and 46.25% on S2. The early decline also occurs without selection. Qwen native S2 scored 98.75% and 96.25% respectively. These are distinct samples by length, so the curves alone cannot isolate a causal effect of length.

Across 10,000 bootstrap draws, both S1 curves always reached 256K. GLM S2 first missed at 16K in every draw. Qwen S2 reached 256K in 95.90% of draws, first missing at 32K in 0.76% and 64K in 3.34%. Perfect observed S1 scores make the empirical reach distribution degenerate. They do not establish perfect population accuracy.

## Where the errors occurred

At 256K, P-T retained every annotated S2 span in both readers. GLM scored 70% on multi-key and 52.5% on multi-value. Forcing recall left the family average at 61.25%, while supplying evidence alone raised it to 100%. This pattern is consistent with difficulty using evidence amid distractors. Missing annotated pages cannot explain these particular misses.

![Accuracy with selected, forced and evidence-only inputs](../results/E29_transfer/diagnostics.png)

CR2 shows a different pattern. Qwen retained all required evidence on 6 of 40 questions, solved those six and missed all other questions. Forced recall raised its score from 15% to 95%. GLM solved none, including the seven complete-evidence cases, and reached only 15% with forced recall. Both scored 100% with evidence alone. On BABILong qa2 and qa3 neither reader retained all spans on any 256K example. Prior no-context anomalies and reuse of previously evaluated BABILong examples limit interpretation.

Both H7 breadth checks failed on this five-family panel. GLM reached 256K on one family and Qwen on two. The weaker criterion requires three including BABILong and a code family, and the stronger requires all five. These results support transfer of single-key retrieval on the tested panel only.

## Resource and integrity audit

At 256K P-T used 49.29–49.41% fewer prompt tokens than M0 across the four primary comparisons. Indexing cost about 7.6 seconds per cold query. Including this cost, GLM saved 0.590 s on S1 and 0.243 s on S2. Qwen took 0.396 s and 0.447 s longer respectively. The paired 95% intervals for P-T minus M0 in seconds were [−0.761, −0.427], [−0.360, −0.144], [+0.301, +0.485] and [+0.354, +0.522] in that order. Token and timing differences do not enter H15.

All 280 cells contained 40 successful cold answers. The 11,200 successes include the pilot. Three failed attempts were retried and remain in the journal. All scores were recomputed. The 1,600 native and M0 cold pairs at 16K and 32K agreed on output tokens. The ledger charged 36.48 of 48 GPU-hours with peak device use of 18.15 GiB. GLM and Qwen reached their generation limits 78 and 48 times. No cold prediction was empty.

Only 4,969 GLM and 5,176 Qwen repeats out of 5,600 each qualified for warm timing. These exclude the short Qwen stream in D-088. Valid warm timing describes a selected subset. Cold timing includes a fresh index for each paged question. No index reuse across questions is assumed.

## Methods and detailed estimates

H15 requires all four reach tests and four positive paired lower bounds at 256K. Joint result False. Two-claim sensitivity False.

Only S1 and S2 enter this conjunction. Historical Q8 weights are excluded. The contrasts are within reader. The grid records nominal source lengths. See lengths.json for the actual counts and manifest.json for exclusions.

![Native and paged accuracy](../results/E29_transfer/reach.png)

Intervals use 10,000 paired document draws with seed 0 and fixed task weights. Code pairs share repository-stratified draws. First-failure frequencies in summary.json recompute the reference threshold on each draw. Intervals condition on this sample design. The H7 breadth readings apply to the five frozen families. Treat BABILong breadth descriptively because of E28 no-context flags.

## glm4_9b_0414_q6kv8

H7 weak False. H7 strong False.

| Family | 8K | Threshold | Last passing K | First miss K | Reach | Positive lower 95% | Positive lower 97.5% |
|---|---:|---:|---:|---:|---|---|---|
| S1 | 100.00% | 90.00% | 256 | None | True | True | True |
| S2 | 95.00% | 85.50% | 8 | 16 | False | True | True |
| BABILong | 60.00% | 54.00% | 8 | 16 | False | True | True |
| CR1 | 100.00% | 90.00% | 128 | 256 | False | True | True |
| CR2 | 80.00% | 72.00% | 8 | 16 | False | False | False |

### 256K paired differences

P-T minus comparator. Savings use one minus the ratio of means. Cold time includes document processing, indexing, selection and decoding.

| Group | Comparator | n | Accuracy difference [95%] | 97.5% interval | Prompt saving | Cold seconds difference | Index seconds difference |
|---|---|---:|---:|---:|---:|---:|---:|
| S1 | m0 | 40 | +90.00% [+80.00%, +97.50%] | [+77.50%, +100.00%] | +49.41% | -0.590 | +7.658 |
| S1 | forced | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | -1.58% | +0.078 | -0.009 |
| S1 | evidence | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | -19977.73% | +14.419 | +7.658 |
| S2 | m0 | 80 | +57.50% [+45.00%, +68.75%] | [+43.75%, +71.25%] | +49.32% | -0.243 | +7.614 |
| S2 | forced | 80 | +0.00% [-8.75%, +8.75%] | [-10.00%, +10.00%] | -1.80% | +0.099 | -0.007 |
| S2 | evidence | 80 | -38.75% [-48.75%, -28.75%] | [-51.25%, -27.50%] | -13587.44% | +14.415 | +7.614 |
| BABILong | m0 | 200 | +22.00% [+15.00%, +28.50%] | [+14.00%, +30.00%] | +49.05% | -0.735 | +7.160 |
| BABILong | forced | 200 | -6.50% [-12.50%, -0.50%] | [-13.50%, +0.50%] | -1.31% | +0.105 | +0.003 |
| BABILong | evidence | 200 | -33.50% [-40.50%, -26.50%] | [-41.50%, -25.50%] | -4303.11% | +13.880 | +7.160 |
| CR1 | m0 | 40 | +80.00% [+67.50%, +90.00%] | [+67.50%, +92.50%] | +50.47% | -0.696 | +7.746 |
| CR1 | forced | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | +0.03% | -0.030 | -0.006 |
| CR1 | evidence | 40 | -15.00% [-25.00%, -7.50%] | [-25.00%, -5.00%] | -14356.85% | +14.505 | +7.746 |
| CR2 | m0 | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | +48.87% | -1.265 | +7.748 |
| CR2 | forced | 40 | -15.00% [-25.00%, -5.00%] | [-27.50%, -5.00%] | -0.21% | +0.868 | +0.008 |
| CR2 | evidence | 40 | -100.00% [-100.00%, -100.00%] | [-100.00%, -100.00%] | -9063.63% | +16.210 | +7.748 |
| synth:S1 | m0 | 40 | +90.00% [+80.00%, +97.50%] | [+77.50%, +100.00%] | +49.41% | -0.590 | +7.658 |
| synth:S1 | forced | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | -1.58% | +0.078 | -0.009 |
| synth:S1 | evidence | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | -19977.73% | +14.419 | +7.658 |
| synth:S2_multikey | m0 | 40 | +62.50% [+45.00%, +80.00%] | [+40.00%, +82.50%] | +49.36% | -0.320 | +7.618 |
| synth:S2_multikey | forced | 40 | +5.00% [+0.00%, +12.50%] | [+0.00%, +15.00%] | -1.93% | +0.129 | -0.011 |
| synth:S2_multikey | evidence | 40 | -30.00% [-45.00%, -15.00%] | [-47.50%, -15.00%] | -19351.20% | +14.407 | +7.618 |
| synth:S2_multivalue | m0 | 40 | +52.50% [+37.50%, +67.50%] | [+35.00%, +70.00%] | +49.29% | -0.166 | +7.609 |
| synth:S2_multivalue | forced | 40 | -5.00% [-22.50%, +12.50%] | [-25.00%, +15.00%] | -1.66% | +0.070 | -0.002 |
| synth:S2_multivalue | evidence | 40 | -47.50% [-62.50%, -32.50%] | [-65.00%, -30.00%] | -10456.94% | +14.423 | +7.609 |
| babilong:qa1 | m0 | 40 | +42.50% [+25.00%, +60.00%] | [+22.50%, +62.50%] | +49.07% | -0.801 | +7.133 |
| babilong:qa1 | forced | 40 | -2.50% [-17.50%, +12.50%] | [-20.00%, +15.00%] | -1.70% | +0.124 | -0.016 |
| babilong:qa1 | evidence | 40 | -50.00% [-65.00%, -35.00%] | [-67.50%, -32.50%] | -6867.55% | +13.935 | +7.133 |
| babilong:qa2 | m0 | 40 | +0.00% [-7.50%, +7.50%] | [-7.50%, +7.50%] | +49.05% | -0.828 | +7.168 |
| babilong:qa2 | forced | 40 | -30.00% [-45.00%, -15.00%] | [-47.50%, -12.50%] | -1.38% | +0.075 | -0.003 |
| babilong:qa2 | evidence | 40 | -52.50% [-70.00%, -35.00%] | [-72.50%, -32.50%] | -4609.31% | +13.923 | +7.168 |
| babilong:qa3 | m0 | 40 | -2.50% [-20.00%, +17.50%] | [-22.50%, +20.00%] | +48.82% | -0.685 | +7.158 |
| babilong:qa3 | forced | 40 | -2.50% [-22.50%, +15.00%] | [-25.00%, +20.00%] | -0.71% | +0.086 | +0.006 |
| babilong:qa3 | evidence | 40 | -17.50% [-37.50%, +2.50%] | [-40.00%, +5.00%] | -2090.07% | +13.815 | +7.158 |
| babilong:qa4 | m0 | 40 | +22.50% [+7.50%, +37.50%] | [+5.00%, +40.00%] | +49.27% | -0.694 | +7.162 |
| babilong:qa4 | forced | 40 | -2.50% [-7.50%, +0.00%] | [-10.00%, +0.00%] | -1.56% | +0.151 | +0.029 |
| babilong:qa4 | evidence | 40 | -45.00% [-60.00%, -30.00%] | [-62.50%, -27.50%] | -9730.09% | +13.863 | +7.162 |
| babilong:qa5 | m0 | 40 | +47.50% [+30.00%, +65.00%] | [+27.50%, +65.00%] | +49.02% | -0.667 | +7.181 |
| babilong:qa5 | forced | 40 | +5.00% [-5.00%, +15.00%] | [-5.00%, +17.50%] | -1.21% | +0.087 | -0.001 |
| babilong:qa5 | evidence | 40 | -2.50% [-12.50%, +5.00%] | [-12.50%, +7.50%] | -4450.94% | +13.863 | +7.181 |
| code:CR1 | m0 | 40 | +80.00% [+67.50%, +90.00%] | [+67.50%, +92.50%] | +50.47% | -0.696 | +7.746 |
| code:CR1 | forced | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | +0.03% | -0.030 | -0.006 |
| code:CR1 | evidence | 40 | -15.00% [-25.00%, -7.50%] | [-25.00%, -5.00%] | -14356.85% | +14.505 | +7.746 |
| code:CR2@a2 | m0 | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | +48.87% | -1.265 | +7.748 |
| code:CR2@a2 | forced | 40 | -15.00% [-25.00%, -5.00%] | [-27.50%, -5.00%] | -0.21% | +0.868 | +0.008 |
| code:CR2@a2 | evidence | 40 | -100.00% [-100.00%, -100.00%] | [-100.00%, -100.00%] | -9063.63% | +16.210 | +7.748 |

### Retrieval diagnostics at 256K

| Task | P-T | Mean span recall | All found | Accuracy on hit | Accuracy on miss | Forced | Evidence |
|---|---:|---:|---:|---:|---:|---:|---:|
| synth:S1 | 100.0% | 100.0% | 100.0% | 100.0% | — | 100.0% | 100.0% |
| synth:S2_multikey | 70.0% | 100.0% | 100.0% | 70.0% | — | 65.0% | 100.0% |
| synth:S2_multivalue | 52.5% | 100.0% | 100.0% | 52.5% | — | 57.5% | 100.0% |
| babilong:qa1 | 50.0% | 51.0% | 12.5% | 40.0% | 51.4% | 52.5% | 100.0% |
| babilong:qa2 | 2.5% | 23.7% | 0.0% | — | 2.5% | 32.5% | 55.0% |
| babilong:qa3 | 25.0% | 24.4% | 0.0% | — | 25.0% | 27.5% | 42.5% |
| babilong:qa4 | 27.5% | 90.0% | 82.5% | 30.3% | 14.3% | 30.0% | 72.5% |
| babilong:qa5 | 82.5% | 49.3% | 5.0% | 100.0% | 81.6% | 77.5% | 85.0% |
| code:CR1 | 85.0% | 100.0% | 100.0% | 85.0% | — | 85.0% | 100.0% |
| code:CR2@a2 | 0.0% | 55.4% | 17.5% | 0.0% | 0.0% | 15.0% | 100.0% |

## qwen3_8b_q6kv8

H7 weak False. H7 strong False.

| Family | 8K | Threshold | Last passing K | First miss K | Reach | Positive lower 95% | Positive lower 97.5% |
|---|---:|---:|---:|---:|---|---|---|
| S1 | 100.00% | 90.00% | 256 | None | True | True | True |
| S2 | 97.50% | 87.75% | 256 | None | True | True | True |
| BABILong | 62.00% | 55.80% | 64 | 128 | False | True | True |
| CR1 | 95.00% | 85.50% | 16 | 32 | False | True | True |
| CR2 | 100.00% | 90.00% | 16 | 32 | False | True | True |

### 256K paired differences

P-T minus comparator. Savings use one minus the ratio of means. Cold time includes document processing, indexing, selection and decoding.

| Group | Comparator | n | Accuracy difference [95%] | 97.5% interval | Prompt saving | Cold seconds difference | Index seconds difference |
|---|---|---:|---:|---:|---:|---:|---:|
| S1 | m0 | 40 | +90.00% [+80.00%, +97.50%] | [+77.50%, +100.00%] | +49.32% | +0.396 | +7.656 |
| S1 | forced | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | -1.94% | +0.114 | +0.010 |
| S1 | evidence | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | -17917.39% | +14.097 | +7.656 |
| S2 | m0 | 80 | +92.50% [+86.25%, +97.50%] | [+85.00%, +98.75%] | +49.29% | +0.447 | +7.602 |
| S2 | forced | 80 | +0.00% [-3.75%, +3.75%] | [-3.75%, +3.75%] | -1.78% | +0.067 | -0.027 |
| S2 | evidence | 80 | -2.50% [-6.25%, +0.00%] | [-7.50%, +0.00%] | -12222.95% | +14.108 | +7.602 |
| BABILong | m0 | 200 | +20.00% [+12.00%, +28.00%] | [+11.00%, +29.00%] | +49.02% | +0.037 | +7.177 |
| BABILong | forced | 200 | -15.00% [-21.00%, -9.00%] | [-22.00%, -8.00%] | -1.29% | +0.084 | -0.000 |
| BABILong | evidence | 200 | -27.00% [-34.00%, -20.00%] | [-35.00%, -19.00%] | -4225.52% | +13.539 | +7.177 |
| CR1 | m0 | 40 | +77.50% [+67.50%, +87.50%] | [+65.00%, +90.00%] | +50.37% | +0.024 | +7.727 |
| CR1 | forced | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | +0.04% | -0.059 | -0.040 |
| CR1 | evidence | 40 | -17.50% [-27.50%, -7.50%] | [-30.00%, -5.00%] | -13265.21% | +14.179 | +7.727 |
| CR2 | m0 | 40 | +15.00% [+7.50%, +22.50%] | [+7.50%, +22.50%] | +48.84% | +6.035 | +7.727 |
| CR2 | forced | 40 | -80.00% [-90.00%, -70.00%] | [-90.00%, -70.00%] | -0.17% | +0.769 | +0.017 |
| CR2 | evidence | 40 | -85.00% [-92.50%, -77.50%] | [-92.50%, -77.50%] | -8548.84% | +18.094 | +7.727 |
| synth:S1 | m0 | 40 | +90.00% [+80.00%, +97.50%] | [+77.50%, +100.00%] | +49.32% | +0.396 | +7.656 |
| synth:S1 | forced | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | -1.94% | +0.114 | +0.010 |
| synth:S1 | evidence | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | -17917.39% | +14.097 | +7.656 |
| synth:S2_multikey | m0 | 40 | +87.50% [+77.50%, +97.50%] | [+75.00%, +97.50%] | +49.40% | +0.349 | +7.611 |
| synth:S2_multikey | forced | 40 | +2.50% [+0.00%, +7.50%] | [+0.00%, +10.00%] | -1.70% | +0.079 | -0.018 |
| synth:S2_multikey | evidence | 40 | -2.50% [-7.50%, +0.00%] | [-10.00%, +0.00%] | -17365.28% | +14.047 | +7.611 |
| synth:S2_multivalue | m0 | 40 | +97.50% [+92.50%, +100.00%] | [+90.00%, +100.00%] | +49.19% | +0.545 | +7.594 |
| synth:S2_multivalue | forced | 40 | -2.50% [-7.50%, +0.00%] | [-10.00%, +0.00%] | -1.87% | +0.056 | -0.037 |
| synth:S2_multivalue | evidence | 40 | -2.50% [-7.50%, +0.00%] | [-10.00%, +0.00%] | -9424.75% | +14.169 | +7.594 |
| babilong:qa1 | m0 | 40 | +47.50% [+27.50%, +65.06%] | [+25.00%, +67.50%] | +49.08% | -0.050 | +7.147 |
| babilong:qa1 | forced | 40 | -2.50% [-15.00%, +10.00%] | [-17.50%, +12.50%] | -1.37% | +0.092 | -0.008 |
| babilong:qa1 | evidence | 40 | -32.50% [-47.50%, -17.50%] | [-50.00%, -17.50%] | -6668.23% | +13.556 | +7.147 |
| babilong:qa2 | m0 | 40 | -7.50% [-20.00%, +5.00%] | [-22.50%, +7.50%] | +49.02% | +0.050 | +7.174 |
| babilong:qa2 | forced | 40 | -47.50% [-65.00%, -30.00%] | [-67.50%, -27.50%] | -1.38% | +0.084 | +0.005 |
| babilong:qa2 | evidence | 40 | -62.50% [-77.50%, -45.00%] | [-80.00%, -42.50%] | -4521.20% | +13.549 | +7.174 |
| babilong:qa3 | m0 | 40 | -15.00% [-32.50%, +2.50%] | [-35.00%, +5.00%] | +48.80% | +0.050 | +7.143 |
| babilong:qa3 | forced | 40 | -20.00% [-37.50%, -2.50%] | [-40.00%, +0.00%] | -0.69% | +0.060 | -0.016 |
| babilong:qa3 | evidence | 40 | -30.00% [-45.00%, -15.00%] | [-47.50%, -12.50%] | -2071.10% | +13.487 | +7.143 |
| babilong:qa4 | m0 | 40 | +40.00% [+22.50%, +57.50%] | [+20.00%, +60.00%] | +49.20% | +0.033 | +7.196 |
| babilong:qa4 | forced | 40 | -2.50% [-12.50%, +7.50%] | [-15.00%, +10.00%] | -1.62% | +0.110 | +0.020 |
| babilong:qa4 | evidence | 40 | -5.00% [-25.00%, +15.00%] | [-27.50%, +17.50%] | -9352.81% | +13.538 | +7.196 |
| babilong:qa5 | m0 | 40 | +35.00% [+15.00%, +55.00%] | [+12.50%, +57.50%] | +49.00% | +0.100 | +7.225 |
| babilong:qa5 | forced | 40 | -2.50% [-12.50%, +5.00%] | [-12.50%, +7.50%] | -1.39% | +0.072 | -0.003 |
| babilong:qa5 | evidence | 40 | -5.00% [-17.50%, +7.50%] | [-20.00%, +7.50%] | -4367.03% | +13.568 | +7.225 |
| code:CR1 | m0 | 40 | +77.50% [+67.50%, +87.50%] | [+65.00%, +90.00%] | +50.37% | +0.024 | +7.727 |
| code:CR1 | forced | 40 | +0.00% [+0.00%, +0.00%] | [+0.00%, +0.00%] | +0.04% | -0.059 | -0.040 |
| code:CR1 | evidence | 40 | -17.50% [-27.50%, -7.50%] | [-30.00%, -5.00%] | -13265.21% | +14.179 | +7.727 |
| code:CR2@a2 | m0 | 40 | +15.00% [+7.50%, +22.50%] | [+7.50%, +22.50%] | +48.84% | +6.035 | +7.727 |
| code:CR2@a2 | forced | 40 | -80.00% [-90.00%, -70.00%] | [-90.00%, -70.00%] | -0.17% | +0.769 | +0.017 |
| code:CR2@a2 | evidence | 40 | -85.00% [-92.50%, -77.50%] | [-92.50%, -77.50%] | -8548.84% | +18.094 | +7.727 |

### Retrieval diagnostics at 256K

| Task | P-T | Mean span recall | All found | Accuracy on hit | Accuracy on miss | Forced | Evidence |
|---|---:|---:|---:|---:|---:|---:|---:|
| synth:S1 | 100.0% | 100.0% | 100.0% | 100.0% | — | 100.0% | 100.0% |
| synth:S2_multikey | 97.5% | 100.0% | 100.0% | 97.5% | — | 95.0% | 100.0% |
| synth:S2_multivalue | 97.5% | 100.0% | 100.0% | 97.5% | — | 100.0% | 100.0% |
| babilong:qa1 | 67.5% | 50.2% | 12.5% | 100.0% | 62.9% | 70.0% | 100.0% |
| babilong:qa2 | 12.5% | 23.1% | 0.0% | — | 12.5% | 60.0% | 75.0% |
| babilong:qa3 | 20.0% | 24.7% | 0.0% | — | 20.0% | 40.0% | 50.0% |
| babilong:qa4 | 60.0% | 90.0% | 82.5% | 54.5% | 85.7% | 62.5% | 65.0% |
| babilong:qa5 | 77.5% | 50.0% | 5.0% | 100.0% | 76.3% | 80.0% | 82.5% |
| code:CR1 | 80.0% | 100.0% | 100.0% | 80.0% | — | 80.0% | 97.5% |
| code:CR2@a2 | 15.0% | 55.4% | 15.0% | 100.0% | 0.0% | 95.0% | 100.0% |

See curves.csv, contrasts.csv and costs.csv for task breakdowns, logical tokens and timing. Warm results require identical output and observed reuse. An empty conditional group is undefined.

### Forced-recall exceptions (D-086)

Forced scores include equal-margin windows when whole gold units exceed the budget. The sensitivity below excludes those IDs from both sides of the paired comparison.
- glm4_9b_0414_q6kv8/forced/babilong-qa3-256k-006 used 16194 source tokens, margin 54. Gold units required 17913.
- qwen3_8b_q6kv8/forced/babilong-qa3-256k-006 used 16194 source tokens, margin 54. Gold units required 18088.
- glm4_9b_0414_q6kv8 babilong:qa3 whole-unit P-T minus forced -5.13% (n=39).
- qwen3_8b_q6kv8 babilong:qa3 whole-unit P-T minus forced -20.51% (n=39).
