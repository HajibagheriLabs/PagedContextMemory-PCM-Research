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
