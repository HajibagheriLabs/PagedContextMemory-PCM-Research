# D7 · Structure graphs on code

H13 supported by def1, def2, def3, ppr-code.

E24 uses Qwen3-8B Q8_0 with f16 KV, 512-token nominal pages and the D4 budget of 16,384 tokens. The no-graph control ranks by embeddings and identifier BM25. Each variant uses the same token-counted page fill in document order. Graphs use at most three definition sites and 5% unit frequency, excluding builtins. Eight seeds start definition hops and PPR. Named callers enter immediately after the seeds.

D-076 requires the same variant to gain at least five accuracy points on pooled CR2 with the lower 95% bound above zero and stay within two points of the CR1 control. Both contrasts pool 100 questions at each length. All five tests use nominal paired percentile intervals, 10,000 draws by document within length, seed 0. Selecting any passing variant increases the chance of a false positive. CR2 uses a2. CR3 is diagnostic after its floor failure. Code.Run uses the fixed 100-example InfiniteBench subset at original lengths. Neither diagnostic decides H13. No variant was pruned.

## What changed

Following three definition hops raised CR2 accuracy from 23.0% to 90.5% (135 wins, zero losses). The paired gain was 67.5 points [61.0, 74.0]. It appeared at both lengths, with gains of 66 points at 128K and 69 at 256K. CR1 rose from 75% to 76%. Its point estimate met the control rule, although the interval does not establish equivalence within two points.

The selector kept every required definition in 195 of 200 CR2 prompts, up from 48. At 128K it added 5.40 pages and displaced 5.53 per question on average. At 256K it added 8.09 and displaced 7.78. None of the displaced pages overlapped labeled evidence. Mean prompt length changed by fewer than 32 tokens at either length.

Pillar 2 succeeded on code definition chains after failing on text. CR3 accuracy never exceeded 0.5%. All six variants gave the same prompt for each Code.Run example and scored 2%, so that panel cannot distinguish graph strategies.

## Validation

All 4,200 rows passed rescoring. The 2,180 reused answers matched their source IDs at the example level, prompt hashes and predictions. The other 2,020 required generation. Fresh three-hop CR2 rows averaged 11.06 s at 128K and 10.61 s at 256K. All corresponding control answers were reused, precluding a latency comparison.

PyTorch issued its sparse CSR beta warning during PageRank. A separate 128-node check with dangling nodes and three seeds reproduced the warning. After ten iterations, both CPU and CUDA agreed with dense NumPy to within 1e-12 absolute error. This check covers the numerical operation on a test graph.

## Paired answers

| Panel | Variant | N | Accuracy | Change in points [95% CI] | Wins / losses | H13 |
|---|---|---:|---:|---:|---:|---|
| CR2 | none | 200 | 23.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR2 | def1 | 200 | 59.0% | +36.00 [+29.50, +42.50] | 72 / 0 | Pass |
| CR2 | def2 | 200 | 79.0% | +56.00 [+49.00, +63.00] | 112 / 0 | Pass |
| CR2 | def3 | 200 | 90.5% | +67.50 [+61.00, +74.00] | 135 / 0 | Pass |
| CR2 | callers | 200 | 22.0% | -1.00 [-2.50, +0.00] | 0 / 2 | Fail |
| CR2 | ppr-code | 200 | 79.0% | +56.00 [+49.00, +63.00] | 113 / 1 | Pass |
| CR1 | none | 200 | 75.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR1 | def1 | 200 | 76.5% | +1.50 [-1.50, +5.00] | 7 / 4 | — |
| CR1 | def2 | 200 | 75.5% | +0.50 [-3.00, +4.50] | 8 / 7 | — |
| CR1 | def3 | 200 | 76.0% | +1.00 [-2.50, +4.50] | 8 / 6 | — |
| CR1 | callers | 200 | 78.5% | +3.50 [-0.50, +7.50] | 12 / 5 | — |
| CR1 | ppr-code | 200 | 75.5% | +0.50 [-4.00, +5.00] | 11 / 10 | — |
| CR3 | none | 200 | 0.5% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR3 | def1 | 200 | 0.0% | -0.50 [-1.50, +0.00] | 0 / 1 | — |
| CR3 | def2 | 200 | 0.0% | -0.50 [-1.50, +0.00] | 0 / 1 | — |
| CR3 | def3 | 200 | 0.0% | -0.50 [-1.50, +0.00] | 0 / 1 | — |
| CR3 | callers | 200 | 0.5% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR3 | ppr-code | 200 | 0.0% | -0.50 [-1.50, +0.00] | 0 / 1 | — |
| Code.Run full | none | 100 | 2.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| Code.Run full | def1 | 100 | 2.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| Code.Run full | def2 | 100 | 2.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| Code.Run full | def3 | 100 | 2.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| Code.Run full | callers | 100 | 2.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| Code.Run full | ppr-code | 100 | 2.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR1 128k | none | 100 | 75.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR1 128k | def1 | 100 | 78.0% | +3.00 [-1.00, +8.00] | 4 / 1 | — |
| CR1 128k | def2 | 100 | 75.0% | +0.00 [-6.00, +6.00] | 4 / 4 | — |
| CR1 128k | def3 | 100 | 75.0% | +0.00 [-6.00, +6.00] | 4 / 4 | — |
| CR1 128k | callers | 100 | 78.0% | +3.00 [-3.00, +9.00] | 6 / 3 | — |
| CR1 128k | ppr-code | 100 | 77.0% | +2.00 [-4.00, +8.00] | 6 / 4 | — |
| CR2 128k | none | 100 | 27.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR2 128k | def1 | 100 | 60.0% | +33.00 [+24.00, +42.00] | 33 / 0 | — |
| CR2 128k | def2 | 100 | 78.0% | +51.00 [+41.00, +61.00] | 51 / 0 | — |
| CR2 128k | def3 | 100 | 93.0% | +66.00 [+57.00, +75.00] | 66 / 0 | — |
| CR2 128k | callers | 100 | 26.0% | -1.00 [-3.00, +0.00] | 0 / 1 | — |
| CR2 128k | ppr-code | 100 | 82.0% | +55.00 [+45.00, +65.00] | 56 / 1 | — |
| CR3 128k | none | 100 | 1.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR3 128k | def1 | 100 | 0.0% | -1.00 [-3.00, +0.00] | 0 / 1 | — |
| CR3 128k | def2 | 100 | 0.0% | -1.00 [-3.00, +0.00] | 0 / 1 | — |
| CR3 128k | def3 | 100 | 0.0% | -1.00 [-3.00, +0.00] | 0 / 1 | — |
| CR3 128k | callers | 100 | 1.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR3 128k | ppr-code | 100 | 0.0% | -1.00 [-3.00, +0.00] | 0 / 1 | — |
| CR1 256k | none | 100 | 75.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR1 256k | def1 | 100 | 75.0% | +0.00 [-5.00, +5.00] | 3 / 3 | — |
| CR1 256k | def2 | 100 | 76.0% | +1.00 [-4.00, +6.00] | 4 / 3 | — |
| CR1 256k | def3 | 100 | 77.0% | +2.00 [-3.00, +7.00] | 4 / 2 | — |
| CR1 256k | callers | 100 | 79.0% | +4.00 [-1.00, +10.00] | 6 / 2 | — |
| CR1 256k | ppr-code | 100 | 74.0% | -1.00 [-8.00, +5.00] | 5 / 6 | — |
| CR2 256k | none | 100 | 19.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR2 256k | def1 | 100 | 58.0% | +39.00 [+29.00, +48.00] | 39 / 0 | — |
| CR2 256k | def2 | 100 | 80.0% | +61.00 [+51.00, +70.00] | 61 / 0 | — |
| CR2 256k | def3 | 100 | 88.0% | +69.00 [+60.00, +78.00] | 69 / 0 | — |
| CR2 256k | callers | 100 | 18.0% | -1.00 [-3.00, +0.00] | 0 / 1 | — |
| CR2 256k | ppr-code | 100 | 76.0% | +57.00 [+47.00, +67.00] | 57 / 0 | — |
| CR3 256k | none | 100 | 0.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR3 256k | def1 | 100 | 0.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR3 256k | def2 | 100 | 0.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR3 256k | def3 | 100 | 0.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR3 256k | callers | 100 | 0.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |
| CR3 256k | ppr-code | 100 | 0.0% | +0.00 [+0.00, +0.00] | 0 / 0 | — |

## Evidence selection without the reader

Each cell has 100 questions. A hit requires the complete evidence token span. Counts are hits / items present. CR2 indices follow the definition chain from the named function. CR3 indices identify callers, not chain depth. All is the share of questions with every item kept. Changed compares exact prompt tokens with none.

| Task | Variant | Hop 0 | Hop 1 | Hop 2 | Hop 3 | All | Changed |
|---|---|---:|---:|---:|---:|---:|---:|
| CR1 128k | none | 98/100 | — | — | — | 98% | 0% |
| CR1 128k | def1 | 98/100 | — | — | — | 98% | 60% |
| CR1 128k | def2 | 98/100 | — | — | — | 98% | 68% |
| CR1 128k | def3 | 98/100 | — | — | — | 98% | 68% |
| CR1 128k | callers | 98/100 | — | — | — | 98% | 41% |
| CR1 128k | ppr-code | 99/100 | — | — | — | 99% | 86% |
| CR2 128k | none | 100/100 | 50/100 | 29/60 | 11/30 | 28% | 0% |
| CR2 128k | def1 | 100/100 | 98/100 | 34/60 | 11/30 | 63% | 74% |
| CR2 128k | def2 | 100/100 | 98/100 | 60/60 | 12/30 | 80% | 84% |
| CR2 128k | def3 | 100/100 | 98/100 | 60/60 | 30/30 | 98% | 88% |
| CR2 128k | callers | 100/100 | 48/100 | 28/60 | 11/30 | 27% | 24% |
| CR2 128k | ppr-code | 100/100 | 91/100 | 55/60 | 22/30 | 83% | 89% |
| CR3 128k | none | 76/100 | 72/100 | 56/70 | 22/30 | 52% | 0% |
| CR3 128k | def1 | 75/100 | 70/100 | 56/70 | 20/30 | 50% | 52% |
| CR3 128k | def2 | 74/100 | 68/100 | 54/70 | 19/30 | 48% | 58% |
| CR3 128k | def3 | 73/100 | 65/100 | 52/70 | 18/30 | 45% | 58% |
| CR3 128k | callers | 96/100 | 96/100 | 67/70 | 28/30 | 88% | 55% |
| CR3 128k | ppr-code | 94/100 | 93/100 | 64/70 | 27/30 | 85% | 95% |
| CR1 256k | none | 98/100 | — | — | — | 98% | 0% |
| CR1 256k | def1 | 98/100 | — | — | — | 98% | 73% |
| CR1 256k | def2 | 98/100 | — | — | — | 98% | 77% |
| CR1 256k | def3 | 98/100 | — | — | — | 98% | 77% |
| CR1 256k | callers | 97/100 | — | — | — | 97% | 56% |
| CR1 256k | ppr-code | 97/100 | — | — | — | 97% | 88% |
| CR2 256k | none | 99/100 | 35/100 | 19/60 | 12/30 | 20% | 0% |
| CR2 256k | def1 | 99/100 | 98/100 | 22/60 | 17/30 | 59% | 84% |
| CR2 256k | def2 | 99/100 | 98/100 | 58/60 | 16/30 | 84% | 89% |
| CR2 256k | def3 | 99/100 | 98/100 | 58/60 | 29/30 | 97% | 89% |
| CR2 256k | callers | 99/100 | 34/100 | 17/60 | 11/30 | 19% | 34% |
| CR2 256k | ppr-code | 99/100 | 91/100 | 47/60 | 20/30 | 80% | 89% |
| CR3 256k | none | 69/100 | 74/100 | 53/70 | 20/30 | 47% | 0% |
| CR3 256k | def1 | 67/100 | 71/100 | 50/70 | 19/30 | 43% | 68% |
| CR3 256k | def2 | 62/100 | 69/100 | 47/70 | 18/30 | 36% | 68% |
| CR3 256k | def3 | 59/100 | 63/100 | 43/70 | 15/30 | 31% | 69% |
| CR3 256k | callers | 88/100 | 91/100 | 69/70 | 30/30 | 82% | 65% |
| CR3 256k | ppr-code | 89/100 | 92/100 | 68/70 | 29/30 | 82% | 99% |

## Page additions and displacement

Means per question versus none. Evidence pages intersect at least one annotated span. Subtract the evidence columns from the totals to obtain other pages. Expanded tokens include headers and gaps. Traversal excludes graph loading, indexing and the common hybrid ranking.

| Task | Variant | Added | Evidence added | Evicted | Evidence evicted | Expanded tokens | Traversal ms |
|---|---|---:|---:|---:|---:|---:|---:|
| CR1 128k | none | 0.00 | 0.00 | 0.00 | 0.00 | 16123.97 | 0.00 |
| CR1 128k | def1 | 1.23 | 0.00 | 1.26 | 0.00 | 16115.94 | 0.22 |
| CR1 128k | def2 | 2.86 | 0.00 | 2.91 | 0.00 | 16136.17 | 0.23 |
| CR1 128k | def3 | 3.84 | 0.00 | 3.91 | 0.00 | 16132.37 | 0.27 |
| CR1 128k | callers | 3.29 | 0.00 | 3.19 | 0.00 | 16131.76 | 2.17 |
| CR1 128k | ppr-code | 8.83 | 0.01 | 8.95 | 0.00 | 16138.44 | 15.03 |
| CR2 128k | none | 0.00 | 0.00 | 0.00 | 0.00 | 16146.48 | 0.00 |
| CR2 128k | def1 | 1.82 | 0.53 | 1.75 | 0.00 | 16154.41 | 0.21 |
| CR2 128k | def2 | 3.80 | 0.82 | 3.85 | 0.02 | 16124.11 | 0.23 |
| CR2 128k | def3 | 5.40 | 0.98 | 5.53 | 0.00 | 16128.85 | 0.26 |
| CR2 128k | callers | 1.45 | 0.00 | 1.51 | 0.03 | 16133.44 | 2.09 |
| CR2 128k | ppr-code | 9.32 | 0.79 | 9.68 | 0.01 | 16135.34 | 9.38 |
| CR3 128k | none | 0.00 | 0.00 | 0.00 | 0.00 | 16134.19 | 0.00 |
| CR3 128k | def1 | 1.27 | 0.00 | 1.44 | 0.05 | 16160.93 | 0.21 |
| CR3 128k | def2 | 2.41 | 0.00 | 2.63 | 0.11 | 16154.71 | 0.22 |
| CR3 128k | def3 | 3.19 | 0.00 | 3.42 | 0.18 | 16144.65 | 0.24 |
| CR3 128k | callers | 1.56 | 0.63 | 1.97 | 0.00 | 16136.01 | 2.04 |
| CR3 128k | ppr-code | 9.68 | 0.56 | 11.67 | 0.02 | 16157.10 | 17.34 |
| CR1 256k | none | 0.00 | 0.00 | 0.00 | 0.00 | 16143.62 | 0.00 |
| CR1 256k | def1 | 2.46 | 0.00 | 2.42 | 0.00 | 16159.21 | 0.35 |
| CR1 256k | def2 | 4.75 | 0.00 | 4.81 | 0.00 | 16132.83 | 0.39 |
| CR1 256k | def3 | 6.49 | 0.00 | 6.55 | 0.00 | 16141.90 | 0.39 |
| CR1 256k | callers | 7.48 | 0.00 | 7.41 | 0.01 | 16122.64 | 4.29 |
| CR1 256k | ppr-code | 10.52 | 0.00 | 10.55 | 0.01 | 16121.83 | 7.66 |
| CR2 256k | none | 0.00 | 0.00 | 0.00 | 0.00 | 16086.41 | 0.00 |
| CR2 256k | def1 | 2.89 | 0.72 | 2.74 | 0.01 | 16116.16 | 0.33 |
| CR2 256k | def2 | 6.10 | 1.07 | 5.84 | 0.01 | 16126.45 | 0.41 |
| CR2 256k | def3 | 8.09 | 1.19 | 7.78 | 0.00 | 16117.99 | 0.41 |
| CR2 256k | callers | 2.90 | 0.01 | 3.17 | 0.05 | 16089.78 | 4.35 |
| CR2 256k | ppr-code | 10.86 | 0.93 | 10.57 | 0.01 | 16111.11 | 7.32 |
| CR3 256k | none | 0.00 | 0.00 | 0.00 | 0.00 | 16097.28 | 0.00 |
| CR3 256k | def1 | 2.44 | 0.00 | 2.51 | 0.10 | 16124.48 | 0.33 |
| CR3 256k | def2 | 4.96 | 0.00 | 5.20 | 0.22 | 16115.63 | 0.37 |
| CR3 256k | def3 | 6.93 | 0.01 | 7.30 | 0.39 | 16125.24 | 0.38 |
| CR3 256k | callers | 3.88 | 0.71 | 4.19 | 0.05 | 16129.62 | 4.23 |
| CR3 256k | ppr-code | 11.92 | 0.67 | 13.28 | 0.02 | 16150.51 | 7.58 |

## Costs per question

The runner reuses identical greedy prompts from E19, E20 and E24. Times are means of the larger of preparation and execution per row. Reuse omits generation. Fresh rows may include cold indexing. Times describe different subsets and do not estimate a paired speedup. A dash indicates no rows.

| Panel | Variant | Prompt tokens | Output tokens | At limit | Fresh N | Fresh s | Reused N | Reused s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CR1 128k | none | 16222 | 6.8 | 2% | 0 | — | 100 | 0.662 |
| CR1 128k | def1 | 16214 | 6.0 | 0% | 60 | 4.645 | 40 | 0.671 |
| CR1 128k | def2 | 16234 | 6.0 | 1% | 56 | 4.656 | 44 | 0.652 |
| CR1 128k | def3 | 16230 | 6.4 | 2% | 31 | 4.674 | 69 | 0.652 |
| CR1 128k | callers | 16229 | 6.3 | 2% | 41 | 4.662 | 59 | 0.652 |
| CR1 128k | ppr-code | 16236 | 6.5 | 1% | 86 | 4.658 | 14 | 0.669 |
| CR2 128k | none | 16262 | 472.8 | 3% | 0 | — | 100 | 0.650 |
| CR2 128k | def1 | 16270 | 428.6 | 1% | 74 | 10.552 | 26 | 0.691 |
| CR2 128k | def2 | 16240 | 440.9 | 1% | 63 | 11.222 | 37 | 0.674 |
| CR2 128k | def3 | 16244 | 418.6 | 0% | 46 | 11.061 | 54 | 0.657 |
| CR2 128k | callers | 16249 | 493.4 | 3% | 24 | 12.449 | 76 | 0.649 |
| CR2 128k | ppr-code | 16251 | 428.7 | 1% | 89 | 10.569 | 11 | 0.686 |
| CR3 128k | none | 16234 | 71.2 | 61% | 100 | 5.573 | 0 | — |
| CR3 128k | def1 | 16260 | 73.4 | 65% | 52 | 5.745 | 48 | 0.678 |
| CR3 128k | def2 | 16254 | 71.7 | 64% | 38 | 5.665 | 62 | 0.671 |
| CR3 128k | def3 | 16244 | 69.4 | 62% | 24 | 5.555 | 76 | 0.667 |
| CR3 128k | callers | 16235 | 80.0 | 71% | 55 | 5.772 | 45 | 0.683 |
| CR3 128k | ppr-code | 16256 | 74.8 | 62% | 93 | 5.654 | 7 | 0.701 |
| CR1 256k | none | 16240 | 7.8 | 6% | 0 | — | 100 | 1.290 |
| CR1 256k | def1 | 16256 | 6.7 | 3% | 73 | 4.681 | 27 | 1.378 |
| CR1 256k | def2 | 16230 | 6.2 | 1% | 60 | 4.694 | 40 | 1.376 |
| CR1 256k | def3 | 16239 | 6.0 | 1% | 44 | 4.719 | 56 | 1.357 |
| CR1 256k | callers | 16219 | 7.4 | 4% | 56 | 4.712 | 44 | 1.371 |
| CR1 256k | ppr-code | 16219 | 6.5 | 3% | 88 | 4.665 | 12 | 1.444 |
| CR2 256k | none | 16202 | 480.1 | 3% | 0 | — | 100 | 1.310 |
| CR2 256k | def1 | 16231 | 428.4 | 2% | 84 | 10.742 | 16 | 1.388 |
| CR2 256k | def2 | 16242 | 423.9 | 1% | 74 | 10.798 | 26 | 1.373 |
| CR2 256k | def3 | 16233 | 412.8 | 0% | 55 | 10.614 | 45 | 1.405 |
| CR2 256k | callers | 16205 | 481.5 | 3% | 34 | 11.012 | 66 | 1.346 |
| CR2 256k | ppr-code | 16226 | 426.4 | 1% | 89 | 10.932 | 11 | 1.628 |
| CR3 256k | none | 16197 | 76.2 | 65% | 100 | 5.733 | 0 | — |
| CR3 256k | def1 | 16224 | 75.0 | 64% | 68 | 5.781 | 32 | 1.705 |
| CR3 256k | def2 | 16215 | 74.8 | 64% | 53 | 5.826 | 47 | 1.671 |
| CR3 256k | def3 | 16224 | 71.3 | 59% | 46 | 5.749 | 54 | 1.619 |
| CR3 256k | callers | 16229 | 81.3 | 73% | 65 | 5.872 | 35 | 1.698 |
| CR3 256k | ppr-code | 16250 | 84.5 | 79% | 99 | 5.851 | 1 | 1.441 |
| Code.Run full | none | 16144 | 240.7 | 59% | 0 | — | 100 | 0.399 |
| Code.Run full | def1 | 16144 | 240.7 | 59% | 0 | — | 100 | 0.387 |
| Code.Run full | def2 | 16144 | 240.7 | 59% | 0 | — | 100 | 0.389 |
| Code.Run full | def3 | 16144 | 240.7 | 59% | 0 | — | 100 | 0.388 |
| Code.Run full | callers | 16144 | 240.7 | 59% | 0 | — | 100 | 0.391 |
| Code.Run full | ppr-code | 16144 | 240.7 | 59% | 0 | — | 100 | 0.393 |
