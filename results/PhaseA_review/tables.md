# Phase A review: accuracy against prompt length (finding F1)

Exploratory. Written by `scripts/phase_a_review.py` from Phase A's raw rows; adds no claim to Phase A's reports.
Accuracy in points; BABILong qa1-qa5 = unweighted mean of the five task cells (n is the sum); S2 = multi-key and
multi-value rows pooled. `complete` = share of rows whose evidence recall is at least 0.999.

## BABILong qa1-qa5

| Label | Length | n | Accuracy | Mean prompt tokens | Complete recall |
|---|---|---|---|---|---|
| native | 0k | 500 | 60.0 | 341 | 1.000 |
| native | 1k | 500 | 60.4 | 897 | 1.000 |
| native | 2k | 500 | 57.8 | 1,859 | 1.000 |
| native | 4k | 500 | 57.6 | 3,786 | 1.000 |
| native | 8k | 500 | 57.2 | 7,632 | 1.000 |
| native | 16k | 500 | 42.6 | 15,395 | 1.000 |
| native | 32k | 497 | 43.9 | 30,934 | 1.000 |
| tight-oracle | 8k | 500 | 58.4 | 3,575 | 1.000 |
| tight-oracle | 16k | 500 | 57.2 | 4,755 | 1.000 |
| tight-oracle | 32k | 500 | 56.0 | 5,806 | 1.000 |
| tight-oracle | 64k | 500 | 57.6 | 6,481 | 1.000 |
| tight-oracle | 128k | 500 | 56.2 | 6,793 | 1.000 |
| tight-oracle | 256k | 500 | 55.8 | 6,951 | 1.000 |
| oracle-28K | 32k | 500 | 42.0 | 28,763 | 1.000 |
| oracle-28K | 64k | 500 | 45.4 | 28,864 | 1.000 |
| oracle-28K | 128k | 500 | 45.0 | 28,882 | 1.000 |
| oracle-28K | 256k | 500 | 44.8 | 28,891 | 1.000 |
| dense-yarn | 64k | 200 | 44.0 | 62,284 | 1.000 |
| dense-yarn | 128k | 200 | 26.0 | 124,591 | 1.000 |
| pcm-T-8K | 32k | 500 | 50.4 | 8,419 | 0.230 |
| pcm-T-8K | 64k | 500 | 47.4 | 8,446 | 0.190 |
| pcm-T-8K | 128k | 500 | 40.4 | 8,457 | 0.182 |
| pcm-T-8K | 256k | 500 | 43.2 | 8,462 | 0.162 |
| pcm-16K | 128k | 850 | 33.9 | 16,857 | 0.221 |
| pcm-16K | 256k | 850 | 33.7 | 16,871 | 0.193 |
| hybrid-28K | 32k | 500 | 42.0 | 28,811 | 0.744 |
| hybrid-28K | 64k | 500 | 39.6 | 29,225 | 0.292 |
| hybrid-28K | 128k | 500 | 33.6 | 29,410 | 0.246 |
| hybrid-28K | 256k | 500 | 33.0 | 29,514 | 0.210 |

Slope (weighted least squares on log2 of mean prompt tokens, cells with complete recall >= 0.99, dense YaRN left out, weights n): **-3.15 points per doubling** over 17 cells.

## S2

| Label | Length | n | Accuracy | Mean prompt tokens | Complete recall |
|---|---|---|---|---|---|
| native | 8k | 190 | 82.1 | 8,257 | 1.000 |
| native | 16k | 200 | 78.5 | 16,433 | 1.000 |
| native | 32k | 200 | 64.5 | 32,624 | 1.000 |
| tight-oracle | 8k | 200 | 95.0 | 992 | 1.000 |
| tight-oracle | 16k | 200 | 94.5 | 1,025 | 1.000 |
| tight-oracle | 32k | 200 | 95.0 | 1,032 | 1.000 |
| tight-oracle | 64k | 200 | 98.0 | 1,043 | 1.000 |
| tight-oracle | 128k | 200 | 97.0 | 1,046 | 1.000 |
| tight-oracle | 256k | 200 | 97.5 | 1,041 | 1.000 |
| oracle-28K | 32k | 200 | 69.5 | 28,681 | 1.000 |
| oracle-28K | 64k | 200 | 73.5 | 28,690 | 1.000 |
| oracle-28K | 128k | 200 | 79.0 | 28,687 | 1.000 |
| oracle-28K | 256k | 200 | 80.0 | 28,694 | 1.000 |
| dense-yarn | 64k | 80 | 62.5 | 65,486 | 1.000 |
| dense-yarn | 128k | 80 | 31.2 | 130,889 | 1.000 |
| pcm-T-8K | 32k | 200 | 82.0 | 8,298 | 1.000 |
| pcm-T-8K | 64k | 200 | 87.0 | 8,317 | 1.000 |
| pcm-T-8K | 128k | 200 | 84.0 | 8,322 | 1.000 |
| pcm-T-8K | 256k | 200 | 87.0 | 8,329 | 1.000 |
| pcm-16K | 128k | 330 | 78.8 | 16,851 | 1.000 |
| pcm-16K | 256k | 330 | 76.4 | 16,883 | 1.000 |
| hybrid-28K | 32k | 200 | 63.5 | 28,796 | 1.000 |
| hybrid-28K | 64k | 200 | 76.0 | 29,134 | 1.000 |
| hybrid-28K | 128k | 200 | 70.0 | 29,309 | 1.000 |
| hybrid-28K | 256k | 200 | 77.5 | 29,394 | 1.000 |

Slope (weighted least squares on log2 of mean prompt tokens, cells with complete recall >= 0.99, dense YaRN left out, weights n): **-4.85 points per doubling** over 23 cells.

## Rows used

| Label | Experiment | Methods | Commit prefix | Rows |
|---|---|---|---|---|
| native | E0_floor | native-1.7B | db85c90 | 4087 |
| tight-oracle | E3o_oracle | m3-oracle-tight-1.7B | ff31198 | 4200 |
| oracle-28K | E3o_oracle | m3-oracle-1.7B | ff31198 | 2800 |
| dense-yarn | E2_dense | m1-yarn-1.7B | ff31198 | 560 |
| pcm-T-8K | E6_kv | pcm-text | 40712b2 | 2800 |
| pcm-16K | E4_pages | pcm-p512-b16384, pcm-p128-b16384 | 68fdc99 | 2360 |
| hybrid-28K | E3_retrieval | m2-hybrid-1.7B | ff31198 | 2800 |
