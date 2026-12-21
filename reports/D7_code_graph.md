# D7 · Code structure graph — selection results and answer pilot

**H13 is pending.** E24 has completed all 3,600 selections and 210 of 4,200 answer rows. The pilot includes five examples in every answer cell. Its scores do not decide H13.

## What the graph retrieved

On 200 CR2 questions, the no-graph ranking kept every definition 48 times. One hop raised this to 122, two to 164 and three to 195. PPR-code reached 163 and callers reached 46. All 400 CR1 and CR2 no-graph prompts matched the D4 token hashes. The three-hop variant added 5.40 pages and evicted 5.53 on average at 128K. At 256K it added 8.09 and evicted 7.78. No evicted CR2 page in that variant overlapped labeled evidence. All variants stayed within 16,384 expansion tokens including headers and gaps.

## Decision and timing

D-076 requires a single variant to gain at least five accuracy points on CR2 with a paired 95% lower bound above zero while keeping the absolute CR1 change within two points. Each comparison pools 128K and 256K. CR3 and Code.Run are diagnostic. Selection recall cannot establish the accuracy effect.

All 210 pilot rows validated. Of these, 66 required fresh generation and 144 reused exact greedy prompts. All 30 Code.Run pilot rows reused answers. The pilot mix projects 3.00 remaining row hours. Weighting the observed fresh and reused times by the screen's distinct prompt counts gives about 4.10 hours before overhead, assuming the pilot reuse pattern continues on Code.Run. The screen and answer journals are separate.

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
