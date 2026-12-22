# E29 transfer pilot audit

22 December 2026

The full grid fits the approved 48 GPU-hour cap at the observed pilot rates. This checkpoint supports a runtime decision only. H15 remains open.

## Coverage and integrity

The journal reconciles to 1,400 unique successes across 280 cells, five per cell, with 700 answers per reader. There are no unresolved failures. Both readers use the same 250 questions across ten tasks and five lengths. All source hashes, frozen IDs, arm assignments, depth labels and cold scores checked against the manifest and cached examples. All 200 native versus M0 pairs at 16K and 32K matched in prompt and output hashes. The failed attempt remains recorded. Its successful D-086 retry and the matched Qwen diagnostic each retained all 148 spans in 16,194 source tokens.

Pilot depth is uneven. Among 125 generated question IDs, depth bins 0 through 9 contain 24, 19, 25, 25, 25, 7, 0, 0, 0 and 0. The other 125 questions are BABILong with no assigned decile. The complete generated grid has four per decile per task and length. Pilot timing may change with deeper evidence and answer lengths. No pilot-only accuracy extrapolation is warranted.

## Decoding and resource checks

| Reader | Cold answers | Empty | Generation limit | Valid warm repeats | Peak GiB |
|---|---:|---:|---:|---:|---:|
| GLM-4-9B-0414 | 700 | 0 | 21 | 618 | 17.71 |
| Qwen3-8B | 700 | 0 | 10 | 648 | 18.15 |

All cold prompts were evaluated in full. All 1,400 predictions were nonempty and free of Unicode replacement characters. Limit stops remain scored under the fixed answer allowances. GLM reached the limit most often on qa1 (13), Qwen on CR1 (8). All immediate repeats hit cache, but 82 GLM and 52 Qwen repeats changed output tokens. D-085 excludes these repeats from valid warm timing. Cold results alone determine accuracy. Valid warm timing describes a selected subset and cannot establish universal cache equivalence.

## Projected remaining GPU-hours

| Method | Answers left | GLM hours | Qwen hours |
|---|---:|---:|---:|
| Native | 1,400 | 2.141 | 1.959 |
| P-T | 3,500 | 5.191 | 4.981 |
| M0 | 3,500 | 7.092 | 6.166 |
| Forced recall | 700 | 1.530 | 1.507 |
| Evidence only | 700 | 0.109 | 0.065 |

The forecast in results/E29_transfer/pilot.json reproduced from the journal. Each cell contributes its measured mean wall time including warm diagnostics multiplied by 35 remaining answers. Adding reloads gives 30.74 hours for 9,800 answers. The ledger already charges 4.49 hours, including technical checks and the interrupted attempt. Projected total is 35.24 hours, leaving 12.76 hours of headroom. Rounded values may differ in the last digit. The pilot remains part of the fixed 11,200-answer panel.
