# D6c · Stratified Evidence-Recall Analysis (Offline)

This report stratifies the `P-T` (B = 16,384) answers from **E30 / D6c** (Gemma 3 12B IT, Q6_K weights, Q8_0 KV, native local/global attention) by whether every annotated evidence span was retained in the selected prompt (`all_hit`: `all(hits) == True`) versus missing at least one annotated span (`miss`: `all(hits) == False`). No GPU inference was run and no historical output was modified.

> **Observational / non-causal interpretation.** Every association below is strictly **observational and descriptive**, not causal. Even *within* a single task, question and document difficulty remain confounded with retrieval success (harder questions, deeper evidence, or denser distractors may simultaneously lower span recall and reader accuracy). Pooled rows additionally mix tasks with different baselines and recall rates (for example, `S2` and `CR1` retain nearly all spans while `qa2` and `qa3` have zero `all_hit` questions at 128K). This stratification cannot identify the causal effect of retaining missing spans.

> **BABILong ID overlap disclosure.** Of the 400 BABILong question IDs in `results/E30_native/manifest.json` (200 at 64K and 200 at 128K), **400/400** overlap with `results/E20_grid/runs.jsonl` (Qwen3-8B P-T/M0). The Gemma 3 12B IT reader and the paired full-context native comparison (`N0-G` vs. `P-T`) are independent of E20, but BABILong inputs are not fresh unseen questions.

## Validation checks

- **Source files:** `results/E30_native/runs.jsonl` and `results/E30_native/manifest.json`.
- **128K slice (`arm == "pt"`, `k == 128`):** 360 questions verified (9 tasks × 40 each), 0 duplicate IDs, exact ID-set match to `manifest.json`, 100% `status == "ok"`, `all_hit == all(hits)` and `recall == mean(hits)` on all 360 rows.
- **64K slice (`arm == "pt"`, `k == 64`):** 360 questions verified (9 tasks × 40 each), 0 duplicate IDs, exact ID-set match to `manifest.json`, 100% `status == "ok"`, `all_hit == all(hits)` and `recall == mean(hits)` on all 360 rows.
- **Separation:** 64K and 128K are analyzed strictly separately and are never pooled together.
- **Intervals:** 95% Wilson score intervals (`z = 1.959964`) are descriptive per stratum (unadjusted for multiplicity; `—` denotes empty stratum with `n = 0`).
- **CSV output:** [d6c_recall_by_task.csv](../paper/tables/d6c_recall_by_task.csv).

## Primary analysis: 128K (`k == 128`, N = 360)

Pooled 128K verification check: **`all_hit` 129/177 (72.88%, 95% Wilson CI [65.90%, 78.89%])** versus **`miss` 73/183 (39.89%, 95% Wilson CI [33.07%, 47.12%])**. Overall 128K P-T: 202/360 (56.11%).

### By task (128K)

| Group | All retained (`all_hit`): k/n | Accuracy | 95% Wilson CI | Mean recall | Missing >=1 span (`miss`): k/n | Accuracy | 95% Wilson CI | Mean recall |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| `synth:S2_multikey` | 33/40 | 82.50% | [68.05%, 91.25%] | 1.0000 | 0/0 | — | — | — |
| `synth:S2_multivalue` | 24/40 | 60.00% | [44.60%, 73.65%] | 1.0000 | 0/0 | — | — | — |
| `babilong:qa1` | 2/6 | 33.33% | [9.68%, 70.00%] | 1.0000 | 20/34 | 58.82% | [42.22%, 73.63%] | 0.4873 |
| `babilong:qa2` | 0/0 | — | — | — | 5/40 | 12.50% | [5.46%, 26.11%] | 0.3117 |
| `babilong:qa3` | 0/0 | — | — | — | 13/40 | 32.50% | [20.08%, 47.98%] | 0.3195 |
| `babilong:qa4` | 19/35 | 54.29% | [38.19%, 69.53%] | 1.0000 | 5/5 | 100.00% | [56.55%, 100.00%] | 0.5000 |
| `babilong:qa5` | 2/2 | 100.00% | [34.24%, 100.00%] | 1.0000 | 29/38 | 76.32% | [60.79%, 87.01%] | 0.5370 |
| `code:CR1` | 37/37 | 100.00% | [90.59%, 100.00%] | 1.0000 | 1/3 | 33.33% | [6.15%, 79.23%] | 0.0000 |
| `code:CR2@a2` | 12/17 | 70.59% | [46.87%, 86.72%] | 1.0000 | 0/23 | 0.00% | [0.00%, 14.31%] | 0.4891 |

### By task family and pooled (128K)

| Group | All retained (`all_hit`): k/n | Accuracy | 95% Wilson CI | Mean recall | Missing >=1 span (`miss`): k/n | Accuracy | 95% Wilson CI | Mean recall |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| `family:S2` | 57/80 | 71.25% | [60.54%, 80.01%] | 1.0000 | 0/0 | — | — | — |
| `family:BABILong` | 23/43 | 53.49% | [38.92%, 67.49%] | 1.0000 | 72/157 | 45.86% | [38.26%, 53.66%] | 0.4122 |
| `family:CR1` | 37/37 | 100.00% | [90.59%, 100.00%] | 1.0000 | 1/3 | 33.33% | [6.15%, 79.23%] | 0.0000 |
| `family:CR2` | 12/17 | 70.59% | [46.87%, 86.72%] | 1.0000 | 0/23 | 0.00% | [0.00%, 14.31%] | 0.4891 |
| `pooled_128k` | 129/177 | 72.88% | [65.90%, 78.89%] | 1.0000 | 73/183 | 39.89% | [33.07%, 47.12%] | 0.4152 |

## Secondary descriptive analysis: 64K (`k == 64`, N = 360)

Pooled 64K check: **`all_hit` 146/200 (73.00%, 95% Wilson CI [66.46%, 78.68%])** versus **`miss` 71/160 (44.38%, 95% Wilson CI [36.90%, 52.12%])**. Overall 64K P-T: 217/360 (60.28%).

### By task (64K)

| Group | All retained (`all_hit`): k/n | Accuracy | 95% Wilson CI | Mean recall | Missing >=1 span (`miss`): k/n | Accuracy | 95% Wilson CI | Mean recall |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| `synth:S2_multikey` | 30/40 | 75.00% | [59.81%, 85.81%] | 1.0000 | 0/0 | — | — | — |
| `synth:S2_multivalue` | 32/40 | 80.00% | [65.24%, 89.50%] | 1.0000 | 0/0 | — | — | — |
| `babilong:qa1` | 4/9 | 44.44% | [18.88%, 73.33%] | 1.0000 | 17/31 | 54.84% | [37.77%, 70.84%] | 0.5758 |
| `babilong:qa2` | 0/1 | 0.00% | [0.00%, 79.35%] | 1.0000 | 11/39 | 28.21% | [16.54%, 43.78%] | 0.4168 |
| `babilong:qa3` | 0/0 | — | — | — | 13/40 | 32.50% | [20.08%, 47.98%] | 0.4472 |
| `babilong:qa4` | 20/38 | 52.63% | [37.26%, 67.52%] | 1.0000 | 2/2 | 100.00% | [34.24%, 100.00%] | 0.5000 |
| `babilong:qa5` | 3/4 | 75.00% | [30.06%, 95.44%] | 1.0000 | 28/36 | 77.78% | [61.92%, 88.28%] | 0.6269 |
| `code:CR1` | 40/40 | 100.00% | [91.24%, 100.00%] | 1.0000 | 0/0 | — | — | — |
| `code:CR2@a2` | 17/28 | 60.71% | [42.41%, 76.43%] | 1.0000 | 0/12 | 0.00% | [0.00%, 24.25%] | 0.5486 |

### By task family and pooled (64K)

| Group | All retained (`all_hit`): k/n | Accuracy | 95% Wilson CI | Mean recall | Missing >=1 span (`miss`): k/n | Accuracy | 95% Wilson CI | Mean recall |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| `family:S2` | 62/80 | 77.50% | [67.21%, 85.27%] | 1.0000 | 0/0 | — | — | — |
| `family:BABILong` | 27/52 | 51.92% | [38.69%, 64.90%] | 1.0000 | 71/148 | 47.97% | [40.08%, 55.97%] | 0.5106 |
| `family:CR1` | 40/40 | 100.00% | [91.24%, 100.00%] | 1.0000 | 0/0 | — | — | — |
| `family:CR2` | 17/28 | 60.71% | [42.41%, 76.43%] | 1.0000 | 0/12 | 0.00% | [0.00%, 24.25%] | 0.5486 |
| `pooled_64k` | 146/200 | 73.00% | [66.46%, 78.68%] | 1.0000 | 71/160 | 44.38% | [36.90%, 52.12%] | 0.5134 |

## Key descriptive patterns

- **Pooled gap is heavily confounded by task composition.** `synth:S2_multikey`, `synth:S2_multivalue`, and `code:CR1` account for 117/177 `all_hit` cases at 128K (and 120/200 at 64K), whereas `babilong:qa2` and `babilong:qa3` contribute 0 `all_hit` cases at 128K (and 1/80 at 64K).
- **Within-task contrasts diverge sharply by task.** At 128K, `code:CR2@a2` shows a large observational separation (12/17 = 70.59% with all spans retained vs. 0/23 = 0.00% when missing at least one span), and `code:CR1` scores 37/37 (100.00%) vs. 1/3 (33.33%). By contrast, on BABILong tasks where annotated spans include every story fact rather than minimal supporting facts (`qa1`, `qa4`), small `all_hit` counts do not outperform `miss` rows (`qa1`: 2/6 vs. 20/34; `qa4`: 19/35 vs. 5/5). These small strata have wide Wilson intervals and cannot separate recall from item difficulty or annotation granularity.
- **Unconfounded causal testing** would require a controlled intervention (such as forced-recall vs. standard selection on matched IDs, as run separately in D4/D6b for Qwen3-8B and GLM-4-9B-0414) rather than post-hoc stratification.

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts/analyze_d6c_recall.py
```

Related reports: [D6c native comparison](D6c_native.md) · [D7 code structure graph](D7_code_graph.md) · [D9 integrated summary](D9_local.md).
