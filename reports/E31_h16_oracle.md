# E31 · H16 Oracle and Distractor Diagnostic (Post-Hoc)

**Epistemic status: Post-hoc mechanistic diagnostic (`D-091`, protocol [`h16_oracle_diagnostic_v1.md`](../paper/protocols/h16_oracle_diagnostic_v1.md)).** E31 was designed and executed *after* observing `E30` (`D6c`) results and does **not** amend, re-test, or replace the confirmatory `H16` verdict (`reports/D6c_native.md`).

On the exact `360` paired 128K questions from `E30` (Gemma 3 12B IT `Q6_K`, `q8_0` KV cache, native `131,072`-token window, seed `3`), reusing saved `E30` `N0-G` (`native`) and `P-T` (`pt`) cold rows without rerunning them, this diagnostic separates three contributors to the `57.22 pp` gap between full-input `N0-G` (`33.06%`) and isolated gold evidence (`oracle_only`, `90.28%`):

1. **Primary diagnostic contrast (`Delta_similar_random = C5 - C4`):** Replacing deterministic random non-evidence pages (`oracle_random_16k`, `70.28%`) with the highest-ranked non-evidence pages from the frozen hybrid retriever (`oracle_similar_16k`, `65.28%`) at matched token length (`mean |C5 - C4| = 131.5 tok`) lowers the equally weighted 9-task mean by **`-5.00 pp`** (`95% CI [-9.72, -0.56]`, `97.5% sensitivity CI [-10.28, +0.28]`, `30` wins / `48` losses / `282` ties). The 95% interval excludes zero; the conservative 97.5% interval narrowly includes zero.
2. **Secondary diagnostic contrast (`Delta_random_oracle = C4 - C3`, *confounded*):** Expanding isolated gold evidence (`oracle_only`, `90.28%`, mean `298.5` formatted tokens) with `~16K` tokens of random same-document non-evidence pages (`oracle_random_16k`, `70.28%`, mean `16,258.2` formatted tokens) lowers accuracy by **`-20.00 pp`** (`95% CI [-24.44, -15.56]`, `97.5% CI [-25.28, -14.72]`, `11W/83L/266T`). **Confound disclosure:** this contrast jointly bundles total context length, positional separation, and irrelevant same-document content and cannot isolate any single factor alone.
3. **Descriptive comparison against saved `E30` `P-T` (`56.11%`):** Guaranteeing complete gold-evidence retention inside `~16K` hard-distractor pages (`oracle_similar_16k`, `65.28%`) scores **`+9.17 pp`** above `P-T` (`95% CI [+4.17, +14.17]`, `97.5% CI [+3.61, +14.72]`, `62W/29L/269T`), led by `code:CR2@a2` (`+32.50 pp`) and `babilong:qa2` (`+30.00 pp`). Even so, `oracle_only` (`90.28%`) remains `+34.17 pp` above `P-T` and `+25.00 pp` above `oracle_similar_16k`, and `babilong:qa2` (`72.5%`), `qa3` (`77.5%`), and `qa4` (`75.0%`) fall below `100%` even on isolated gold evidence alone.

Artifacts: [Audit](../results/E31_h16_oracle/audit.csv) · [Manifest](../results/E31_h16_oracle/manifest.json) · [Freeze](../results/E31_h16_oracle/freeze.json) · [Summary JSON](../results/E31_h16_oracle/summary.json) · [Contrasts CSV](../results/E31_h16_oracle/contrasts.csv) · [Conditions CSV](../results/E31_h16_oracle/conditions.csv) · [Paper table (summary)](../paper/tables/e31_h16_oracle_summary.csv) · [Paper table (contrasts)](../paper/tables/e31_h16_oracle_contrasts.csv) · [Loads](../results/E31_h16_oracle/loads.jsonl) · [Clock](../results/E31_h16_oracle/clock.json)

---

## 1. Panel-Level Summary (`N = 360`, Equal-Task 9-Task Mean)

| Condition | Source | Correct / 360 | Accuracy | Mean Span Recall | Mean `selected` tok | Mean `formatted` tok | Mean Gold tok | Mean Distractor tok | Mean Gap/Hdr tok | Mean Prefill (s) | Mean Decode (s) | Mean Wall (s) | Peak VRAM (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native` (`N0-G`) | Saved `E30` | `119` | `33.06%` | `1.0000` | `125,109.9` | `125,109.9` | — | — | — | `65.40` | `0.74` | `66.54` | `22.39` |
| `pt` (`P-T`) | Saved `E30` | `202` | `56.11%` | `0.7027` | `16,368.6` | `16,534.6` | — | — | — | `6.54` | `0.77` | `11.46` | `22.38` |
| `oracle_only` (`C3`) | New `E31` | `325` | `90.28%` | `1.0000` | `132.5` | `298.5` | `90.1` | `0.0` | `42.4` | `0.18` | `0.52` | `0.89` | `15.67` |
| `oracle_random_16k` (`C4`) | New `E31` | `253` | `70.28%` | `1.0000` | `16,092.2` | `16,258.2` | `90.1` | `15,682.1` | `320.0` | `6.41` | `0.51` | `7.13` | `15.73` |
| `oracle_similar_16k` (`C5`) | New `E31` | `235` | `65.28%` | `1.0000` | `16,054.4` | `16,220.4` | `90.1` | `15,716.8` | `247.5` | `6.41` | `0.63` | `7.25` | `15.73` |

Note: `E31` runs did not load the embedding model at inference time (frozen page selections were precomputed and hash-verified), accounting for the lower peak VRAM (`15.73 GiB` vs. `22.38 GiB` in `E30`) and shorter cold wall time (`7.13–7.25 s` vs. `11.46 s` including `3.58 s` fresh indexing in `E30`). `oracle_only` is an evidence-sufficiency diagnostic, **not** claimed as a universal upper bound or ceiling.

![Accuracy across all 5 conditions](../results/E31_h16_oracle/accuracy_by_task.png)

---

## 2. Paired Contrasts (10,000 Document-Clustered Bootstrap Draws, Seed `0`)

The bootstrap replicates `E30`'s exact `k = 128` RNG stream (verified draw-for-draw against `results/E30_native/contrasts.csv`: `PT_minus_N0G = +23.06 pp`, `95% [+17.50, +28.61]`, `97.5% [+16.67, +29.17]`). `code:CR1` and `code:CR2@a2` share repository-stratified draws across their `40` shared source documents. `G6` (`N = 320`) excludes `code:CR2@a2` (which missed the `E28` 8K readiness floor). No family-wise multiplicity adjustment is applied across diagnostic/descriptive contrasts.

### Panel (`N = 360`) and `G6` (`N = 320`)

| Contrast | Role | Scope | `A` vs `B` | Delta (pp) | 95% Paired CI (pp) | 97.5% Sensitivity CI (pp) | W / L / T |
|---|---|---|---:|---:|---|---|---:|
| `Delta_similar_random` (`C5 - C4`) | **Primary diagnostic** | `panel` | `65.28%` vs `70.28%` | **`-5.00`** | `[-9.72, -0.56]` | `[-10.28, +0.28]` | `30 / 48 / 282` |
| `Delta_similar_random` (`C5 - C4`) | Primary diagnostic | `G6` | `65.62%` vs `70.94%` | `-5.31` | `[-10.00, -0.62]` | `[-10.63, +0.00]` | `24 / 41 / 255` |
| `Delta_random_oracle` (`C4 - C3`) | **Secondary (confounded)** | `panel` | `70.28%` vs `90.28%` | **`-20.00`** | `[-24.44, -15.56]` | `[-25.28, -14.72]` | `11 / 83 / 266` |
| `Delta_random_oracle` (`C4 - C3`) | Secondary (confounded) | `G6` | `70.94%` vs `89.38%` | `-18.44` | `[-23.13, -13.44]` | `[-23.75, -12.81]` | `11 / 70 / 239` |
| `C5_minus_PT` | Descriptive vs. `E30` | `panel` | `65.28%` vs `56.11%` | `+9.17` | `[+4.17, +14.17]` | `[+3.61, +14.72]` | `62 / 29 / 269` |
| `C5_minus_PT` | Descriptive vs. `E30` | `G6` | `65.62%` vs `59.38%` | `+6.25` | `[+1.25, +11.25]` | `[+0.62, +11.88]` | `46 / 26 / 248` |
| `C4_minus_PT` | Descriptive vs. `E30` | `panel` | `70.28%` vs `56.11%` | `+14.17` | `[+8.89, +19.44]` | `[+8.33, +20.28]` | `79 / 28 / 253` |
| `C4_minus_PT` | Descriptive vs. `E30` | `G6` | `70.94%` vs `59.38%` | `+11.56` | `[+5.94, +17.19]` | `[+5.31, +17.81]` | `65 / 28 / 227` |
| `C3_minus_PT` | Descriptive vs. `E30` | `panel` | `90.28%` vs `56.11%` | `+34.17` | `[+29.17, +39.17]` | `[+28.33, +39.73]` | `135 / 12 / 213` |
| `C3_minus_PT` | Descriptive vs. `E30` | `G6` | `89.38%` vs `59.38%` | `+30.00` | `[+24.69, +35.31]` | `[+23.75, +36.25]` | `108 / 12 / 200` |
| `C5_minus_N0G` | Descriptive vs. `E30` | `panel` | `65.28%` vs `33.06%` | `+32.22` | `[+26.67, +37.78]` | `[+25.83, +38.33]` | `136 / 20 / 204` |
| `C4_minus_N0G` | Descriptive vs. `E30` | `panel` | `70.28%` vs `33.06%` | `+37.22` | `[+31.94, +42.22]` | `[+31.39, +43.06]` | `144 / 10 / 206` |
| `C3_minus_N0G` | Descriptive vs. `E30` | `panel` | `90.28%` vs `33.06%` | `+57.22` | `[+52.22, +62.22]` | `[+51.39, +63.06]` | `216 / 10 / 134` |
| `PT_minus_N0G` | `E30` parity check | `panel` | `56.11%` vs `33.06%` | `+23.06` | `[+17.50, +28.61]` | `[+16.67, +29.17]` | `112 / 29 / 219` |

![Primary and secondary diagnostic contrast forest plots](../results/E31_h16_oracle/contrasts.png)

---

## 3. Per-Task Breakdown (`n = 40` per task)

| Task | `N0-G` | `P-T` | `C3` `oracle_only` | `C4` `random_16k` | `C5` `similar_16k` | `C5 - C4` [95% CI] | `C4 - C3` [95% CI] | `C5 - P-T` [95% CI] |
|---|---:|---:|---:|---:|---:|---|---|---|
| `synth:S2_multikey` | `45.0%` | `82.5%` | `100.0%` | `100.0%` | `82.5%` | `-17.50 [-30.00, -7.50]` | `+0.00 [+0.00, +0.00]` | `+0.00 [+0.00, +0.00]` |
| `synth:S2_multivalue` | `5.0%` | `60.0%` | `100.0%` | `60.0%` | `75.0%` | `+15.00 [+0.00, +30.00]` | `-40.00 [-55.00, -25.00]` | `+15.00 [-2.50, +32.50]` |
| `babilong:qa1` | `25.0%` | `55.0%` | `100.0%` | `77.5%` | `70.0%` | `-7.50 [-22.50, +7.50]` | `-22.50 [-35.00, -10.00]` | `+15.00 [+2.50, +27.50]` |
| `babilong:qa2` | `12.5%` | `12.5%` | `72.5%` | `42.5%` | `42.5%` | `+0.00 [-17.50, +17.50]` | `-30.00 [-50.00, -10.00]` | `+30.00 [+12.50, +47.50]` |
| `babilong:qa3` | `27.5%` | `32.5%` | `77.5%` | `40.0%` | `22.5%` | `-17.50 [-32.50, -5.00]` | `-37.50 [-55.00, -20.00]` | `-10.00 [-30.00, +10.00]` |
| `babilong:qa4` | `32.5%` | `60.0%` | `75.0%` | `62.5%` | `62.5%` | `+0.00 [-12.50, +12.50]` | `-12.50 [-27.50, +2.50]` | `+2.50 [-12.50, +17.50]` |
| `babilong:qa5` | `72.5%` | `77.5%` | `90.0%` | `87.5%` | `77.5%` | `-10.00 [-20.00, -2.50]` | `-2.50 [-12.50, +7.50]` | `+0.00 [-10.00, +10.00]` |
| `code:CR1` | `60.0%` | `95.0%` | `100.0%` | `97.5%` | `92.5%` | `-5.00 [-12.50, +2.50]` | `-2.50 [-7.50, +0.00]` | `-2.50 [-12.50, +7.50]` |
| `code:CR2@a2` | `17.5%` | `30.0%` | `97.5%` | `65.0%` | `62.5%` | `-2.50 [-17.50, +12.50]` | `-32.50 [-45.00, -20.00]` | `+32.50 [+15.00, +50.00]` |

Task-level heterogeneity is substantial and is reported in full without post-hoc subgroup selection:
- `synth:S2_multikey` scored `100.0%` with random distractors (`C4`) but fell to `82.5%` (`0W/7L/33T`) with hard distractors (`C5`), matching `P-T` on every single example (`40/40` ties).
- `babilong:qa3` (`-17.50 pp`, `97.5% [-32.50, -2.50]`) and `babilong:qa5` (`-10.00 pp`, `97.5% [-22.50, +0.00]`) also dropped under hard distractors.
- `synth:S2_multivalue` moved in the opposite direction (`+15.00 pp`, `95% [+0.00, +30.00]`, `8W/2L/30T`), though its 95% lower bound equals zero; `S2_multivalue` also showed the largest random-distractor drop (`-40.00 pp` from `C3` to `C4`).

---

## 4. Observational Breakdown by `E30` `P-T` Span-Retention Strata

*Strictly descriptive / observational (not causal):* stratifying the `360` questions by whether `E30` `P-T` retained all annotated gold spans (`all_hit`, `n = 177`) or missed at least one (`miss`, `n = 183`) shows two distinct patterns:

| Group | `P-T` Stratum | `n` | `N0-G` | `P-T` | `C3` `oracle_only` | `C4` `random_16k` | `C5` `similar_16k` |
|---|---|---:|---:|---:|---:|---:|---:|
| `panel` | `all_hit` | `177` | `33.9%` | `72.9%` | `94.9%` | `79.7%` | `76.8%` |
| `panel` | `miss` | `183` | `32.2%` | `39.9%` | `85.8%` | `61.2%` | `54.1%` |
| `code:CR2@a2` | `all_hit` | `17` | `17.6%` | `70.6%` | `100.0%` | `82.4%` | `70.6%` |
| `code:CR2@a2` | `miss` | `23` | `17.4%` | `0.0%` | `95.7%` | `52.2%` | `56.5%` |
| `babilong:qa1` | `all_hit` | `6` | `50.0%` | `33.3%` | `100.0%` | `83.3%` | `83.3%` |
| `babilong:qa1` | `miss` | `34` | `20.6%` | `58.8%` | `100.0%` | `76.5%` | `67.6%` |
| `babilong:qa4` | `all_hit` | `35` | `31.4%` | `54.3%` | `74.3%` | `57.1%` | `57.1%` |
| `babilong:qa4` | `miss` | `5` | `40.0%` | `100.0%` | `80.0%` | `100.0%` | `100.0%` |

1. On the `183` `P-T` `miss` questions, supplying missing gold evidence inside `~16K` hard-distractor pages (`C5`) raises accuracy from `39.9%` to `54.1%` (`+14.2 pp`; on `CR2@a2` `miss`, from `0.0%` to `56.5%`).
2. Even on the `177` `P-T` `all_hit` questions, accuracy rises from `72.9%` (`P-T`) / `76.8%` (`C5`) to `94.9%` on `oracle_only`, showing that distractor/length interference inside `16K` accounts for substantial residual error even when retrieval recall is `100%`. Note also that `oracle_only` is `85.8%` on `miss` vs. `94.9%` on `all_hit`, confirming that question difficulty differed between the two observational strata in `D6c`.

Full per-task strata are stored in [`results/E31_h16_oracle/strata_by_pt_recall.csv`](../results/E31_h16_oracle/strata_by_pt_recall.csv).

---

## 5. Verification, Audit & Limitations

- **Input validation:** `360` questions × `3` conditions = `1,080` prompts; `360/360` exact span-for-span `E30` `P-T` hybrid retriever parity (with `float16` ingest rounding); two full builds byte-identical (`sha256=cc1cb22921eed49bf019089dcdf214a6dcd96a9b94cff2aefb1bff3237afbc8e`); `0` gold-span overlaps in distractors; `1,080/1,080` `gold_hit_all=True`; `selected_content_tokens <= 16,384` (max `1,322` for `C3`, `16,384` for `C4`, `16,378` for `C5`); max `formatted_reserve = 17,487 / 131,072`.
- **Length matching (`C5 - C4` executed `selected_content_tokens`, `n = 360`):** mean `-37.82` tokens (`-0.23%`), median `-35.00`, range `[-483, +265]`, mean `|diff| = 131.54` (`0.80%`), p95 `|diff| = 342.20`, max `|diff| = 483`. Mean gap/header tokens differed slightly (`247.5` for `C5` vs. `320.0` for `C4`) because top-ranked non-evidence pages are slightly more contiguous in document order than randomly sampled pages.
- **Journal & runtime audit:** `1,081` total attempts (`1,080` `ok`, `1` transient pilot failure on `oracle_random_16k/e30-babilong-qa2-128k-001` due to a CUDA illegal memory access in `launch_mul_mat_q`, preserved in `audit.csv` with `resolved=True` and succeeded on retry). Zero failures in the remaining `1,026`-output full run. `0` missing cells, `0` duplicate successes, `0` unresolved attempts; all `1,080` `E31` scores and all `720` reused `E30` 128K scores recomputed identically. Total clock charged: **`5,780.6 s` (`96.34 min` = `1.61 h` of `12 h` cap)** across `3` server loads. Peak VRAM: **`15.73 GiB`**.
- **Assembly parity note:** Text tasks (`7/9`, `280/360`) use `expand_text` with `\n[...]\n` gap markers (no headers); code tasks (`2/9`, `80/360`) use `PCMCode`'s `# file: <path> (lines a-b)\n` headers and `# [...]\n` (or `\n# [...]\n`) gap markers, splitting contiguous spans at file starts so each run carries its own file header.
- **Key limitations:**
  - Strictly post-hoc diagnostic; does not alter `H16` or any confirmatory `H1`–`H16` verdict.
  - All `200` 128K BABILong question IDs (and `400/400` in `E30`) overlapped with `E20`.
  - `Delta_random_oracle` (`-20.00 pp`) confounds context length, positional separation, and irrelevant content.
  - `Delta_similar_random` (`-5.00 pp`) excludes zero at `95%` (`[-9.72, -0.56]`) but narrowly crosses zero at `97.5%` (`[-10.28, +0.28]`).
  - Single reader (`gemma3_12b_it_q6kv8`), single quantization (`Q6_K` weights, `q8_0` KV), single seed (`3`), single length (`128K`).
  - Minor residual prompt differences between `C5` (exact merged gold spans, `<= 16,384` cap, file-split code headers) and saved `E30` `P-T` (whole selected pages, 32 nominal text pages occasionally slightly above `16,384`).
