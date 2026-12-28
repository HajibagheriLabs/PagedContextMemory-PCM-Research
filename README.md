# Paged Context Memory (PCM)

> **Context capacity does not guarantee effective context utilization.** Useful reach across long documents is governed by **evidence selection**, **task structure**, **reader capability**, and **context representation**—not by nominal window size alone.

PCM stores a document outside the model, selects question-relevant pages (optionally augmented by a code definition graph), and delivers them in source order without retraining or expanding the reader's native attention window. All experiments evaluate exact reach, paired accuracy, and separate secondary resource outcomes (tokens, cold vs. warm latency, memory, and modeled FLOPs) on a single RTX 3090 (24 GB VRAM).

**Headline finding · H16 (native 128K window, Gemma 3 12B IT).** Even when an entire 128K document fits inside Gemma's native local/global attention window, selecting a 16,384-token subset raised accuracy from **33.06% (119/360)** to **56.11% (202/360)**—a paired gain of **+23.06 pp** (95% CI `[+17.50, +28.61]`, 97.5% sensitivity `[+16.67, +29.17]`). Logical prompts fell by **108,575 tokens (−86.78%)** and synchronized cold latency including fresh indexing fell from **66.54 s to 11.46 s (−55.07 s, −82.77%)**. On matched valid warm repeats (`N=317`), the saving was **0.183 s** (`[−0.236, −0.127]`); across all 1,440 repeats (64K + 128K), 103 changed output tokens (78 on CR2).

**Local gate decision · G8 failed under both rules.** Original G8 required broad reach (`H7-256K`) and `≥10×` prompt reduction with noninferior accuracy (`H8`). Revised G8 under [D-073](reports/context_reassessment.md) drops the token-ratio gate, leaving `H7-256K` and `H8-R`. Broad reach failed either way (only `S1` and `S2` reached 256K/1M out of five eligible families), so no GPU rental is recommended and 256K dense baselines remain untested.

[D6c native 128K](reports/D6c_native.md) · [D6c stratified recall](reports/D6c_recall_stratified.md) · [D7 code structure graph](reports/D7_code_graph.md) · [D9 integrated summary](reports/D9_local.md) · [Claim registry](paper/provenance/claim_registry.csv) · [Decision log](DEVIATIONS.md)

---

## Executive Snapshot

| Question | Result | Status | Primary evidence |
|---|---|---|---|
| Does paging help **inside** a native 128K window? (`H16`) | Gemma 3 12B IT: **33.06% → 56.11%** (`+23.06 pp`, `[+17.50, +28.61]`, `N=360`) | **Supported** | [D6c native](reports/D6c_native.md) |
| Do code definition graphs repair linked retrieval? (`H13`) | `def3`: CR2 **23.0% → 90.5%** (`+67.50 pp`, `135W/0L`); CR1 `+1.00 pp` point est. | **Supported** (4/5 challengers pass; nominal unadjusted CIs) | [D7 code graph](reports/D7_code_graph.md) |
| How far does a 32K reader reach on fixed retrieval? (`H7`) | `S1` 100%, `S2` 96% at 1M; `BABILong` 32K, `CR1` 8K, `CR2` 16K (`2/5` families) | **Failed** (weak & strong, 256K & 1M) | [D4 extension](reports/D4_extension_8b.md) |
| Does fixed paging match dense YaRN / native 256K 4B? (`H8`, `H9`) | `H8`: `+8.06 pp`, `5.769×` tokens (`<10×`); `H9`: `+0.56 pp`, `5.769×` (`<15×`) | **Orig. failed**; `H8-R` retro. pass, `H9-R` pooled pass | [D5](reports/D5_dense_8b.md) · [D6](reports/D6_readers.md) |
| Does adaptive budgeting save tokens safely? (`H11(c)`) | `P-A − P-T`: **−1.44 pp** `[−2.73, −0.20]`, **−70.32%** prompt tokens (`N=3,050`) | **Supported** (real loss inside `−3 pp` margin) | [D4 extension](reports/D4_extension_8b.md) |
| Does continuous retention transfer to GLM-4-9B? (`H15`) | `S1` 256K; `S2` fell to **62.5%** at 16K (`ECL90=8K`), though `+57.50 pp` vs. M0 at 256K | **Failed** | [D6b transfer](reports/D6b_transfer.md) |
| Does training-free KV-page stitching work? (`H3`, `G2`) | **−18.38 to −19.92 pp** vs. text (`340×` lower query prefill) | **Failed** (`H3`, `H3-R`, `G2`) | [A6 KV mode](reports/A6_kv.md) |
| Does a text graph help multi-fact BABILong? (`H2`) | Best gain **+4.0 pp** `[0.0, +8.0]` (`<+5 pp` criterion) | **Failed** | [A5 pillars 1–2](reports/A5_pillars12.md) |
| Does demand paging pass training? (`H14`, `H14-R`) | `direct`: `0/7` valid searches (`+3.33 pp`); `bridge`: `9/12` valid (`+0.00 pp`) | **Untested** (stopped on D8 train gate) | [D8 demand paging](reports/D8_demand_paging.md) |

---

## Primary Finding: Selection Helps Inside a Native 128K Window (H16)

In [E30 / D6c](reports/D6c_native.md), Gemma 3 12B IT (Q6_K weights, Q8_0 KV, native local/global attention: 40 local layers with span 1,024 and 8 global layers) read identical sources under full input (`N0-G`) and `P-T` (`B=16,384`, 512-token text pages / D2 code units, document order, seed 3).

| Regime (`N=360` paired) | Metric | Full input (`N0-G`) | Paged (`P-T`) | `P-T − N0-G` `[95% CI]` | `97.5%` sensitivity | Saving |
|---|---|---:|---:|---:|---:|---:|
| **128K cold** (primary) | Accuracy | 33.06% (119/360) | **56.11%** (202/360) | **+23.06 pp** `[+17.50, +28.61]` | `[+16.67, +29.17]` | — |
| **128K cold** | Logical prompt tokens | 125,110 | **16,535** | −108,575 `[−108,785, −108,365]` | `[−108,812, −108,330]` | **86.78%** |
| **128K cold** | Latency incl. fresh index | 66.54 s | **11.46 s** | −55.07 s `[−55.35, −54.80]` | `[−55.39, −54.76]` | **82.77%** |
| **128K warm** (`N=317` matched) | Repeat latency | 0.987 s | **0.804 s** | −0.183 s `[−0.236, −0.127]` | `[−0.245, −0.119]` | 18.51% |
| **64K cold** (descriptive) | Accuracy | 50.00% (180/360) | 60.28% (217/360) | +10.28 pp `[+5.00, +15.56]` | `[+4.44, +16.39]` | — |
| **64K warm** (`N=322` matched) | Repeat latency | 0.832 s | 0.878 s | +0.046 s `[−0.135, +0.270]` | `[−0.148, +0.305]` | −5.52% |

- **Cold vs. warm separation:** Cold latency includes fresh per-question indexing (`3.58 s` mean at 128K; `1.86 s` at 64K); index amortization across shared code questions is an estimate, not a measured cold speedup. Warm timing requires matching output tokens and positive cache reuse in both arms; across 1,440 repeats, 103 changed outputs (78 on CR2).
- **G6-eligible sensitivity (128K, excluding CR2, `N=320`):** `+24.38 pp` `[+18.44, +30.31]`. Modeled compute averaged `0.568` vs. `4.056` PFLOP at 128K (unmeasured on hardware).
- **Offline stratified recall (strictly observational):** The [D6c stratified recall analysis](reports/D6c_recall_stratified.md) ([CSV](paper/tables/d6c_recall_by_task.csv)) reports 128K `P-T` accuracy of **129/177 (72.88%, 95% Wilson CI `[65.90%, 78.89%]`)** when all annotated spans are retained versus **73/183 (39.89%, `[33.07%, 47.12%]`)** when at least one span is missing (64K separately: **146/200 [73.00%]** vs. **71/160 [44.38%]**). This association is **descriptive and non-causal**—question/document difficulty remains confounded within tasks and pooled rows mix task baselines. **Overlap disclosure:** all **400/400** BABILong IDs in D6c overlapped with E20 (the Gemma reader and `N0-G` vs. `P-T` comparison are independent).
- **Scope:** D6c tests selection *inside* a native 131,072-token window on one reader and one seed (seed 3). It does not establish extension beyond the native window or isolate an architectural cause.

---

## Code Structure Graphs Repair Multi-Hop Code Retrieval (H13)

After text graphs failed (`H2`: best `+4.0 pp [0.0, +8.0]` in [A5](reports/A5_pillars12.md)), [E24 / D7](reports/D7_code_graph.md) tested five prespecified graph challengers registered in [D-076](DEVIATIONS.md) on Qwen3-8B Q8_0 (512-token code pages, `B*=16,384`, pooled 128K + 256K, `N=200` per task, 200 clusters, 10,000 draws, seed 0). Every variant shares the same token-counted header-aware page fill.

| Variant | CR2@a2 (`N=200`) | CR2 Δ `[95% CI]` (nominal) | CR2 W/L | CR1 (`N=200`) | CR1 Δ `[95% CI]` (nominal) | CR1 W/L | CR3 (`N=200`) | Code.Run (`N=100`) | H13 (D-076) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `none` (control) | 23.0% | +0.00 `[+0.00, +0.00]` | 0 / 0 | 75.0% | +0.00 `[+0.00, +0.00]` | 0 / 0 | 0.5% | 2.0% | — |
| `def1` | 59.0% | +36.00 `[+29.50, +42.50]` | 72 / 0 | 76.5% | +1.50 `[−1.50, +5.00]` | 7 / 4 | 0.0% | 2.0% | **Pass** |
| `def2` | 79.0% | +56.00 `[+49.00, +63.00]` | 112 / 0 | 75.5% | +0.50 `[−3.00, +4.50]` | 8 / 7 | 0.0% | 2.0% | **Pass** |
| **`def3`** | **90.5%** | **+67.50 `[+61.00, +74.00]`** | **135 / 0** | 76.0% | +1.00 `[−2.50, +4.50]` | 8 / 6 | 0.0% | 2.0% | **Pass** |
| `callers` | 22.0% | −1.00 `[−2.50, +0.00]` | 0 / 2 | 78.5% | +3.50 `[−0.50, +7.50]` | 12 / 5 | 0.5% | 2.0% | **Fail** |
| `ppr-code` | 79.0% | +56.00 `[+49.00, +63.00]` | 113 / 1 | 75.5% | +0.50 `[−4.00, +5.00]` | 11 / 10 | 0.0% | 2.0% | **Pass** |

**Required qualifications on H13:**
- **CR1 criterion is point-estimate only, NOT equivalence.** `def3` (`+1.00 pp`, 95% CI `[−2.50, +4.50]`)—and `def1`, `def2`, `ppr-code`—satisfied the registered `±2 pp` CR1 point-estimate rule; none of their confidence intervals establishes statistical equivalence within `±2 pp`.
- **Nominal unadjusted intervals.** All five challenger CIs are unadjusted nominal 95% percentile bootstrap intervals; allowing any one of five challengers to pass increases family-wise false-positive risk.
- **Diagnostics:** `CR3` scored `0.0%` for `def1`/`def2`/`def3`/`ppr-code` and `0.5%` for `none`/`callers` (post-floor-failure diagnostic, non-voting). `Code.Run` full scored `2.0%` across all six variants with identical prompts (`N=100`), so it cannot distinguish graph strategies.
- **Strict separation from D4 forced-recall:** The D4 diagnostic that forced gold evidence spans into the prompt at 256K (`14.3% → 92.0%` CR2) is an oracle intervention measuring selection loss *given ground-truth labels*. D7's `def3` result (`23.0% → 90.5%` pooled 128K+256K; complete CR2 evidence containment `48/200 → 195/200`) operates purely from the document's code graph without gold annotations.

---

## Reach, Replication, and Reader Comparisons (Qwen3 Family & GLM)

![Nine-task 8B means with logical prompt tokens](results/D9_local/figures/headline.png)

*Seed-zero means on S2 key/value, BABILong qa1–5, CR1, and CR2 across native (`N0`), fixed paging (`P-T`), adaptive paging (`P-A`), truncation (`M0`), dense YaRN (`M1`), forced recall (`FR`), and tight oracle (`M3t`). Only matched-ID comparisons support formal tests below.*

### Task-specific 1M retrieval vs. broad reach failure (H7, D4)

| Qwen3-8B task family (`B*=16,384`, seed 0) | Native 8K | PCM 128K | PCM 256K | PCM 1M (`N=50`) | ECL90 |
|---|---:|---:|---:|---:|---:|
| S1 · single needle | 100% | 100% | 100% | **100%** | **≥1M** |
| S2 · look-alike keys / multi-value | 99% | 93.0% | 95.3% | **96.0%** | **≥1M** |
| BABILong qa1–5 · facts in books | 61.2% | 50.4% | 50.0% | 44.4% | **32K** (55.0% vs. 55.08% at 64K) |
| CR1 · function default argument | 95% | 75.0% | 78.0% | 76.0% | **8K** (85.0% vs. 85.5% at 16K) |
| CR2@a2 · linked function chain | 100% | 27.0% | 14.3% | 6.0% | **16K** (70.0% vs. 90.0% at 32K) |

- **H7 fails** weak (`≥3/5` incl. BABILong & code) and strong (`5/5`) forms at both 256K and 1M. `BABILong-ext` has no ECL90 (floor `73.33% > 60.4%` ref).
- **Adaptive budgeting (`H11(c)` / `H11(c)-R`):** Across 3,050 pairs (2,600 clusters, 128K–1M), `P-A` averaged `4,904` tokens vs. `16,525` for `P-T` (**70.32% saved**, ratio `0.297`) with **−1.44 pp** `[−2.73, −0.20]`—clearing `−3 pp` by `0.27 pp` with a statistically distinguishable loss (larger on BABILong: `−8.2 pp` at 256K).
- **1M caveat:** 1M `P-T` uses `N=50`/task, single seed, substantial embedding cost (`904,768` mean index tokens; `31.39 s` observed), no 1M dense baseline, and no per-length VRAM peak.

### Dense YaRN and reader-scale comparisons (H8, H9, H10, H11, H12)

![Paired comparison of PCM and dense YaRN on the D5 panel](results/E21_dense_8b/paired.png)

- **Qwen3-8B vs. dense YaRN ([D5](reports/D5_dense_8b.md), `N=720`, 640 clusters, 64K + 128K):** `P-T` `467/720 (64.86%)` vs. `M1` `409/720 (56.81%)`, **+8.06 pp** `[+4.11, +12.04]`, `5.769×` dense/PCM logical tokens (`82.67%` saved; `16,549` vs. `95,476`). **Original `H8` failed** `≥10×`; **`H8-R` passes retrospectively** under [D-073](reports/context_reassessment.md). Subgroup split: `CR1` `+25.00 pp`, `CR2` `−22.50 pp`. Limitations: all 360 128K pairs overlap `E19` budget selection; 128K code used YaRN `4.1×` (`>4.0×` validated); KV differed (64K `f16`, 128K `q8_0`; separate 128K `q4_0` vs `q8_0` check changed `45/80` answers); observed times (`5.62 s` vs. `61.34 s`) reflect mixed cache/reuse states.
- **4B vs. native 256K 4B-Instruct-2507 ([D6](reports/D6_readers.md), `N=720` pooled):** Base 4B `P-T` (`65.83%`) vs. dense 2507 (`65.28%`): **+0.56 pp** `[−3.00, +4.18]`, `5.769×` tokens. **Original `H9` failed** `≥15×`; **`H9-R` passes pooled** under D-073. Same-reader 2507 `P-T` (`65.14%`) vs. dense 2507: **−0.14 pp** `[−3.67, +3.41]` (`H10(a)` passes pooled). Neither 4B comparison clears `−5 pp` at 64K alone (`−2.50 [−6.96, +1.96]` and `−3.61 [−8.09, +0.85]`). **`H10(b)` fails** (only S2 and CR1 reach 1M; CR2 falls to `4%`). Post-training differs in `H9`.
- **Effective budgets & scaling ([D6](reports/D6_readers.md)):** `H11(a)` supported (right-censored at `16,384`); **`H11(b)` failed** (base 4B gained `+5.60 pp [+0.40, +10.80]` moving past `L_eff=8,192`). **`H12` failed** at 14B (`−0.74 pp [−5.49, +4.44]`, `N=270` at 64K; misses `−5 pp` margin by `0.49 pp`).

![4B readers against native dense](results/D9_local/figures/pair.png)

![Effective budgets and dense gaps](results/D9_local/figures/ladder.png)

### Cross-architecture transfer (H15, E29 / D6b)

In [D6b](reports/D6b_transfer.md) (`GLM-4-9B-0414` Q6_K vs. matched `Qwen3-8B` Q6_K, Q8_0 KV, no YaRN, seed 3), **`H15` failed** continuous retention: GLM `S2` dropped from `95%` at 8K to `62.5%` at 16K (`ECL90=8K`; native GLM `S2` also fell to `63.75%` at 16K and `46.25%` at 32K), even though 256K `P-T − M0` was positive for all four reader-family pairs (GLM S1 `+90.00 [+80.00, +97.50]`, GLM S2 `+57.50 [+45.00, +68.75]`, Qwen S1 `+90.00`, Qwen S2 `+92.50 [+86.25, +97.50]`). Both readers failed `H7` breadth (GLM `1/5`, Qwen `2/5`). Cold latency including indexing (`~7.6 s`) was slightly faster on GLM and slower on Qwen.

### Seed 1 & 2 replication (E26, D9)

[E26](results/E26_seeds/full_plan.json) matched all **19,500** planned answers across 106 cells (`42.72 h`, `20.30 GiB` peak, commit `91b4b62`, 0 failures). At 256K `P-T` (`N=300`/task): `S1` `100%/100%`, `S2 key` `93.33%/94.33%`, `S2 value` `98.33%/99.33%`, `CR1` `81.67%/78.33%`, `CR2` `16.33%/19.00%`, `CR3` `0.67%/0.00%`. Full 82 contrasts (including 128K `M1`, `N=30`) are in [results/D9_local/tables.md](results/D9_local/tables.md).

---

## Complete Hypothesis & Gate Status (Nothing Hidden)

Every original verdict is preserved intact alongside post-D5 D-073 amendments ([context_reassessment.md](reports/context_reassessment.md)). **Untested** endpoints are distinct from **failed** endpoints.

| Status | Hypotheses |
|---|---|
| **Supported (original / preregistered)** | `H10(a)` (pooled 64K+128K; not 64K alone), `H11(a)` (right-censored), `H11(c)` / `H11(c)-R`, `H13` (4/5 challengers; nominal CIs; CR1 point est.), `H16` (cold 128K accuracy) |
| **Original failed → revised pass (D-073)** | `H8` (failed `≥10×` at `5.769×`) → `H8-R` (retrospective pass); `H9` (failed `≥15×` at `5.769×`) → `H9-R` (pooled pass under D-073/D-074; post-training differs) |
| **Failed** | `H1` (1.7B reach), `H2` (text graph), `H3` & `H3-R` (KV stitching), `H7` (weak & strong, 256K & 1M), `H10(b)` (1M stacking), `H11(b)` (4B distraction), `H12` (14B vs. dense), `H15` (GLM continuous `S2`) |
| **Untested (distinct from failed)** | `H4` task accuracy (4.26× / KL `0.0030` fidelity only; blocked by `G2`), `H5` (floor failures: `S4_count` `5%`, `CR4` `9%`), `H6` (Phase A 0.6B/4B unrun; later engine cannot substitute), `H14` & `H14-R` (stopped on D8 train gate) |

| Gate | Outcome | Summary |
|---|---|---|
| `G0` | **Pass** | Qwen3-1.7B 8K floor: 4/6 families ([A3](reports/A3_floor.md)); `S3`, `S4` dropped |
| `G1` | **Pass** | 256K evidence recall `1.000` on `S1`, `S2` multi-key ([A5](reports/A5_pillars12.md)) |
| `G2` | **Fail** | Training-free KV+fix `−18.4` to `−19.9 pp` vs. text ([A6](reports/A6_kv.md)); text mode kept |
| `G3` | **Fail** | 1.7B BABILong ECL90 `8K` (256K fit 24 GB: `12.8 GiB` reserved) ([A8](reports/A8_local.md)) |
| `G4` | **Fail** (accepted D-063) | llama.cpp BF16 vs. HF on 1.7B: BABILong `−0.7 [−1.4, −0.1]` pp ([D1](reports/D1_bridge.md)) |
| `G5` | **Pass** | Qwen3-8B Q8_0 − BF16: `−0.1 [−0.5, +0.3]` pp, `N=1,600` ([D3](reports/D3_readers.md)) |
| `G6` | **Fail** | Initial 8B CR2 wording scored `4%` at 8K ([D3](reports/D3_readers.md)); train-only `a2` wording scored `100%` ([D-068/D-070](DEVIATIONS.md)) |
| `G7` | **Pass** | No-context `0%` CR1–CR4; tight oracle ≥ native 8K − `5 pp` ([D3](reports/D3_readers.md)) |
| `G8` | **Fail** | Fails under both original (`H7` + `H8`) and D-073 (`H7` + `H8-R`) rules ([D9](reports/D9_local.md)); no rental |

---

## Phase A · The 1.7B Study (PyTorch / Transformers)

![Accuracy versus length for every method](results/A8_local/figures/curves.png)

*Qwen3-1.7B BF16, one RTX 3090, seed 0, 100 examples per task/length (300 at 256K for synthetic tasks). Bands are 95% bootstrap intervals. At 8K–16K the full document fits natively.*

| At 256K tokens ([A8](reports/A8_local.md)) | Truncation (last 32K) | Dense YaRN | Plain retrieval (28K) | **PCM text (8K)** | PCM KV (int4) |
|---|---:|---:|---:|---:|---:|
| S1, single needle | 12.0% | OOM | 100.0% | **100.0%** | 96.0% |
| S2, look-alike needles | 6.0% | OOM (31.2% at 128K) | 78.8% | **85.3%** | 15.8% |
| BABILong qa1–qa5 | 26.2% | OOM (26.0% at 128K) | 33.0% | **43.2%** | 28.2% |
| BABILong qa6–qa10 | 37.8% | OOM (32.0% at 128K) | 42.8% | **51.2%** | 43.8% |
| Prompt tokens / question | 32,747 | 125,889 (at 128K) | 29,456 | **8,398** | 8,398 (25 query prefill) |
| Seconds / question | 6.8 | 75.3 (at 128K) | 6.6 | **1.9** | 3.4 |

Cross-engine note (`G4` failed, accepted under [D-063](DEVIATIONS.md)): Phase A used PyTorch/Transformers BF16; Phase D used `llama.cpp b11681`. Do not interpret Phase A vs. Phase D differences as isolated model-size effects. Additional Phase A reports: [A0 setup](reports/A0_setup.md) · [A1 engine](reports/A1_engine.md) · [A2 tasks](reports/A2_tasks.md) · [A3 floor](reports/A3_floor.md) · [A4 baselines](reports/A4_baselines.md) · [A5 pillars 1–2](reports/A5_pillars12.md) · [A6 KV mode](reports/A6_kv.md) · [A7 codecs](reports/A7_codecs.md).

---

## Reproducing Audits and Summaries (Zero GPU)

All commands run from the repository root inside `.venv` without loading models or modifying frozen journals:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_d6c_recall.py
.\.venv\Scripts\python.exe scripts/d9_summary.py
.\.venv\Scripts\python.exe scripts/context_reassessment.py
.\.venv\Scripts\python.exe -m pytest -q
```

| Path | Contents |
|---|---|
| [pcm/](pcm/) | Readers, page selection, code graphs, indexes, stores, tasks, and scoring |
| [configs/](configs/) | Reader, experiment, and repository pin configurations |
| [scripts/](scripts/) · [tests/](tests/) | Generators, resumable runners, offline analyses, audits, and regression suite |
| [results/](results/) | Raw answer journals, manifests, summaries, tables, and figures (immutable) |
| [reports/](reports/) | Full experimental reports from A0 through D9, plus D6c stratified recall |
| [paper/](paper/) | Provenance hashes, environment snapshots, claim registry, and generated tables |
| [DEVIATIONS.md](DEVIATIONS.md) | Dated pre-registration, deviations (`D-001`–`D-090`), and amendments |
