# Phase D · Integrated Local Results, Decisions, and Replication

> **Central thesis: Context capacity does not guarantee effective context utilization.** Useful reach is governed by evidence selection, task structure, reader capability, and context representation.

**Both versions of Gate G8 fail. Do not rent.** An 8B reader with a 32K native window retrieves single facts at 1M tokens (`S1` 100%, `S2` 96%) while failing to link two functions across 128K (`CR2` 27%). Conversely, when an entire 128K document fits inside Gemma 3 12B IT's native window, selecting 16,384 tokens improves accuracy by **+23.06 pp** (`H16`, [D6c](D6c_native.md)), and following code definition links lifts pooled `CR2` accuracy from **23.0% to 90.5%** without gold labels (`H13` `def3`, [D7](D7_code_graph.md)).

## Primary native-window finding (H16, E30 / D6c)

[E30](D6c_native.md) has 1,440 cold successes across 36 cells, zero failed attempts, and zero missing rows. Gemma 3 12B IT (Q6_K weights, Q8_0 KV, native local/global attention: 40 local layers span 1,024 + 8 global layers) read identical sources under full input (`N0-G`) and `P-T` (`B=16,384`, seed 3).

| Regime | Pairs | `N0-G` | `P-T` | `P-T − N0-G` `[95% CI]` | `97.5%` sensitivity | Saving |
|---|---:|---:|---:|---:|---:|---:|
| 128K cold accuracy (primary) | 360 | 33.06% (119/360) | **56.11%** (202/360) | **+23.06 pp** `[+17.50, +28.61]` | `[+16.67, +29.17]` | — |
| 128K logical prompt tokens | 360 | 125,110 | **16,535** | −108,575 `[−108,785, −108,365]` | `[−108,812, −108,330]` | 86.78% |
| 128K cold seconds (incl. index) | 360 | 66.54 s | **11.46 s** | −55.07 s `[−55.35, −54.80]` | `[−55.39, −54.76]` | 82.77% |
| 128K warm repeat seconds | 317 | 0.987 s | **0.804 s** | −0.183 s `[−0.236, −0.127]` | `[−0.245, −0.119]` | 18.51% |
| 64K cold accuracy (descriptive) | 360 | 50.00% (180/360) | 60.28% (217/360) | +10.28 pp `[+5.00, +15.56]` | `[+4.44, +16.39]` | — |
| 64K logical prompt tokens | 360 | 62,503 | 16,528 | −45,975 `[−46,078, −45,869]` | `[−46,091, −45,855]` | 73.56% |
| 64K cold seconds (incl. index) | 360 | 28.65 s | 9.48 s | −19.17 s `[−19.33, −19.01]` | `[−19.35, −18.98]` | 66.92% |
| 64K warm repeat seconds | 322 | 0.832 s | 0.878 s | +0.046 s `[−0.135, +0.270]` | `[−0.148, +0.305]` | −5.52% |

Cold latency includes fresh per-question indexing (`3.58 s` mean at 128K; `1.86 s` at 64K). Warm timing is conditional on matching output tokens and positive cache reuse in both arms; across 1,440 repeats, 103 changed outputs (78 on CR2). In the G6-eligible 128K subset excluding CR2 (`N=320`), `P-T − N0-G` is `+24.38 pp [+18.44, +30.31]`. The offline [D6c stratified recall analysis](D6c_recall_stratified.md) ([CSV](../paper/tables/d6c_recall_by_task.csv)) verifies `all_hit` **129/177 (72.88%, 95% Wilson CI `[65.90%, 78.89%]`)** vs. `miss` **73/183 (39.89%, `[33.07%, 47.12%]`)** at 128K (64K separately: **146/200 [73.00%]** vs. **71/160 [44.38%]**). This association is strictly observational/non-causal (difficulty remains confounded within tasks), and all **400/400** BABILong question IDs in D6c overlapped with E20 (while the Gemma reader and `N0-G` vs. `P-T` comparison are independent). See [preflight](D6c_preflight.md) and [pilot](D6c_pilot.md).

## Structure graphs on code (H13, E24 / D7)

[E24](D7_code_graph.md) tests all five prespecified [D-076](../DEVIATIONS.md) challengers against `none` on Qwen3-8B Q8_0 (512-token code pages, `B*=16,384`, pooled 128K + 256K, `N=200` per task, 200 document clusters, 10,000 percentile bootstrap draws, seed 0). Every variant uses identical token-counted header-aware page fill.

| Variant | CR2@a2 (`N=200`) | CR2 Δ `[95% CI]` (nominal) | CR2 W/L | CR1 (`N=200`) | CR1 Δ `[95% CI]` (nominal) | CR1 W/L | CR3 (`N=200`) | Code.Run (`N=100`) | H13 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `none` (control) | 23.0% | +0.00 `[+0.00, +0.00]` | 0 / 0 | 75.0% | +0.00 `[+0.00, +0.00]` | 0 / 0 | 0.5% | 2.0% | — |
| `def1` | 59.0% | +36.00 `[+29.50, +42.50]` | 72 / 0 | 76.5% | +1.50 `[−1.50, +5.00]` | 7 / 4 | 0.0% | 2.0% | Pass |
| `def2` | 79.0% | +56.00 `[+49.00, +63.00]` | 112 / 0 | 75.5% | +0.50 `[−3.00, +4.50]` | 8 / 7 | 0.0% | 2.0% | Pass |
| `def3` | **90.5%** | **+67.50 `[+61.00, +74.00]`** | **135 / 0** | 76.0% | +1.00 `[−2.50, +4.50]` | 8 / 6 | 0.0% | 2.0% | Pass |
| `callers` | 22.0% | −1.00 `[−2.50, +0.00]` | 0 / 2 | 78.5% | +3.50 `[−0.50, +7.50]` | 12 / 5 | 0.5% | 2.0% | Fail |
| `ppr-code` | 79.0% | +56.00 `[+49.00, +63.00]` | 113 / 1 | 75.5% | +0.50 `[−4.00, +5.00]` | 11 / 10 | 0.0% | 2.0% | Pass |

- **CR1 qualification:** The registered `±2 pp` CR1 control rule applies to the **point estimate only**; `def3` (`+1.00 pp`, 95% CI `[−2.50, +4.50]`) and the other passing challengers do **not** establish statistical equivalence within `±2 pp`.
- **Multiplicity:** All five challenger 95% CIs are **nominal and unadjusted**; allowing any one of five challengers to pass increases family-wise false-positive risk.
- **Diagnostics:** `CR3` scored `0.0%` for `def1`/`def2`/`def3`/`ppr-code` and `0.5%` for `none`/`callers` (post-floor-failure diagnostic). `Code.Run` full scored `2.0%` with identical prompts across all six variants (`N=100`).
- **Separation from D4 forced-recall:** D4 forced-recall (`14.3% → 92.0%` CR2 at 256K) injects annotated gold evidence as an oracle diagnostic. D7 operates solely from the document's code structure graph without gold labels (raising complete CR2 evidence containment from `48/200` to `195/200` for `def3`).

## What replicated (E26, seeds 1 and 2)

[E26](../results/E26_seeds/full_plan.json) matched all 19,500 planned answers across 106 cells to the [journal](../results/E26_seeds/runs.jsonl). All succeeded on the first recorded attempt, including 530 pilot rows. The [usage log](../results/E26_seeds/usage.jsonl) covers 42.72 hours of batches and a 20.30 GiB device peak. The pilot and extension share commit `91b4b62`. No held-out answers were used to adjust the selector.

|256K P-T accuracy|Seed 1|Seed 2|
|---|---:|---:|
|S1|100%|100%|
|S2 key|93.33%|94.33%|
|S2 value|98.33%|99.33%|
|CR1|81.67%|78.33%|
|CR2|16.33%|19.00%|
|CR3|0.67%|0.00%|

Each entry uses 300 questions. At 128K the non-dense arms use 100. See [all 82 contrasts](../results/D9_local/tables.md) for both seeds, adaptive selection, truncation, tight oracle, and dense, with individual and paired 95% intervals. Within a task each question represents a distinct document. We keep tasks separate and never count the three questions on a shared code document as independent replications.

Against dense M1 on the first 30 questions per task at 128K, the CR1 advantage was +43.33 `[26.67, 60.00]` and +46.67 `[26.67, 66.67]` points. CR2 moved in the other direction, −26.67 `[−50.00, −3.33]` and −3.33 `[−26.67, 20.00]`. The second estimate is inconclusive. Both methods scored zero on CR3 in both small panels. A zero-width empirical interval at the floor cannot establish equivalence. Code required 4.1× YaRN, beyond the vendor range. Both S2 tasks used 4.0×. Dense code reused prefixes in question order. See [preflight](D9_preflight.md).

## Reach, reader size and cost

![8B common-task accuracy and logical tokens](../results/D9_local/figures/headline.png)

[D4](D4_extension_8b.md) supplies the nine-task means for native `N0`, fixed `P-T`, adaptive `P-A`, truncation `M0`, forced recall `FR`, and tight oracle `M3t`. [D5](D5_dense_8b.md) supplies `M1` with f16 KV at 64K and Q8 at 128K. Plotted means use the available N in each study. Only frozen paired comparisons test hypotheses. Lines connect observed markers across unmeasured lengths. `S1` sits outside this common panel.

![4B pair](../results/D9_local/figures/pair.png)

![Effective windows and dense differences](../results/D9_local/figures/ladder.png)

Both figures use [D6](D6_readers.md). `L_eff` at 16,384 is right-censored. Dense lengths differ across sizes. See [numerical series and source hashes](../results/D9_local/summary.json) and [question costs](../results/D9_local/tables.md). At 128K D5 `M1` averaged 127,288 tokens, 93.97 seconds, and 6,872 modeled TFLOP. A 256K dense comparison is missing. D4 reports device peaks by campaign, so assigning an individual VRAM value to every question would imply precision the logs lack.

|P-T source|Mean tokens|Seconds|Reader TFLOP|Device peak GiB|
|---|---:|---:|---:|---|
|128K|16,599|5.21|353.15|20.30 E26 campaign|
|256K|16,607|5.77|353.38|20.30 E26 campaign|
|1M|16,577|31.39|352.60|Unavailable by length|

The first three metrics use the D4 mix. Memory is the maximum recorded batch peak across E26 methods for the stated length, a capacity reference shared across questions. It includes reader residency. No per-question device trace exists for the D4 means.

## Endpoint register

Differences are percentage points with paired 95% intervals unless specified. The [reassessment](context_reassessment.md) records amendments and their timing. Untested endpoints have no held-out estimate and are distinct from failed endpoints. [A8](A8_local.md) gives the original 1.7B curves and denominators.

|Claim|Original outcome|Revision or limitation|
|---|---|---|
|H1|Failed. S1 and S2 reached 256K, BABILong 8K.|Two of three families. G3 also fails at 128K.|
|H2|[Text graph](A5_pillars12.md) best +4 [0, 8] at 128K on 200 qa2 and qa3 pairs.|Below +5.|
|H3|[KV](A6_kv.md) failed despite reducing query prefill to 25 tokens. At 128K fixed KV minus text on S2 was −66 [−73,−58.5] across 200 pairs.|H3-R also fails the three-point accuracy margin across lengths, 100 per cell. G2 fails.|
|H4|[Codec](A7_codecs.md) 4.26× compression, KL 0.0030.|Task loss untested (distinct from failed) after G2 failed.|
|H5|Aggregation untested. [Count floor](A3_floor.md) 5%.|No valid S4 and CR4 joint test (8B CR4 9% vs 18.18%). Distinct from failed.|
|H6|0.6B and 4B transfer untested.|Phase A unrun; later engines cannot substitute (G4 failed, D-063). Distinct from failed.|
|H7|[D4](D4_extension_8b.md) failed weak and strong at both 256K and 1M.|S1 and S2 reached 1M, BABILong 32K, CR1 8K and CR2 16K. Weak needs three including BABILong and code.|
|H8|[D5](D5_dense_8b.md) failed 10×. Actual 5.769×.|H8-R passes retrospectively under D-073. 467 vs 409 of 720, +8.06 [4.11,12.04]. 128K overlaps budget selection.|
|H9|[D6](D6_readers.md) missed 15× at 5.77×.|H9-R passes pooled under D-073, +0.56 [−3.00,4.18] on 720 (64K alone −2.50 [−6.96,1.96]). Post-training differs.|
|H10|Same 2507 reader, −0.14 [−3.67,3.41] on 720 passes (a).|Neither 4B comparison clears −5 at 64K alone. (b) fails, only S2 and CR1 reach 1M.|
|H11|D6 supports (a). In (b) 4B gained +5.60 [0.40,10.80] on the next BABILong budget, contrary to prediction. [D4](D4_extension_8b.md) supports (c).|H11(c)-R passes. P-A saves 70.3% with a real loss of 1.44 points [0.20,2.73], 3,050 pairs in 2,600 clusters.|
|H12|D6 fails at 14B, −0.74 [−5.49,4.44] on 270.|1.7B +29.29 [22.14,36.08] N=280, 4B +7.04 [1.11,12.93] N=270, 8B as D5. The 14B interval permits harm beyond the margin.|
|H13|[D7](D7_code_graph.md) supported by def1, def2, def3, ppr-code; callers failed (−1.00 [−2.50,0.00]).|def3 CR2 +67.5 [61.0,74.0] (135W/0L), CR1 +1.0 [−2.5,4.5] (point est. only, not equivalence). Nominal 5-way unadjusted CIs. CR3 0.0–0.5%, Code.Run 2.0%.|
|H14|[D8](D8_demand_paging.md) stopped on training.|H14 and H14-R untested (distinct from failed). Direct produced 0/7 valid searches and +3.33 pp; bridge 9/12 valid and +0.00 pp (N=30 train).|
|H15|[D6b](D6b_transfer.md) fails continuous retention.|Both readers beat truncation but GLM lost S2 at 16K (62.5% vs 85.5% threshold).|
|H16|[D6c](D6c_native.md) supported on cold accuracy alone (+23.06 pp [17.50,28.61]).|No extension beyond native 128K window tested. Observational recall split in [D6c_recall_stratified.md](D6c_recall_stratified.md) (400/400 BABILong overlap with E20).|

## Cross-architecture check (E29 / D6b)

[E28](D6a_readiness.md) established feasible inputs before the [E29 pilot](D6b_pilot.md). E29 recovered three failed attempts and has 11,200 successes across 280 cells, zero missing. At 256K both readers gained 90 `[80, 97.5]` on `S1` (40 pairs each). `S2` gains were 57.50 `[45, 68.75]` for GLM and 92.50 `[86.25, 97.50]` for Qwen (80 each). Conservative 97.5% bounds remain positive. GLM retained one of five families (`S2` fell to 62.5% at 16K) and Qwen two. Both missed both breadth rules. [Paired cost intervals](../results/D9_local/tables.md) show approximately 16K fewer prompt tokens for both. Cold queries including indexing were faster for GLM and slower for Qwen. Only 4,969 and 5,176 of 5,600 repeats respectively qualify for warm timing.

## Gate summary and conditional rental estimate

|Gate|Outcome|Reference|
|---|---|---|
|G2|Failed (KV+fix −18.4 to −19.9 pp vs. text)|[A6](A6_kv.md)|
|G3|Failed (1.7B BABILong ECL90 8K; 256K fit 24 GB)|[A8](A8_local.md)|
|G4|Failed (1.7B BABILong −0.7 [−1.4, −0.1]; accepted D-063)|[D1](D1_bridge.md)|
|G5|Passed (8B Q8_0 − BF16 −0.1 [−0.5, +0.3])|[D3](D3_readers.md)|
|G6|Failed (initial CR2 wording 4% at 8K; a2 via D-068/D-070)|[D3](D3_readers.md)|
|G7|Passed (no-context 0%; tight oracle ≥ 8K − 5 pp)|[D3](D3_readers.md)|
|G8|Failed under both original and D-073 rules (H7 fails)|This report|

Original G8 fails `H7` and `H8`. Under D-073 the accuracy requirement `H8-R` passes, but `H7` is still necessary. Additional seeds lack BABILong and the continuous length grid and cannot establish `H7`. E27 remains unrun.

[D6 cost rows](D6_readers.md) give 64K and 128K seconds of 28.70 and 93.97 for 8B dense and 26.80 and 95.46 for native 4B-2507. Fitting linear plus quadratic work through zero gives 256K seconds of six times the 128K value minus eight times the 64K value, or 334.22 and 358.36. The nine tasks at 30 per task per reader imply 51.94 local-equivalent hours.

One 80 GB card with f16 KV would use 25.97 GPU-hours at an assumed 2× speed or 34.63 at 1.5×. Two 24 GB cards splitting layers at unchanged single-stream speed with Q8 KV imply 51.94 wall hours or 103.89 GPU-hours. These are scenarios. Neither target was timed. Cache reuse, KV precision, device transfers, and load overhead can change the estimate. The 30 GPU-hour cap would require at least 1.73× even before overhead. A future pilot would need to establish feasibility and check precision. 8B would require extrapolation beyond vendor YaRN. These measurements remain outside local scope.

## Reproduction and provenance

Run `python scripts/d9_summary.py` from the repository root in `.venv` to rebuild `results/D9_local/tables.md`, figures, and summary (embedding SHA-256 hashes for experiment journals). Run `python scripts/analyze_d6c_recall.py` for [D6c stratified recall](D6c_recall_stratified.md). [Setup](D0_setup.md), [engine bridge](D1_bridge.md), [code construction](D2_code_suite.md), and [weight checks](D3_readers.md) document the controls. G4 failed and the engine change was accepted with the discrepancy disclosed. G5 passed. Cross-engine differences cannot isolate model size. All new intervals are descriptive per contrast. No correction across E26 tasks or inference over a population of seeds is implied.
