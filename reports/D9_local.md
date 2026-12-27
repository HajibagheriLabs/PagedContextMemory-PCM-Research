# Phase D · Local results and replication

**Both versions of Gate G8 fail. Do not rent.** The 8B reader can retrieve a fact at 1M and still fail to connect two functions at 128K. The most productive intervention for linked code was changing which pages reached the reader. Accuracy on synthetic retrieval alone would have led to the wrong rental decision.

## What replicated

[E26](../results/E26_seeds/full_plan.json) matched all 19,500 planned answers across 106 cells to the [journal](../results/E26_seeds/runs.jsonl). All succeeded on the first recorded attempt, including 530 pilot rows. The [usage log](../results/E26_seeds/usage.jsonl) covers 42.72 hours of batches and a 20.30 GiB device peak. The pilot and extension share commit 91b4b62. No held-out answers were used to adjust the selector.

|256K P-T accuracy|Seed 1|Seed 2|
|---|---:|---:|
|S1|100%|100%|
|S2 key|93.33%|94.33%|
|S2 value|98.33%|99.33%|
|CR1|81.67%|78.33%|
|CR2|16.33%|19.00%|
|CR3|0.67%|0.00%|

Each entry uses 300 questions. At 128K the non-dense arms use 100. See [all 82 contrasts](../results/D9_local/tables.md) for both seeds, adaptive selection, truncation, tight oracle and dense, with individual and paired 95% intervals. Within a task each question represents a distinct document. We keep tasks separate and never count the three questions on a shared code document as independent replications.

Against dense M1 on the first 30 questions per task at 128K, the CR1 advantage was +43.33 [26.67, 60.00] and +46.67 [26.67, 66.67] points. CR2 moved in the other direction, −26.67 [−50.00, −3.33] and −3.33 [−26.67, 20.00]. The second estimate is inconclusive. Both methods scored zero on CR3 in both small panels. A zero-width empirical interval at the floor cannot establish equivalence. Code required 4.1× YaRN, beyond the vendor range. Both S2 tasks used 4.0×. Dense code reused prefixes in question order. See [preflight](D9_preflight.md).

## Reach, reader size and cost

![8B common-task accuracy and logical tokens](../results/D9_local/figures/headline.png)

[D4](D4_extension_8b.md) supplies the nine-task means for native N0, fixed P-T, adaptive P-A, truncation M0, forced recall FR and tight oracle M3t. [D5](D5_dense_8b.md) supplies M1 with f16 KV at 64K and Q8 at 128K. The plotted means use the available N in each study. Only the frozen paired comparisons below test hypotheses. Lines connect observed markers across unmeasured lengths. S1 sits outside this common panel.

![4B pair](../results/D9_local/figures/pair.png)

![Effective windows and dense differences](../results/D9_local/figures/ladder.png)

Both figures use [D6](D6_readers.md). L_eff at 16,384 is right-censored. Dense lengths differ across sizes. See [numerical series and source hashes](../results/D9_local/summary.json) and [question costs](../results/D9_local/tables.md). At 128K D5 M1 averaged 127,288 tokens, 93.97 seconds and 6,872 modeled TFLOP. A 256K dense comparison is missing. D4 reports device peaks by campaign, so assigning an individual VRAM value to every question would imply precision the logs lack.

|P-T source|Mean tokens|Seconds|Reader TFLOP|Device peak GiB|
|---|---:|---:|---:|---|
|128K|16,599|5.21|353.15|20.30 E26 campaign|
|256K|16,607|5.77|353.38|20.30 E26 campaign|
|1M|16,577|31.39|352.60|Unavailable by length|

The first three metrics use the D4 mix. Memory is the maximum recorded batch peak across E26 methods for the stated length, a capacity reference shared across questions. It includes reader residency. No per-question device trace exists for the D4 means.

## Endpoint register

Differences are percentage points with paired 95% intervals unless specified. The [reassessment](context_reassessment.md) records amendments and their timing. Untested endpoints have no held-out estimate. [A8](A8_local.md) gives the original 1.7B curves and denominators.

|Claim|Original outcome|Revision or limitation|
|---|---|---|
|H1|Failed. S1 and S2 reached 256K, BABILong 8K.|Two of three families. G3 also fails at 128K.|
|H2|[Text graph](A5_pillars12.md) best +4 [0, 8] at 128K on 200 qa2 and qa3 pairs.|Below +5.|
|H3|[KV](A6_kv.md) failed despite reducing query prefill to 25 tokens. At 128K fixed KV minus text on S2 was −66 [−73,−58.5] across 200 pairs.|H3-R also fails the three-point accuracy margin across lengths, 100 per cell.|
|H4|[Codec](A7_codecs.md) 4.26× compression, KL 0.0030.|Task loss untested after G2 failed.|
|H5|Aggregation untested. [Count floor](A3_floor.md) 5%.|No valid S4 and CR4 joint test.|
|H6|0.6B and 4B transfer untested.|Later engines cannot substitute.|
|H7|[D4](D4_extension_8b.md) failed weak and strong at both 256K and 1M.|S1 and S2 reached 1M, BABILong 32K, CR1 8K and CR2 16K. Weak needs three including BABILong and code.|
|H8|[D5](D5_dense_8b.md) failed 10×. Actual 5.769×.|H8-R passes retrospectively. 467 vs 409 of 720, +8.06 [4.11,12.04]. 128K overlaps budget selection.|
|H9|[D6](D6_readers.md) missed 15× at 5.77×.|H9-R passes pooled, +0.56 [−3.00,4.18] on 720. Post-training differs.|
|H10|Same 2507 reader, −0.14 [−3.67,3.41] on 720 passes (a).|Neither 4B comparison clears −5 at 64K alone. (b) fails, only S2 and CR1 reach 1M.|
|H11|D6 supports (a). In (b) 4B gained +5.60 [0.40,10.80] on the next BABILong budget, contrary to prediction. [D4](D4_extension_8b.md) supports (c).|H11(c)-R passes. P-A saves 70.3% with a real loss of 1.44 points [0.20,2.73], 3,050 pairs in 2,600 clusters.|
|H12|D6 fails at 14B, −0.74 [−5.49,4.44] on 270.|1.7B +29.29 [22.14,36.08] N=280, 4B +7.04 [1.11,12.93] N=270, 8B as D5. The 14B interval permits harm beyond the margin.|
|H13|[D7](D7_code_graph.md) supported by all four graph variants.|One hop gained +36 [29.5,42.5] on CR2 and +1.5 [−1.5,5] on CR1, 200 each. Code.Run full +0 [0,0], N=100.|
|H14|[D8](D8_demand_paging.md) stopped on training.|H14 and H14-R untested. The direct instruction produced 0 valid searches in 7 attempts and +3.33 points over 30 training examples.|
|H15|[D6b](D6b_transfer.md) fails continuous retention.|Both readers beat truncation but GLM lost S2 at 16K.|
|H16|[D6c](D6c_native.md) supported on cold accuracy alone.|No extension beyond the native window tested.|

## Cross-architecture checks

[E28](D6a_readiness.md) established feasible inputs before the [E29 pilot](D6b_pilot.md). E29 recovered three failed attempts and has 11,200 successes across 280 cells, zero missing. At 256K both readers gained 90 [80,97.5] on S1 (40 pairs each). S2 gains were 57.50 [45,68.75] for GLM and 92.50 [86.25,97.50] for Qwen (80 each). Conservative 97.5% bounds remain positive. GLM retained one of five families and Qwen two. Both missed both breadth rules. [Paired cost intervals](../results/D9_local/tables.md) show approximately 16K fewer prompt tokens for both. Cold queries including indexing were faster for GLM and slower for Qwen. Only 4,969 and 5,176 of 5,600 repeats respectively qualify for warm timing.

[E30](D6c_native.md) has 1,440 cold successes, zero failed attempts or missing cells. Gemma at 128K scored 202 vs 119 correct on 360 pairs, +23.06 [17.50,28.61] points, conservative 97.5% [16.67,29.17]. P-T minus native was −108,575 [−108,785,−108,365] tokens and −55.07 [−55.35,−54.80] cold seconds. At 64K the descriptive differences were +10.28 [5,15.56] points on 360 pairs, −45,975 [−46,078,−45,869] tokens and −19.17 [−19.33,−19.01] seconds. Outputs changed on 103 repeats. Matched warm differences were −0.183 [−0.236,−0.127] seconds at 128K (317 pairs) and +0.046 [−0.135,0.270] at 64K (322). See [preflight](D6c_preflight.md) and [pilot](D6c_pilot.md).

## Gate and conditional rental estimate

Original G8 fails H7 and H8. Under D-073 the accuracy requirement H8-R passes, but H7 is still necessary. Additional seeds lack BABILong and the continuous length grid. They cannot establish H7. E27 remains unrun.

[D6 cost rows](D6_readers.md) give 64K and 128K seconds of 28.70 and 93.97 for 8B dense and 26.80 and 95.46 for native 4B-2507. Fitting linear plus quadratic work through zero gives 256K seconds of six times the 128K value minus eight times the 64K value, or 334.22 and 358.36. The nine tasks at 30 per task per reader imply 51.94 local-equivalent hours.

One 80 GB card with f16 KV would use 25.97 GPU-hours at an assumed 2× speed or 34.63 at 1.5×. Two 24 GB cards splitting layers at unchanged single-stream speed with Q8 KV imply 51.94 wall hours or 103.89 GPU-hours. These are scenarios. Neither target was timed. Cache reuse, KV precision, device transfers and load overhead can change the estimate. The 30 GPU-hour cap would require at least 1.73× even before overhead. A future pilot would need to establish feasibility and check precision. 8B would require extrapolation beyond vendor YaRN. These measurements remain outside local scope.

## Reproduction and provenance

Run `python scripts/d9_summary.py` from the repository root in the project environment. The summary embeds stage estimates and records SHA-256 for the experiment journals. [Setup](D0_setup.md), [engine bridge](D1_bridge.md), [code construction](D2_code_suite.md) and [weight checks](D3_readers.md) document the controls. G4 failed and the engine change was accepted with the discrepancy disclosed. G5 passed. Cross-engine differences cannot isolate model size. All new intervals are descriptive per contrast. No correction across E26 tasks or inference over a population of seeds is implied.
