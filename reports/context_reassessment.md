# Useful context as the primary outcome

**D-073 · 17 December 2026 · Evidence frozen at 9a3d549, through D5**

The primary question is how much source text a reader can use while preserving task performance. An accurate answer can require many tokens. A short prompt can omit the only evidence that matters. We therefore assess reach and paired accuracy directly and report resource use separately. This change was made **after** seeing D5. It changes one completed decision, H8. It supplies no new observations and cannot establish independent confirmation.

The [decision log](../DEVIATIONS.md) preserves D-051, D-054 and D-071. The original reports and raw rows retain their original interpretations. A suffix **R** identifies a revised criterion. The historical decisions below use the same tasks, lengths, prompts, readers, weights, sample sizes, margins and intervals as the original analyses. No new tuning or seed selection enters the reassessment.

## Outcomes and units

**Useful reach.** For family f, take native 8K accuracy as the reference. ECL90 is the last consecutive tested length at which accuracy remains at least 90% of that reference and meets the absolute floor, the larger of 30% and twice estimated chance. Use the frozen family definitions and chance estimates. A gap stops certification. A subsequent recovery does not fill it. Reaching the final grid point establishes a lower bound on reach. Count source tokens separately from the formatted prompt. Reading selected pages from a 1M source leaves the reader’s native attention window unchanged.

**Paired accuracy.** Differences are percentage points, first method minus comparator. Noninferiority requires a lower confidence bound strictly above the specified negative margin. This allows a small real loss. Superiority requires a positive lower bound. The original H3 uses a point estimate. Preserve its rule. Historical intervals are the saved paired bootstrap intervals, with shared code questions clustered by document. They do not include uncertainty from choosing a budget or changing a hypothesis.

**Secondary outcomes.** Report mean logical input tokens across all turns, generated tokens, actual prefill after cache reuse, ingest and indexing, memory and wall time separately. Savings are 100 × (1 − mean method / mean comparator) percent on matched questions. Also report the ratio of means, denominator and direction. A zero denominator is undefined. Report increases, ties and missing measurements. No token threshold or cost composite decides any revised hypothesis or gate. Fixed budgets define the intervention. Capacity checks, validity controls, output limits, storage compression measured in bytes and operating caps still apply.

## Decision ledger

| Endpoint | Original decision or condition | Decision under D-073 and evidence |
|---|---|---|
| H1, 1.7B reach | Failed the three-family 256K rule | **Still fails.** S1 and S2 reached 256K, BABILong reached 8K. [A8](A8_local.md) |
| H2, text graph | Failed the five-point gain | **Still fails.** Best gain +4.0 [0.0, 8.0]. [A5](A5_pillars12.md) |
| H3 → H3-R, KV vs text | Failed despite ≥10× lower query prefill | **Still fails.** KV must be within three points at every length. [A6](A6_kv.md) |
| H4, storage codec | ≥4× smaller store with ≤1 point task loss | **Task accuracy untested.** G2 prevented the test. A 4.26× byte reduction with KL 0.0030 is fidelity evidence only. [A7](A7_codecs.md) |
| H5, aggregation | No detected advantage over truncation at 128K and 256K | **Untested.** The 1.7B count floor was 5%. An interval containing zero alone cannot demonstrate equivalence. [A3](A3_floor.md) |
| H6, Phase A transfer | Same direction on 0.6B and 4B | **Untested.** Other models and engines cannot substitute for that comparison. |
| H7, 8B reach | Failed weak and strong rules at 256K and 1M | **Still fails.** Two of five retained families reach either endpoint. Even the weak form requires three including BABILong and code. [D4](D4_extension_8b.md) |
| H8 → H8-R, 8B vs YaRN | Failed the ≥10× prompt ratio | **Supported retrospectively.** Lower bound +4.11 exceeds −5 on the original 64K and 128K panel. [D5](D5_dense_8b.md) |
| H9 → H9-R, 4B vs 4B-2507 | Untested, formerly required ≥15× fewer tokens | **Untested.** Retain the pooled 64K and 128K lower bound above −5. Report each model’s own 8K reference. |
| H10, native 256K reader | Same-reader comparison and 1M reach | **Untested.** Retain lower bound above −5 at pooled 64K and 128K and ECL90 to 1M on at least three families as separate parts. |
| H11(a,b), effective budget | Scale and distraction on the Qwen ladder | **Incomplete.** An 8B decomposition cannot establish the trend across four sizes. |
| H11(c) → H11(c)-R, adaptive budget | Passed both the −3 margin and ≥25% savings | **Still supported** on the pooled panel. The measured loss is distinguishable from zero. [D4](D4_extension_8b.md) |
| H12, scale | Each Qwen size has a lower bound above −5 vs dense | **Incomplete.** The 8B contrast alone clears its margin. |
| H13, code graph | CR2 gain ≥5 points with interval excluding zero and CR1 within ±2 | **Untested.** Preserve the 128K and 256K pooled comparison. |
| H14 → H14-R, demand paging | Untested, formerly capped at twice single-pass prompt tokens | **Untested.** Retain gain ≥5 points with interval excluding zero on qa2, qa3 and CR2 at 128K. Count every turn. |
| H15, GLM replication | New | **Untested.** Both retrieval families must retain performance through 256K and beat truncation in both readers. |
| H16, Gemma native window | New | **Untested.** At 128K require the lower bound for PCM minus full-input Gemma above zero. |

**Gate consequences.** G1 passed. G2 and G3 failed, although 256K fit the card. G4 failed and the engine change was accepted under D-063. G5 passed, G6 failed on the initial wording and G7 passed. Preserve the train-only CR2 revision separately. The original G8 required H7-256K and H8. Under D-073 the conjunction uses H7-256K and H8-R. Neither conjunction is satisfied by the evidence through D5. This is a check of prerequisites, not a completed integrated multi-seed analysis.

## Numerical reassessment

| Contrast | Pairs | Difference [95% interval], points | Cost observation |
|---|---:|---:|---|
| H3-R, corrected KV − text, 32K | 1,300 | −18.38 [−21.31, −15.46] | 339.97× text/KV prefill |
| 64K | 1,300 | −19.92 [−22.69, −17.15] | 341.07× |
| 128K | 1,300 | −18.54 [−21.31, −15.77] | 341.36× |
| 256K | 1,300 | −19.15 [−21.92, −16.46] | 341.37× |
| H8-R, PCM-T − YaRN, 64K | 360 | +6.94 [+1.90, +12.12] | 3.848× dense/PCM prompt |
| 128K | 360 | +9.17 [+3.11, +15.08] | 7.690× |
| Pooled | 720 | +8.06 [+4.11, +12.04] | 5.769×, 82.67% saved |
| H11(c)-R, adaptive − fixed, 128K through 1M | 3,050 | −1.44 [−2.73, −0.20] | 4,904 vs 16,525 tokens, 70.32% saved |

H8-R uses 640 clusters and H11(c)-R uses 2,600. D5 gives 467 versus 409 correct. All 360 pairs at 128K overlap budget selection. The code prompts there used a YaRN factor of 4.1 beyond the 4.0 validated range. At both lengths together CR1 gained 25 points and CR2 lost 22.5. Dense prefix reuse and unequal cache states prevent a controlled latency claim. The adaptive interval clears −3 by only 0.27 points. Pooling can conceal larger losses on individual tasks.

Run `python scripts/context_reassessment.py` from the repository root with Python 3.11. It checks saved summaries, reconstructs D4 reach and breadth, and applies the margins to the original paired estimates. It does not regenerate bootstrap draws or run models. Unmeasured endpoints above have no inferred score.

## Prospective comparisons added after D5

E28 verifies readiness. E29 tests H15. E30 tests H16. These are designs only. Freeze artifact hashes, generator and sampling manifests, scorer, caps and deviations before measurement.

| Reader | Role | Native window | Weights | K and V |
|---|---|---:|---|---|
| [GLM-4-9B-0414](https://huggingface.co/THUDM/GLM-4-9B-0414/blob/645b8482494e31b6b752272bf7f7f273ef0f3caf/config.json) | Independent 32K family | 32,768 | Q6_K | Q8_0 |
| Qwen3-8B | Fresh matched reference for GLM, separate from D4–D5 | 32,768 | Q6_K | Q8_0 |
| [gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it) | Text-only, full input with native local/global attention | 131,072 target | Q6_K | Q8_0 |

Check publisher version, conversion, model ID, chat formatting, special tokens, vocabulary, stop rules and actual cache types at runtime. Validate Gemma’s gated configuration, sliding span and cache allocation before assuming capacity. A full prompt in this architecture uses hybrid attention. Calling it uniformly dense would misstate the comparator. Unsupported kernels, truncation, overflow, unexpected offload or a failed capacity test leave a contrast unavailable. Record any fallback as a distinct configuration.

**Question and unit.** GLM tests transfer of the two successful retrieval families. Gemma tests whether selecting pages helps inside a native window. These are distinct questions. A 256K source behind a 32K prompt demonstrates external memory use. It does not enlarge the model’s attention matrix. Never describe a result on two retrieval families as broad context extension.

**Freeze the inputs.** Before any evaluation answers, record source digests, task and document IDs, seed, generator revision, splits, gold answers, injected identifiers, evidence character offsets and depth deciles. Use fresh seed 3 for synthetic and injected code, with the D2 train/test repository split. For BABILong freeze the next unused ordered IDs where possible and record prior exposure. Keep the same source text and question across arms. Tokenize separately, map each evidence item through character offsets, and round-trip the spans. Hash the chat template, tokenizer, page map and selector configuration. Only cache embeddings for byte-identical indexed units. Report source bytes and realized token distributions by reader. Do not compare absolute token counts across tokenizers as though they denoted equal text.

**Sampling.** Use S1, both S2 tasks, BABILong qa1–5, CR1 and CR2 a2. S1 is a reach diagnostic outside the nine-task core. Keep all nine tasks in Gemma’s primary comparison even at low floors. Report G6-eligible subsets separately. Generate a fixed ordered candidate list independent of answers and balance synthetic and injected evidence over ten depth deciles. For 8K through 32K and for the Gemma full-input panels, constrain the entire formatted input plus reserved answer to fit each relevant native window. Use the same candidates in both arms. Record all exclusions and the token distribution before scoring. For GLM and matched Qwen use identical source IDs and target the shorter of their two document token counts at each nominal length, within 5% below the target for generated data. Use the actual benchmark grid for BABILong. At 256K require at least 262,144 source tokens on both readers for the generated H15 endpoints. For Gemma require 95–100% of nominal capacity including the answer allowance for generated full-input pairs. Report actual lengths and keep benchmark-native BABILong lengths separate. No trimming evidence or pruning by correctness. If a complete stratum cannot be built, log the gap and withhold the pooled claim.

**Fairness.** Fix P-T at 16,384 page tokens from D4 for E29 and E30. Use 512-token text pages, the D2 code units, hybrid retrieval, document order, unchanged answer rules and the same semantic instructions through each reader’s native template. Reserve per-task answer room before choosing the input. Never transfer Qwen token IDs, chat control tokens or YaRN settings to another family. Run full-input N0, the matched tail M0 and P-T where appropriate. Validate no-context and evidence-only ceilings, plus forced recall at the fixed budget. Freeze any diagnostic train calibration separately. Keep the frozen primary budget even if another wins. Score paired differences only within a reader. Changing architecture, training corpus, quantization implementation and tokenizer together precludes causal attribution to architecture.

**Scale and stopping.** Each measured task × length × method starts with five examples included in the target. Freeze target N = 40 per task per length before launch, including shared-document questions. Do not shrink N based on accuracy. Project from cold and reused prefill, decoding, loading and ingest separately. Count interruptions and all controls. Record an owner-approved cap before each experiment. If a cap or capacity binds, stop and report incomplete coverage. No imputation or smaller substitute panel. Never rent on the strength of a post hoc endpoint.

**Timing.** Use matched inputs, batch one, fixed device, backend, thread and offload settings, the same decoding budgets and randomized balanced arm order by document. Warm up on disjoint examples. Synchronize on completion. Record time to first token, complete wall time, prompt and generation counts, actual prefill and cache hits, device peak, host memory, build, power profile and failure codes. Primary timing description uses a new document with empty caches and includes selection, embedding and index construction for PCM. Also measure warm repeated queries with both sides allowed equivalent reuse, including native prefix caching only after validation. Report index cost once, amortized per actual question count, median and p95, mean paired differences and paired cluster intervals. A ratio of mean logical tokens counts repeated prefixes and every lookup turn. Give signed differences and savings 1 − mean PCM / mean baseline, even when negative. Record FLOPs separately from time. Gemma’s local layers require the actual sliding span, not a full quadratic term at every layer. Describe a three-way advantage only when the accuracy comparison supports superiority and the observed paired token and latency differences both favor PCM with intervals excluding zero in the named regime. These secondary measurements cannot veto an accuracy finding.

**Analysis.** Use exact match for synthetic and injected scalar answers under the frozen scorers and the existing BABILong scorer. Average task accuracies equally within a family. For H15 use native 8K as reference, then P-T at every grid point from 16K through 256K. Require the reference to meet the floor max(30%, twice estimated chance), then at every point require at least that floor and 90% of the reference. Report the first gap or failure. At 256K test S1 and the mean of the two S2 tasks separately against the same reader’s last native window after answer and formatting allowances. Require both lower bounds above zero in each reader, plus all four reach conditions. Report the original breadth criteria separately. For H16 use the equal-weight mean of nine within-task paired cold accuracy differences at 128K (360 pairs). Require the lower bound above zero. Resample whole documents within length and source strata, keeping questions, methods and readers together and preserving task weights. Give percentile 95% intervals from 10,000 draws with seed 0, with 97.5% intervals as a two-claim sensitivity check. The conjunction in H15 requires all components. Report bootstrap variation of reach and the probability of each first failure under resampling. These intervals quantify sample uncertainty conditional on the fixed reader, seed and data sources. A small panel can leave practically important differences unresolved.
