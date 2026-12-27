# Paged Context Memory (PCM)

**How much of a long document can a model use through a 32K context window?** On one RTX 3090, Qwen3-8B answered **100%** of single-needle questions and **96%** of look-alike retrieval questions at 1M source tokens. On the same length grid it answered only **6%** of questions that required following a link between two functions. Useful reach depended on what the question asked.

PCM stores a document outside the model. It retrieves pages for each question and sends them to the reader in document order. The reader runs without retraining or a change to its native attention window. The experiments measure how far accuracy holds up as the *source* grows. They also measure the tokens, time and memory used to answer.

[8B extension study](reports/D4_extension_8b.md) · [Dense comparison](reports/D5_dense_8b.md) · [1.7B study](reports/A8_local.md) · [Hypothesis reassessment](reports/context_reassessment.md) · [Decision log](DEVIATIONS.md)

**Local decision · G8 failed under both rules.** The original rule needed broad reach and a tenfold prompt reduction with noninferior accuracy. The revised rule drops the token requirement. Broad reach failed either way, so no rental is recommended. The 256K dense baselines remain untested.

[Integrated report](reports/D9_local.md) · [Seed estimates and costs](results/D9_local/tables.md) · [Machine-readable evidence](results/D9_local/summary.json)

![Nine-task 8B means with logical prompt tokens](results/D9_local/figures/headline.png)

The markers show measured seed-zero means on S2 key and value, BABILong qa1–5, CR1 and CR2. Fixed paging (P-T) and adaptive paging (P-A) select pages. N0 reads native input, M0 truncates and M1 uses dense YaRN. Forced recall (FR) and the tight oracle (M3t) use annotated evidence for diagnosis. Only matched-ID comparisons support the tests below.

## Where selection helped and where it broke down

**Gemma inside its native window.** At 128K the same reader answered 202/360 correctly with paging and 119/360 with full input. The gain was 23.06 points [17.50, 28.61]. The mean prompt shrank from 125,110 to 16,535 tokens, and cold latency including indexing fell from 66.54 to 11.46 seconds. The warm saving was only 0.18 seconds on 317 matched repeats. Across lengths, 103 repeats changed output. [Native comparison](reports/D6c_native.md)

**Transfer across architectures.** At 256K, GLM beat truncation by 57.5 points on S2, yet its accuracy had fallen from 95% at 8K to 62.5% at 16K. The matched Qwen run retained S2 through 256K. Both retained S1. Shorter prompts saved cold time on GLM and cost extra time on Qwen. Three failed attempts were recovered. [Readiness](reports/D6a_readiness.md) · [Transfer](reports/D6b_transfer.md)

**Following code links.** One definition hop improved CR2 by 36 points [29.5, 42.5] on 200 pairs with a 1.5-point change on CR1. The gain did not carry over to Code.Run. Demand paging stopped in training. The selected instruction gained 3.33 points but elicited zero valid searches in seven attempts. The alternative produced nine valid searches in twelve attempts with zero gain. [Graph experiment](reports/D7_code_graph.md) · [Demand paging](reports/D8_demand_paging.md)

## Does a larger reader solve the problem?

On 720 paired questions the 4B base reader with paging scored 65.83%, the 2507 reader with paging 65.14% and dense 2507 65.28%. Both pooled comparisons cleared the five-point noninferiority margin. Neither cleared it at 64K alone. At 1M the 2507 reader retained S2 and CR1, while CR2 fell to 4%. Differences in post-training limit the comparison.

![4B readers against native dense](results/D9_local/figures/pair.png)

The effective budget increased or plateaued across the ladder. The predicted distraction effect failed on 4B. At 14B the paired lower bound of −5.49 points missed the margin. Each size used the dense lengths that fit locally. [Reader study](reports/D6_readers.md)

![Effective budgets and dense gaps](results/D9_local/figures/ladder.png)

## What replicated

[E26](results/E26_seeds/full_plan.json) matched all 19,500 planned answers across 106 cells to the [journal](results/E26_seeds/runs.jsonl). All succeeded on the first recorded attempt, including 530 pilot rows. The [usage log](results/E26_seeds/usage.jsonl) covers 42.72 hours of batches and a 20.30 GiB device peak. The pilot and extension share commit 91b4b62. No held-out answers were used to adjust the selector.

|256K P-T accuracy|Seed 1|Seed 2|
|---|---:|---:|
|S1|100%|100%|
|S2 key|93.33%|94.33%|
|S2 value|98.33%|99.33%|
|CR1|81.67%|78.33%|
|CR2|16.33%|19.00%|
|CR3|0.67%|0.00%|

Each entry uses 300 questions. At 128K the non-dense arms use 100. See [all 82 contrasts](results/D9_local/tables.md) for both seeds, adaptive selection, truncation, tight oracle and dense, with individual and paired 95% intervals. Within a task each question represents a distinct document. We keep tasks separate and never count the three questions on a shared code document as independent replications.

Against dense M1 on the first 30 questions per task at 128K, the CR1 advantage was +43.33 [26.67, 60.00] and +46.67 [26.67, 66.67] points. CR2 moved in the other direction, −26.67 [−50.00, −3.33] and −3.33 [−26.67, 20.00]. The second estimate is inconclusive. Both methods scored zero on CR3 in both small panels. A zero-width empirical interval at the floor cannot establish equivalence. Code required 4.1× YaRN, beyond the vendor range. Both S2 tasks used 4.0×. Dense code reused prefixes in question order. See [preflight](reports/D9_preflight.md).

## How far did accuracy hold up?

**ECL90** is the last consecutive tested length at which a task family retains at least 90% of its own native 8K accuracy and meets an absolute floor of max(30%, twice chance). A missing point interrupts the series. The 1M entries reached the end of the measured grid.

| Qwen3-8B task family | Native 8K | PCM 128K | PCM 256K | PCM 1M | ECL90 |
|---|---:|---:|---:|---:|---:|
| S1 · find one value | 100% | 100% | 100% | 100% | **≥1M** |
| S2 · distinguish similar keys or return multiple values | 99% | 93.0% | 95.3% | 96.0% | **≥1M** |
| BABILong qa1–5 · answer from facts embedded in books | 61.2% | 50.4% | 50.0% | 44.4% | **32K** |
| CR1 · read a function’s default argument | 95% | 75.0% | 78.0% | 76.0% | **8K** |
| CR2 · follow a link between functions | 100% | 27.0% | 14.3% | 6.0% | **16K** |

[D4 results](results/D4_extension_8b/summary.json) use Qwen3-8B Q8_0 and a fixed budget of 16,384 page tokens. Family means weight tasks equally. The grid doubles from 8K to 1M. Each task has 100 examples per length, with 300 at 256K for the synthetic and code tasks and 50 at 512K and 1M. These results use one data seed.

**The broad extension hypothesis failed.** H7 required all retained families in its strong form. Its weak form required at least three, including BABILong and one code family. Only S1 and S2 reached 256K or 1M. The study demonstrates an eightfold extension from 32K to 256K on those retrieval tasks and sustained accuracy through 1M on the tested grid.

## PCM versus dense YaRN

[D5](reports/D5_dense_8b.md) compares the same Qwen3-8B reader on 720 matched questions. PCM gave **467** correct answers and dense YaRN gave **409**. PCM alone was correct 136 times and dense alone 78 times. The net difference was **+8.06 percentage points** with a paired 95% interval of **+4.11 to +12.04**.

![Paired comparison of PCM and dense YaRN on the D5 panel](results/E21_dense_8b/paired.png)

| Panel | Pairs | PCM | Dense | PCM − dense, points [95% CI] | Dense / PCM prompt tokens |
|---|---:|---:|---:|---:|---:|
| 64K | 360 | 68.6% | 61.7% | +6.94 [+1.90, +12.12] | 3.848× |
| 128K | 360 | 61.1% | 51.9% | +9.17 [+3.11, +15.08] | 7.690× |
| **Pooled** | **720** | **64.86%** | **56.81%** | **+8.06 [+4.11, +12.04]** | **5.769×** |
| S2 | 160 | 93.1% | 84.4% | +8.75 [+2.50, +15.62] | 5.937× |
| BABILong | 400 | 55.5% | 45.0% | +10.50 [+5.00, +16.00] | 5.603× |
| CR1 | 80 | 83.8% | 58.8% | +25.00 [+13.75, +36.25] | 6.035× |
| CR2 | 80 | 36.3% | 58.8% | −22.50 [−35.00, −10.00] | 6.018× |

The length rows and family rows summarize the same pairs. Each length includes 40 questions from each of nine tasks. The paired bootstrap groups questions from the same code document, giving 640 clusters. BABILong accounts for 42 of the 58 net gains. The two code tasks move in opposite directions.

**What the comparison establishes.** The original H8 required a lower accuracy bound above −5 points and at least a tenfold reduction in prompt tokens. It failed the token criterion. The [D-073 reassessment](reports/context_reassessment.md) makes useful context and accuracy primary and keeps efficiency as a measured secondary outcome. **H8-R passes retrospectively.** H7 still fails. The amendment was written after the results were known.

All 360 pairs at 128K also contributed to choosing the page budget. The intervals condition on that choice. The 128K code prompts required YaRN factor 4.1, beyond the validated 4.0 range. Dense used f16 KV at 64K and q8_0 at 128K. A separate two-task precision check found 45 changed answers in 80 pairs when moving from q8_0 to q4_0 at 128K. The [E21 journal](results/E21_dense_8b/runs.jsonl) holds 1,000 successful rows including controls and supplementary tasks.

### Resource use on the paired panel

| Per question | PCM | Dense YaRN |
|---|---:|---:|
| Mean logical input tokens | 16,549 | 95,476 |
| Mean observed seconds | 5.62 | 61.34 |

PCM used **82.67% fewer logical input tokens**. Dense evaluated 60.91 million prefill tokens for 68.74 million logical tokens after prefix reuse. Peak device memory across E21 was 19.28 GiB. The recorded times include differences in cache state, index reuse and run order. They do not isolate an end-to-end speedup. [Accounting and precision controls](reports/D5_dense_8b.md)

## What limits useful reach?

PCM splits text into roughly 128-token units, ranks them with BM25 and embeddings, and collects 512-token pages around the selected units. Code pages respect file boundaries. The selector keeps pages within a fixed reader budget and restores source order. The formatted prompt also includes the question, instructions and gap markers.

To separate **selection loss** from **distraction**, D4 compared ordinary selection with a version forced to include the gold evidence at the same budget. It also measured an oracle containing the evidence with minimal surrounding text.

![Selection and distraction across the 8B page-budget grid](results/D4_extension_8b/figures/decomposition.png)

- **Missing evidence.** At 256K, forcing the evidence into the CR2 prompt raised accuracy from 14.3% to 92.0%. In the D5 128K subset PCM answered 8/8 correctly when it included all evidence and 0/32 otherwise. The latter split is observational.
- **Distracting context.** On CR1 the reader could see the relevant code and still give the wrong default. In the 1.7B experiments, raising the page budget improved recall while reducing accuracy on several tasks.
- **Adaptive selection.** Across 3,050 paired questions at 128K, 256K and 1M, adaptive selection averaged 4,904 prompt tokens against 16,525 for the fixed budget. Savings were **70.32%**. Accuracy fell **1.44 points** [−2.73, −0.20]. This clears the three-point noninferiority margin in both versions of H11(c), with a measurable loss and larger losses on BABILong.

## The 1.7B study

![Accuracy versus length for every method](results/A8_local/figures/curves.png)

*Qwen3-1.7B, one 24 GB GPU, one data seed, 100 examples per task and length (300 at 256K for the synthetic tasks). Bands
are 95% bootstrap intervals. At 8K–16K the whole document fits the window, so every method is the native run (gray).*

| at 256K tokens | truncation (last 32K) | dense YaRN | plain retrieval (28K budget) | **PCM, text mode (8K budget)** | PCM, KV mode (int4 store) |
|---|---|---|---|---|---|
| S1, single needle | 12.0% | does not fit the card | 100.0% | **100.0%** | 96.0% |
| S2, look-alike needles | 6.0% | does not fit (31.2% at 128K) | 78.8% | **85.3%** | 15.8% |
| BABILong qa1–qa5 | 26.2% | does not fit (26.0% at 128K) | 33.0% | **43.2%** | 28.2% |
| BABILong qa6–qa10 | 37.8% | does not fit (32.0% at 128K) | 42.8% | **51.2%** | 43.8% |
| prompt tokens per question | 32,747 | 125,889 at 128K | 29,456 | **8,398** | 8,398 (25 prefilled at query time) |
| seconds per question | 6.8 | 75.3 at 128K | 6.6 | **1.9** | 3.4 |

The [Phase A comparison](reports/A8_local.md) used Qwen3-1.7B BF16. Text paging retained 90% of its reference through 256K on S1 and S2, and only through 8K on BABILong qa1–5. Dense YaRN reached 128K, 16K and 8K respectively. H1 failed the three-family requirement. The 256K text run fit in 24 GB with 12.8 GiB reserved at peak.

| Test | Finding |
|---|---|
| [Page budget and graph](reports/A5_pillars12.md) | A 27-setting screen selected 512-token pages and an 8,192-token budget. The best graph gain was +4.0 points [0.0, 8.0], below H2’s five-point criterion. |
| [Reusing stored KV](reports/A6_kv.md) | The corrected KV method reduced query-time prefill roughly 340-fold. Its 18.4–19.9 point deficit against text fails both H3 and H3-R. |
| [Storage codecs](reports/A7_codecs.md) | Int4 plus zstd-3 compressed the store 4.26× at next-token KL 0.0030. The failed KV gate left H4 task accuracy untested. |
| [Task floors](reports/A3_floor.md) | At 8K the reader scored only 5% on counting. This cannot establish an aggregation result. |

## Experimental controls

Runs used one RTX 3090 with 24 GB VRAM on Windows 10, greedy decoding and thinking disabled. Phase A used PyTorch and Transformers. Phase D used llama.cpp b11681. The index used Qwen3-Embedding-0.6B. Comparisons used paired examples and 10,000 bootstrap draws.

| Control | What happened |
|---|---|
| [Engine bridge](reports/D1_bridge.md) | On identical 1.7B prompts the llama.cpp BABILong score was 0.7 points lower [−1.4, −0.1]. G4 failed. D-063 records the engine change. The two studies cannot isolate a model-size effect. |
| [Code suite](reports/D2_code_suite.md) | Four questions per document across 1,100 documents from 14 pinned Python repositories. Injected identifiers and values support evidence tracking. |
| [Weights](reports/D3_readers.md) | Qwen3-8B Q8_0 minus BF16 was −0.1 points [−0.5, +0.3] on 1,600 pairs. G5 passed. |
| [Task validity](reports/D3_readers.md) | G7 passed. G6 failed with 4% on the original CR2 wording. A train-only wording comparison selected a2, which scored 100% at native 8K on test. The [D4](reports/D4_extension_8b.md) curve uses a2. |

## Reproducing the published decisions

For the integrated Phase D analysis use the project environment at the repository root. Run `python scripts/d9_summary.py` to audit the full manifest and rebuild the [tables](results/D9_local/tables.md), figures and summary from saved journals, stage summaries and the D9 endpoint register. No inference is required. Use `python -m pytest tests/test_d9.py` for the replication checks. The earlier reassessment below is a historical decision snapshot through D5.

The saved summaries and Python 3.11 suffice to check the revised decisions from the repository root. This command reads the results without loading models or modifying experiment files.

```powershell
python scripts/context_reassessment.py
```

The [Phase A setup](reports/A0_setup.md), [engine checks](reports/A1_engine.md), [task definitions](reports/A2_tasks.md), [baseline report](reports/A4_baselines.md) and [Phase D setup](reports/D0_setup.md) document data preparation, versions and hardware. [D5](reports/D5_dense_8b.md) records the audit commands, exact input plan and recovery history. Model weights, source datasets and KV stores are external to Git.

| Path | Contents |
|---|---|
| [pcm/](pcm/) | Readers, page selection, indexes, stores, tasks and scoring |
| [configs/](configs/) | Reader and experiment settings and repository pins |
| [scripts/](scripts/) · [tests/](tests/) | Data generation, resumable runners, summaries, audits and tests |
| [results/](results/) | Answer journals, environment records, summaries, tables and figures |
| [reports/](reports/) | Experimental methods, outcomes and limitations through D9 |
| [DEVIATIONS.md](DEVIATIONS.md) | Dated decisions, original hypotheses and amendments |
