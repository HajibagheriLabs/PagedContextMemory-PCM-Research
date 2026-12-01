# D1 — Engine bridge (E15, Gate G4) and the vendor YaRN recipe (E16)

Date: 2026-12-01. Machine: local workstation (RTX 3090 24 GB, 16 GB RAM, Windows 10).
Reader: Qwen3-1.7B, greedy, thinking off. Engines: Phase A's Hugging Face stack (bf16) and llama.cpp b11681.

**Status.** E15, the diagnostic after it and E16 are complete. **Gate G4 FAILS** (section 1). The decision on it,
delegated by the owner: llama.cpp is accepted as Phase D's engine, with G4 recorded as failed and the measured
difference stated wherever Phase A and Phase D numbers meet (D-063, section 5). E16 changes no Phase A conclusion
(section 4).

Every number below is read from a file under `results/`:

| File | What it holds |
|---|---|
| `results/E15_bridge/runs.jsonl` | E15: 2,800 rows (2 engines x 2 conditions x 7 tasks x 100), all on clean commit `c9bbc9d`, none failed |
| `results/E15_diag/runs.jsonl` | the diagnostic of D-062: 380 rows on clean commit `3b55ffb` |
| `results/E16_vendor_yarn/runs.jsonl` | E16: 280 rows (7 tasks x 40), none failed; 5 on clean commit `01b09fe`, 275 on clean commit `4b36b24` (section 4) |
| `results/D1_bridge/summary.json`, `tables.md` | E15, Gate G4 and E16 by the reading of D-061, `scripts/d1_summary.py` |
| `results/D1_bridge/diagnostic.json` | the diagnostic, `scripts/d1_diagnose.py` |
| Phase A rows used | `results/E0_floor` (`native-1.7B`, `c6b62789d4b7`, 8K), `results/E6_kv` (`pcm-text`, `ca2cfd763dd9`, 128K), `results/E2_dense` (`m1-yarn-1.7B`, `a435bc8ee970`, 128K) |

How E15 and G4 are read was fixed in D-061 before any row; the diagnostic was fixed in D-062 after E15's result and
before its own rows.

## 1. Gate G4: FAIL

G4 (section 6.6, D-061): Qwen3-1.7B through llama.cpp with the BF16 GGUF converted from Phase A's snapshot, on prompts
identical token for token to Phase A's; for S2 and for BABILong (each pooling native 8K and P-T 128K), the paired
accuracy difference to Phase A's rows must have a 95% interval containing 0, and at least 85% of answers must be
identical.

| Family (BF16) | Pairs | Identical answers | Phase A | llama.cpp | Difference [95% CI] | Condition met |
|---|---|---|---|---|---|---|
| S2 | 400 | 381 (95.2%) | 83.2 | 83.0 | −0.2 [−1.8, +1.2] | yes |
| BABILong | 1,000 | 968 (96.8%) | 48.8 | 48.1 | **−0.7 [−1.4, −0.1]** | **no**: the interval excludes 0 |

Every one of the 2,800 E15 prompts matched its Phase A prompt (no unmatched prompt; the P-T prompts by their full
prompt hash, the native prompts by token count). Phase A's predictions re-scored with the current scorer give the same
scores in every row. Both identical-answer rates are far above 85%; G4 fails on the interval of BABILong alone, whose
upper end is −0.1 points. Under the specification nothing in Phase D may use llama.cpp until G4 passes. The gate is the
owner's decision (section 5).

By condition (BF16):

| Family, condition | Pairs | Identical | Difference [95% CI] |
|---|---|---|---|
| S2, native 8K | 200 | 193 | +1.0 [−1.0, +3.0] |
| S2, P-T 128K | 200 | 188 | −1.5 [−4.0, +0.5] |
| BABILong, native 8K | 500 | 485 | −0.8 [−1.8, +0.0] |
| BABILong, P-T 128K | 500 | 483 | −0.6 [−1.6, +0.2] |

By task (BF16; Phase A / llama.cpp accuracy, identical answers of 100):

| Task | Native 8K | Identical | P-T 128K | Identical |
|---|---|---|---|---|
| S2 multi-key | 86.0 / 86.0 | 100 | 87.0 / 86.0 | 99 |
| S2 multi-value | 79.0 / 81.0 | 93 | 81.0 / 79.0 | 89 |
| BABILong qa1 | 79.0 / 79.0 | 96 | 56.0 / 54.0 | 96 |
| qa2 | 48.0 / 47.0 | 95 | 11.0 / 11.0 | 97 |
| qa3 | 31.0 / 31.0 | 99 | 26.0 / 25.0 | 95 |
| qa4 | 50.0 / 50.0 | 98 | 41.0 / 41.0 | 98 |
| qa5 | 78.0 / 75.0 | 97 | 68.0 / 68.0 | 97 |

**The Q8_0 file** (reported beside; decides nothing): S2 370 of 400 identical (92.5%), −2.0 [−4.0, −0.2]; BABILong
942 of 1,000 (94.2%), −0.9 [−1.9, +0.0].

**What the disagreements look like** (BF16; `summary.json` lists 20 per family with both answers). On S2 multi-value
the engines differ in how many values they list (a fourth value added or dropped, a value repeated) or only in spacing
("4719016, 2180667, …" against "4719016,2180667,…"); on S2 multi-key, in the one discordant example, the engines name
different numbers. On BABILong they differ by an article ("is the bathroom" against "is bathroom", which the
scorer accepts either way) or name a different room, object or person (qa2: "kitchen" against "hallway"; qa5: "Mary"
against "Bill"). None is a malformed answer, a truncation or a template artefact.

## 2. Cause: arithmetic precision, not the engine's handling of the prompt

What the specification asks to check, and what was found:

| Candidate cause | Finding |
|---|---|
| Tokenization | identical: T6 (D0) on 200 test prompts, and every E15 prompt equals Phase A's token for token |
| Chat template | identical: prompts are built once, with the HF template, and sent as ids |
| Sampling | greedy in both engines (temperature 0, top_k 1); llama.cpp output is deterministic (T7) |
| RoPE settings | the model's own (base 1,000,000, no scaling) in both; all prompts are below 32,768 tokens |
| Arithmetic | Phase A's HF reader computes in bfloat16 throughout; llama.cpp keeps BF16 weights but computes in float32, with an f16 KV cache |

**Diagnostic (D-062, exploratory).** Every BF16 pair whose answers differ (51: 19 S2, 32 BABILong) and every 10th
identical pair (139) were answered again on the HF stack, with Phase A's configuration unchanged (bf16) and with the
reader alone in float32 (the embedder, hence the pages, unchanged):

| | Pairs | HF bf16 again = Phase A | float32 = llama.cpp | float32 = Phase A | float32 = neither |
|---|---|---|---|---|---|
| Discordant, S2 | 19 | 19 | 11 | 7 | 1 |
| Discordant, BABILong | 32 | 32 | 27 | 5 | 0 |
| Identical (control) | 139 | 139 | 139 | 139 | 0 |

Accuracy on the 32 discordant BABILong pairs: Phase A (bf16) 40.6%, llama.cpp 18.8%, HF in float32 25.0%. On the 19
discordant S2 pairs: 68.4%, 63.2%, 68.4%.

Reading:

- Phase A's answers are reproducible: the HF stack on the current code gives Phase A's answer for all 190 prompts. The
  difference is not drift in the harness.
- Where the engines disagree, the model's float32 computation sides with llama.cpp three times out of four (38 of 51;
  27 of 32 on BABILong). The disagreements are where bfloat16 rounding in Phase A's HF reader flips a close greedy
  choice; llama.cpp, which accumulates in float32, follows the higher-precision model more closely.
- The accuracy gap on BABILong comes from those flips: on that sample bf16 rounding happened to land on the right answer
  more often (40.6%) than full precision did (25.0%). Over the 1,000 BABILong pairs this accounts for about 0.5 of the
  0.7-point difference. Nothing here says llama.cpp reads worse than the model is; it says Phase A's bf16 numbers for
  BABILong carry about half a point of rounding luck at this sample size.

This is an explanation, not a pass: G4's condition was fixed before the data and is not met.

## 3. Cost

llama.cpp took 0.86 s per example with BF16 and 0.78 s with Q8_0 (prompt plus answer, the PCM selection included at
128K; `summary.json`). Peak VRAM of the Python process (embedder only) was 1.1 GiB; the server's memory is not visible
to it on Windows (D0 measured 7.1 GiB for the 1.7B BF16 server with a 32K context).

## 4. E16: the vendor YaRN recipe on Phase A's reader

E16 reruns Phase A's dense YaRN at 128K (HF stack, factor 4) with `original_max_position_embeddings` = 32,768 instead
of the shipped 40,960, on the first 40 examples of S2 multi-key, S2 multi-value and BABILong qa1-qa5 (280 rows), paired
with E2. It does not use llama.cpp. Facts fixed before the run (D-061):

- In the installed library the change moves YaRN's interpolation ramp down by one of 64 frequency pairs, which lowers
  the frequencies of the 17 pairs inside the ramp (pairs 24-40, wavelengths of about 1.1K-35K tokens) by 4.4% to 15%;
  the attention scaling is unchanged (1.1386). Tested in `tests/test_d1.py`.
- M1's ECL90 cannot change: in A8 it stops at 16K on S2 and at 8K on BABILong, where M1's curve is the native run. Only
  P-T - M1 at 128K can change Phase A's reading of H1.

**Rows.** 280 of 280, none failed, every one paired with the E2 row of the same example and prompt length; no prompt
plus answer exceeds 131,072 tokens, the length Qwen validated the recipe to (longest prompt 130,894). The first 5 rows
(the S2 multi-key pilot) are on clean commit `01b09fe`, the other 275 on clean commit `4b36b24`. Between the two only
`scripts/run_d1.py` changed: the first attempt stopped at the memory check before the second cell, because the check
counted the first cell's cached GPU memory as used, and the fix returns that memory before each cell. The method (hash
`770038ceb17c`) and the code that computes an answer are the same in both.

| Family | Pairs | Identical answers | E2 (original 40,960) | E16 (original 32,768) | E16 - E2 [95% CI] |
|---|---|---|---|---|---|
| S2 | 80 | 13 (16%) | 31.2 | 33.8 | +2.5 [-10.0, +15.0] |
| BABILong | 200 | 64 (32%) | 26.0 | 26.0 | +0.0 [-5.5, +5.5] |

By task (40 pairs each; E2 / E16 accuracy, identical answers, difference [95% CI]):

| Task | E2 | E16 | Identical | E16 - E2 |
|---|---|---|---|---|
| S2 multi-key | 35.0 | 35.0 | 9 | +0.0 [-17.5, +17.5] |
| S2 multi-value | 27.5 | 32.5 | 4 | +5.0 [-12.5, +22.5] |
| BABILong qa1 | 17.5 | 12.5 | 15 | -5.0 [-15.0, +5.0] |
| qa2 | 17.5 | 20.0 | 16 | +2.5 [-7.5, +15.0] |
| qa3 | 27.5 | 27.5 | 11 | +0.0 [-12.5, +12.5] |
| qa4 | 20.0 | 15.0 | 12 | -5.0 [-15.0, +5.0] |
| qa5 | 47.5 | 55.0 | 10 | +7.5 [-10.0, +25.0] |

**Phase A's reading of H1** (P-T at 128K: E6's `pcm-text` rows on the same 40 examples per task):

| Family | P-T | P-T - M1, M1 = E2 (as in A8) | P-T - M1, M1 = E16 | Reading changes |
|---|---|---|---|---|
| S2 | 86.2 | +55.0 [+42.5, +67.5] | +52.5 [+40.0, +65.0] | no |
| BABILong | 45.0 | +19.0 [+11.5, +26.5] | +19.0 [+11.0, +27.5] | no |

What it means:

- **No Phase A conclusion changes**, by the rule fixed before the run (D-061 (8)): M1's ECL90 cannot move, and P-T - M1
  at 128K keeps its sign and an interval far from 0 on both families. No correction entry is needed.
- The recipe changes the answers much more than the accuracy: only 16% of S2 answers and 32% of BABILong answers are
  the same under the two recipes, yet the accuracy is unchanged within the noise. Under both recipes the 1.7B's dense
  YaRN at 128K stays far below its native 8K accuracy (references of A3: S2 82.5, BABILong 57.2).
- What E16 can exclude is limited by its size: with 80 pairs on S2 it rules out a loss of more than 10 points or a gain
  of more than 15 from the recipe; with 200 pairs on BABILong, a change of more than 5.5 points either way.
- Cost: 76.3 s per example; peak allocated 19.4 GiB, peak reserved 30.3 GiB. As in E2 (A4), the reserved figure
  exceeds the 24 GB card because the driver spills to system memory; no row failed.

## 5. Gate G4: the decision (D-063)

The owner delegated the decision on G4. It was taken after E15, the diagnostic and E16, and before any Phase D row:

- **G4 stays recorded as failed** by its rule. It is never reported as passed.
- **llama.cpp b11681 is accepted as Phase D's engine.** The four causes the specification asks to check are identical
  in both engines (section 2), so there is nothing in llama.cpp to fix and D1 is not rerun. The diagnostic places the
  difference in the bfloat16 rounding of Phase A's engine.
- No bridge against a float32 reference is run: it would change the gate's reference after seeing the data.
- Wherever a Phase A number and a Phase D number are put side by side, the measured difference on the 1.7B goes with
  it: S2 -0.2 [-1.8, +1.2] and BABILong -0.7 [-1.4, -0.1] points with the BF16 file; S2 -2.0 [-4.0, -0.2] and BABILong
  -0.9 [-1.9, +0.0] with the Q8_0 file.
- No hypothesis test pairs a Phase A row with a Phase D row: H7-H14 compare methods within Phase D, each comparison on
  one engine.

## 6. Deviations

D-060 (decisions delegated by the owner for D2: answer budgets of Code.Debug, Code.Run and LongCodeQA; LongCodeQA placed
by Qwen3 length and resampled by repository), D-061 (how E15, G4 and E16 are read), D-062 (the diagnostic), D-063 (the
decision on G4, delegated by the owner).

## Files added

`configs/d1_bridge.yaml`, `scripts/run_d1.py`, `scripts/d1_summary.py`, `scripts/d1_diagnose.py`, `tests/test_d1.py`.
Code changes: `pcm/models.py` and `pcm/eval/runner.py` gain `yarn_original` (YaRN's original length; absent = Phase A's
behaviour), a `window` override for dense YaRN, `reader_dtype` (the reader's precision alone), and two fields in every
new row (`prompt_ids_sha`, and `hf_prompt_sha`, the prompt hash Phase A's HF path computes for the same prompt).
Phase A's method hashes and prompt hashes are unchanged (tested).
