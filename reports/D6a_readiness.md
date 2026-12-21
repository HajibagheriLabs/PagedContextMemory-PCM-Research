# D6a · Reader readiness

E28 checks technical compatibility and controls. No transfer or native-window effect is estimated here.

D-078 fixes 400 questions and 3 excluded candidates. Each reader has 1200 planned answers across three arms. Time charged including the 300-second interruption reserve is 1.903 of 12 hours.

Synthetic and injected documents use seed 3 and four examples per depth decile per task. All 200 BABILong questions were exposed previously. The 8K label denotes the source grid. Formatted input and answer room must fit the reader. The tight control keeps the annotated spans in order, including all located BABILong facts. The empty control retains task instructions and examples.

Weights are pinned Q6_K releases. GLM also contains Q8_0 tensors. Source revisions identify the reference artifacts. The exact original conversion inputs are unconfirmed where absent from GGUF metadata. Gemma uses text only. The mirror files were checked against the publisher Git object IDs including LFS pointers. The Qwen metadata limit is 40,960. This study uses 32,768. Prefix reuse is disabled for scored rows.

## Input and capacity checks

Prompt plus reserve is tested at each step. Evidence survival checks serialization. Recall on the fixture is recorded separately. Each layout file stores the native template, token IDs, offload and cache allocation.

Recorded 27 empty predictions. These count as observed responses.

### glm4

Source tokens min / median / max 5859 / 7901.5 / 8692. Cache equivalence True. Full probe coverage True.

| Capacity | Prompt | Output | Seconds | Prefill tok/s | Peak device GiB | Evidence recalled |
|---|---:|---:|---:|---:|---:|---|
| 8192 | 8160 | 32 | 2.94 | 3345.3 | 9.23046875 | False |
| 16384 | 16352 | 32 | 6.19 | 2932.7 | 9.23046875 | False |
| 32768 | 32736 | 31 | 14.87 | 2314.2 | 9.224609375 | False |

| 8K source grid | Source tokens, min / median / max | Formatted native + answer, min / median / max | UTF-8 bytes, min / median / max |
|---|---:|---:|---:|
| synth:S1 | 7923 / 8152.5 / 8171 | 8054 / 8282.5 / 8302 | 27532 / 33774 / 37251 |
| synth:S2_multikey | 7926 / 8147 / 8163 | 8059 / 8279 / 8294 | 25103 / 33592.5 / 37329 |
| synth:S2_multivalue | 7950 / 8150 / 8166 | 8149 / 8348.5 / 8365 | 26743 / 32980 / 37884 |
| babilong:qa1 | 6352 / 7468 / 7670 | 6562 / 7678 / 7879 | 26058 / 30431.5 / 34049 |
| babilong:qa2 | 6366 / 7508 / 7769 | 6599 / 7740.5 / 8002 | 24140 / 30305 / 32467 |
| babilong:qa3 | 5986 / 7529.5 / 7647 | 6285 / 7828.5 / 7946 | 22050 / 30690.5 / 33222 |
| babilong:qa4 | 5859 / 7541.5 / 7880 | 6029 / 7712.5 / 8051 | 25151 / 30981 / 33464 |
| babilong:qa5 | 6181 / 7575.5 / 7774 | 6414 / 7808.5 / 8008 | 23840 / 31074.5 / 33168 |
| code:CR1 | 7944 / 8081 / 8692 | 8072 / 8208.5 / 8818 | 27823 / 34079 / 39128 |
| code:CR2@a2 | 7944 / 8081 / 8692 | 9068 / 9205 / 9815 | 27823 / 34079 / 39128 |

Pilot projection for 35 additional IDs per cell across 30 cells was 0.417 hours excluding reload and summary. Pilot peak 9.33 GiB. Median native cell prefill 3240 tokens/s.

Observed server configuration

- `load_tensors: offloaded 41/41 layers to GPU`
- `llama_kv_cache: size =  680.00 MiB ( 32768 cells,  40 layers,  1/1 seqs), K (q8_0):  340.00 MiB, V (q8_0):  340.00 MiB`

| Task | N per arm | Native | Empty | Tight | Floor | Diagnostic |
|---|---|---:|---:|---:|---:|---|
| synth:S1 | [40, 40, 40] | 100.0% | 0.0% | 100.0% | 50.0% | clear |
| synth:S2_multikey | [40, 40, 40] | 95.0% | 0.0% | 100.0% | 50.0% | clear |
| synth:S2_multivalue | [40, 40, 40] | 95.0% | 0.0% | 100.0% | 50.0% | clear |
| babilong:qa1 | [40, 40, 40] | 77.5% | 0.0% | 97.5% | 33.3% | clear |
| babilong:qa2 | [40, 40, 40] | 57.5% | 7.5% | 57.5% | 33.3% | clear |
| babilong:qa3 | [40, 40, 40] | 32.5% | 17.5% | 45.0% | 33.3% | below floor |
| babilong:qa4 | [40, 40, 40] | 57.5% | 7.5% | 70.0% | 33.3% | clear |
| babilong:qa5 | [40, 40, 40] | 75.0% | 27.5% | 82.5% | 28.6% | empty above chance +5 |
| code:CR1 | [40, 40, 40] | 100.0% | 0.0% | 100.0% | 50.0% | clear |
| code:CR2@a2 | [40, 40, 40] | 80.0% | 0.0% | 100.0% | 50.0% | clear |

D-027 family means and reach reference eligibility

- S1 100.0% against 50.0%. G6 family pass True. Reference eligible True.
- S2 95.0% against 50.0%. G6 family pass True. Reference eligible True.
- BABILong 60.0% against 32.4%. G6 family pass True. Reference eligible True.
- CR1 100.0% against 50.0%. G6 family pass True. Reference eligible True.
- CR2 80.0% against 50.0%. G6 family pass True. Reference eligible True.

At least four families including CR1 and CR2 pass: True. Eligible families BABILong, CR1, CR2, S1, S2. All fixed cells retained.

### qwen3

Source tokens min / median / max 5860 / 8113.0 / 8190. Cache equivalence True. Full probe coverage True.

| Capacity | Prompt | Output | Seconds | Prefill tok/s | Peak device GiB | Evidence recalled |
|---|---:|---:|---:|---:|---:|---|
| 8192 | 8160 | 32 | 2.73 | 3554.3 | 9.62109375 | False |
| 16384 | 16352 | 32 | 5.64 | 3178.9 | 9.62109375 | False |
| 32768 | 32736 | 31 | 13.69 | 2517.0 | 9.6796875 | False |

| 8K source grid | Source tokens, min / median / max | Formatted native + answer, min / median / max | UTF-8 bytes, min / median / max |
|---|---:|---:|---:|
| synth:S1 | 8175 / 8176 / 8176 | 8311 / 8313 / 8315 | 27532 / 33774 / 37251 |
| synth:S2_multikey | 8174 / 8176 / 8176 | 8312 / 8315 / 8316 | 25103 / 33592.5 / 37329 |
| synth:S2_multivalue | 8174 / 8176 / 8176 | 8379 / 8382 / 8384 | 26743 / 32980 / 37884 |
| babilong:qa1 | 6380 / 7541.5 / 7851 | 6597 / 7758.5 / 8068 | 26058 / 30431.5 / 34049 |
| babilong:qa2 | 6435 / 7536.5 / 7860 | 6674 / 7776.5 / 8100 | 24140 / 30305 / 32467 |
| babilong:qa3 | 5988 / 7564.5 / 7718 | 6294 / 7870.5 / 8024 | 22050 / 30690.5 / 33222 |
| babilong:qa4 | 5860 / 7602 / 8068 | 6037 / 7779.5 / 8246 | 25151 / 30981 / 33464 |
| babilong:qa5 | 6186 / 7591.5 / 8190 | 6426 / 7831.5 / 8431 | 23840 / 31074.5 / 33168 |
| code:CR1 | 8113 / 8145 / 8186 | 8252 / 8281 / 8321 | 27823 / 34079 / 39128 |
| code:CR2@a2 | 8113 / 8145 / 8186 | 9244 / 9276 / 9317 | 27823 / 34079 / 39128 |

Pilot projection for 35 additional IDs per cell across 30 cells was 0.351 hours excluding reload and summary. Pilot peak 9.67 GiB. Median native cell prefill 3569 tokens/s.

Observed server configuration

- `load_tensors: offloaded 37/37 layers to GPU`
- `llama_kv_cache: size = 2448.00 MiB ( 32768 cells,  36 layers,  1/1 seqs), K (q8_0): 1224.00 MiB, V (q8_0): 1224.00 MiB`

| Task | N per arm | Native | Empty | Tight | Floor | Diagnostic |
|---|---|---:|---:|---:|---:|---|
| synth:S1 | [40, 40, 40] | 100.0% | 0.0% | 100.0% | 50.0% | clear |
| synth:S2_multikey | [40, 40, 40] | 97.5% | 0.0% | 100.0% | 50.0% | clear |
| synth:S2_multivalue | [40, 40, 40] | 97.5% | 0.0% | 100.0% | 50.0% | clear |
| babilong:qa1 | [40, 40, 40] | 85.0% | 0.0% | 97.5% | 33.3% | clear |
| babilong:qa2 | [40, 40, 40] | 52.5% | 7.5% | 77.5% | 33.3% | clear |
| babilong:qa3 | [40, 40, 40] | 35.0% | 30.0% | 55.0% | 33.3% | empty above chance +5 |
| babilong:qa4 | [40, 40, 40] | 57.5% | 20.0% | 67.5% | 33.3% | clear |
| babilong:qa5 | [40, 40, 40] | 80.0% | 30.0% | 82.5% | 28.6% | empty above chance +5 |
| code:CR1 | [40, 40, 40] | 95.0% | 0.0% | 100.0% | 50.0% | clear |
| code:CR2@a2 | [40, 40, 40] | 100.0% | 0.0% | 100.0% | 50.0% | clear |

D-027 family means and reach reference eligibility

- S1 100.0% against 50.0%. G6 family pass True. Reference eligible True.
- S2 97.5% against 50.0%. G6 family pass True. Reference eligible True.
- BABILong 62.0% against 32.4%. G6 family pass True. Reference eligible True.
- CR1 95.0% against 50.0%. G6 family pass True. Reference eligible True.
- CR2 100.0% against 50.0%. G6 family pass True. Reference eligible True.

At least four families including CR1 and CR2 pass: True. Eligible families BABILong, CR1, CR2, S1, S2. All fixed cells retained.

### gemma3

Source tokens min / median / max 5893 / 7874.5 / 10247. Cache equivalence False. Full probe coverage True.

| Capacity | Prompt | Output | Seconds | Prefill tok/s | Peak device GiB | Evidence recalled |
|---|---:|---:|---:|---:|---:|---|
| 8192 | 8160 | 3 | 3.35 | 2497.0 | 15.9794921875 | True |
| 16384 | 16352 | 3 | 6.64 | 2493.6 | 15.9794921875 | True |
| 32768 | 32736 | 3 | 13.70 | 2409.0 | 15.9677734375 | True |
| 65536 | 65504 | 3 | 29.73 | 2213.8 | 15.92578125 | True |
| 131072 | 131040 | 3 | 70.49 | 1863.6 | 15.884765625 | False |

| 8K source grid | Source tokens, min / median / max | Formatted native + answer, min / median / max | UTF-8 bytes, min / median / max |
|---|---:|---:|---:|
| synth:S1 | 7892 / 8097.5 / 8558 | 8029 / 8235 / 8696 | 27532 / 33774 / 37251 |
| synth:S2_multikey | 7775 / 8130 / 8755 | 7915 / 8269.5 / 8894 | 25103 / 33592.5 / 37329 |
| synth:S2_multivalue | 7938 / 8192.5 / 8711 | 8144 / 8398.5 / 8917 | 26743 / 32980 / 37884 |
| babilong:qa1 | 6370 / 7377 / 7864 | 6597 / 7604 / 8091 | 26058 / 30431.5 / 34049 |
| babilong:qa2 | 6517 / 7415 / 7749 | 6770 / 7668 / 8002 | 24140 / 30305 / 32467 |
| babilong:qa3 | 6132 / 7429.5 / 7719 | 6450 / 7747.5 / 8037 | 22050 / 30690.5 / 33222 |
| babilong:qa4 | 5893 / 7405.5 / 7885 | 6080 / 7592.5 / 8072 | 25151 / 30981 / 33464 |
| babilong:qa5 | 6190 / 7477 / 8042 | 6443 / 7730 / 8296 | 23840 / 31074.5 / 33168 |
| code:CR1 | 9127 / 9664 / 10247 | 9262 / 9798 / 10385 | 27823 / 34079 / 39128 |
| code:CR2@a2 | 9127 / 9664 / 10247 | 10258 / 10796 / 11379 | 27823 / 34079 / 39128 |

Pilot projection for 35 additional IDs per cell across 30 cells was 0.540 hours excluding reload and summary. Pilot peak 16.00 GiB. Median native cell prefill 2546 tokens/s.

Observed server configuration

- `load_tensors: offloaded 49/49 layers to GPU`
- `llama_kv_cache: size = 4352.00 MiB (131072 cells,   8 layers,  1/1 seqs), K (q8_0): 2176.00 MiB, V (q8_0): 2176.00 MiB`
- `llama_kv_cache: size =  255.00 MiB (  1536 cells,  40 layers,  1/1 seqs), K (q8_0):  127.50 MiB, V (q8_0):  127.50 MiB`

| Task | N per arm | Native | Empty | Tight | Floor | Diagnostic |
|---|---|---:|---:|---:|---:|---|
| synth:S1 | [40, 40, 40] | 100.0% | 0.0% | 100.0% | 50.0% | clear |
| synth:S2_multikey | [40, 40, 40] | 82.5% | 0.0% | 100.0% | 50.0% | clear |
| synth:S2_multivalue | [40, 40, 40] | 77.5% | 0.0% | 100.0% | 50.0% | clear |
| babilong:qa1 | [40, 40, 40] | 77.5% | 0.0% | 97.5% | 33.3% | clear |
| babilong:qa2 | [40, 40, 40] | 55.0% | 10.0% | 72.5% | 33.3% | clear |
| babilong:qa3 | [40, 40, 40] | 47.5% | 27.5% | 72.5% | 33.3% | empty above chance +5 |
| babilong:qa4 | [40, 40, 40] | 60.0% | 7.5% | 72.5% | 33.3% | clear |
| babilong:qa5 | [40, 40, 40] | 85.0% | 20.0% | 90.0% | 28.6% | empty above chance +5 |
| code:CR1 | [40, 40, 40] | 100.0% | 0.0% | 100.0% | 50.0% | clear |
| code:CR2@a2 | [40, 40, 40] | 47.5% | 0.0% | 100.0% | 50.0% | below floor |

D-027 family means and reach reference eligibility

- S1 100.0% against 50.0%. G6 family pass True. Reference eligible True.
- S2 80.0% against 50.0%. G6 family pass True. Reference eligible True.
- BABILong 65.0% against 32.4%. G6 family pass True. Reference eligible True.
- CR1 100.0% against 50.0%. G6 family pass True. Reference eligible True.
- CR2 47.5% against 50.0%. G6 family pass False. Reference eligible True.

At least four families including CR1 and CR2 pass: False. Eligible families BABILong, CR1, S1, S2. All fixed cells retained.

## Permitted contrasts

| Reader | Status | Rows | Scope after clearance |
|---|---|---:|---|
| glm4 | reviewed with flags | 1200/1200 | E29 within-reader native, P-T, tail and evidence diagnostics |
| qwen3 | reviewed with flags | 1200/1200 | E29 within-reader native, P-T, tail and evidence diagnostics |
| gemma3 | reviewed with flags | 1200/1200 | E30 within-reader full and P-T only |

Incomplete or incompatible panels support no pooled inference. Control flags require review before an affected claim. A failed family floor excludes it from G6-eligible summaries. An ineligible S1 or S2 reference prevents the corresponding H15 reach condition. All nine Gemma tasks remain mandatory regardless of floor. D-079 and D-080 specify distinct future comparisons. No cross-reader accuracy contrast is authorized here.

## Reproduction

From the repository root in the project environment, run the following in order. The pilot counts toward the full panel. The pilot forecast for the subsequent 3,150 answers was 1.31 hours of row time.

~~~powershell
python -m pytest tests/test_d6a.py --no-gpu
python scripts/d6a_inputs.py
python scripts/run_d6a.py --stage probe
python scripts/run_d6a.py --stage pilot
python scripts/run_d6a.py --stage full
python scripts/d6a_summary.py
~~~

## Audit

5 incident records retained in runs.jsonl. No incident counts as an answer.
- glm4_9b_0414_q6kv8 at 4b8caf4 — served capacity
- qwen3_8b_q6kv8 at 4b8caf4 — served capacity
- gemma3_12b_it_q6kv8 at 4b8caf4 — served capacity
- glm4_9b_0414_q6kv8 at fddfe4c — truncated input
- qwen3_8b_q6kv8 at fddfe4c — Unicode round trip 'e\u0301 \u03b1\t\u03b2  \nEND'

D-081 corrected the parser for the served sequence length. D-082 repeated the GLM fixture and left one decode position unused in the GLM and Qwen maximum probes. Both retained 32 reserved positions. Qwen accepts NFC-equivalent text on the normalization test and requires NFC on scored inputs.

The Gemma warm outputs matched cold outputs, but changed requests showed no reuse. Only the exact repeat reused tokens. All reported scores use a cold prompt. The distant word probe tests serialization and reports retrieval separately. A wrong word does not imply truncation.

The Windows host restarted after 100 GLM pilot answers and 150 Gemma answers. The journal retained each completed answer. The clock carried its five-minute reserve forward. The GLM fixture was repeated once following the boundary incident. Only scored answers enter the controls.

At the 8K probe, Qwen prefilled 3,554 tokens/s versus approximately 4,290 in the earlier setup benchmark. The weight and KV formats and inputs differ. GLM and Gemma have no matching historical baseline. These numbers are equipment checks only. Pilot cell files split cold prefill and decoding, with zero indexing and no warm reuse in controls. Wall time comes from non-streaming responses. First-token latency was not measured independently.

## Completed control review

All 90 cells contain 40 distinct responses. The 450 pilots and 3,150 subsequent answers share the same manifest, configuration and prompt hashes per ID. Clean revision counts follow.

{'fddfe4c': 150, '4771668': 300, '7886afb': 3150}

GLM and Qwen clear all five family floors including both code families. GLM qa3 falls short individually at 13/40. Gemma misses CR2 at 19/40 and fails the four-including-code rule. The fixed nine-task Gemma panel retains CR2. Exclude CR2 only from its separately labeled eligible subset.

The elevated empty controls are confined to qa3 and qa5. All inspected context blocks were empty. The demonstrations and question still constrain the answer space. Repeated questions and answer preferences can raise accuracy above uniform guessing. These controls cannot identify the cause or exclude prior exposure.

- babilong:qa3 has 15 distinct empty prompts for 40 questions.
- babilong:qa5 has 24 distinct empty prompts for 40 questions.

Retain flagged cells and interpret affected BABILong and pooled breadth results descriptively. No claim of context use from raw accuracy alone. H15 is eligible on S1 and S2 for both matched readers. Native reference means are 100% and 95% for GLM and 100% and 97.5% for Qwen. Corresponding 90% thresholds are 90% and 85.5% for GLM and 90% and 87.75% for Qwen. No E29 or E30 effect is established here.
