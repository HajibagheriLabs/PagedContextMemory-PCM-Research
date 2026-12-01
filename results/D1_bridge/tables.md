# D1 summary (E15 engine bridge, E16 vendor YaRN)

Gate G4: FAIL (BF16; per family (S2, BABILong; both conditions pooled): paired-difference interval contains 0 and identical-answer rate >= 0.85 (D-061))

## E15, bf16 (reader_1p7b_gguf)

| Family | Pairs | Identical | Acc. Phase A | Acc. llama.cpp | Difference [95% CI] | Unmatched prompts |
|---|---|---|---|---|---|---|
| S2 | 400 | 381 (95.2%) | 83.2 | 83.0 | -0.2 [-1.8, +1.2] | 0 |
| BABILong | 1000 | 968 (96.8%) | 48.8 | 48.1 | -0.7 [-1.4, -0.1] | 0 |

| Condition / task | Pairs | Identical | Acc. Phase A | Acc. llama.cpp | Difference [95% CI] |
|---|---|---|---|---|---|
| native-8k|synth:S2_multikey | 100 | 100 | 86.0 | 86.0 | +0.0 [+0.0, +0.0] |
| native-8k|synth:S2_multivalue | 100 | 93 | 79.0 | 81.0 | +2.0 [-2.0, +6.0] |
| native-8k|babilong:qa1 | 100 | 96 | 79.0 | 79.0 | +0.0 [+0.0, +0.0] |
| native-8k|babilong:qa2 | 100 | 95 | 48.0 | 47.0 | -1.0 [-5.0, +2.0] |
| native-8k|babilong:qa3 | 100 | 99 | 31.0 | 31.0 | +0.0 [+0.0, +0.0] |
| native-8k|babilong:qa4 | 100 | 98 | 50.0 | 50.0 | +0.0 [+0.0, +0.0] |
| native-8k|babilong:qa5 | 100 | 97 | 78.0 | 75.0 | -3.0 [-7.0, +0.0] |
| pcm-text-128k|synth:S2_multikey | 100 | 99 | 87.0 | 86.0 | -1.0 [-3.0, +0.0] |
| pcm-text-128k|synth:S2_multivalue | 100 | 89 | 81.0 | 79.0 | -2.0 [-6.0, +2.0] |
| pcm-text-128k|babilong:qa1 | 100 | 96 | 56.0 | 54.0 | -2.0 [-5.0, +0.0] |
| pcm-text-128k|babilong:qa2 | 100 | 97 | 11.0 | 11.0 | +0.0 [+0.0, +0.0] |
| pcm-text-128k|babilong:qa3 | 100 | 95 | 26.0 | 25.0 | -1.0 [-3.0, +0.0] |
| pcm-text-128k|babilong:qa4 | 100 | 98 | 41.0 | 41.0 | +0.0 [+0.0, +0.0] |
| pcm-text-128k|babilong:qa5 | 100 | 97 | 68.0 | 68.0 | +0.0 [-3.0, +3.0] |

## E15, q8 (reader_1p7b_q8)

| Family | Pairs | Identical | Acc. Phase A | Acc. llama.cpp | Difference [95% CI] | Unmatched prompts |
|---|---|---|---|---|---|---|
| S2 | 400 | 370 (92.5%) | 83.2 | 81.2 | -2.0 [-4.0, -0.2] | 0 |
| BABILong | 1000 | 942 (94.2%) | 48.8 | 47.9 | -0.9 [-1.9, +0.0] | 0 |

| Condition / task | Pairs | Identical | Acc. Phase A | Acc. llama.cpp | Difference [95% CI] |
|---|---|---|---|---|---|
| native-8k|synth:S2_multikey | 100 | 100 | 86.0 | 86.0 | +0.0 [+0.0, +0.0] |
| native-8k|synth:S2_multivalue | 100 | 92 | 79.0 | 75.0 | -4.0 [-8.0, -1.0] |
| native-8k|babilong:qa1 | 100 | 93 | 79.0 | 79.0 | +0.0 [-3.0, +3.0] |
| native-8k|babilong:qa2 | 100 | 96 | 48.0 | 48.0 | +0.0 [-3.0, +3.0] |
| native-8k|babilong:qa3 | 100 | 97 | 31.0 | 31.0 | +0.0 [+0.0, +0.0] |
| native-8k|babilong:qa4 | 100 | 95 | 50.0 | 52.0 | +2.0 [+0.0, +5.0] |
| native-8k|babilong:qa5 | 100 | 96 | 78.0 | 74.0 | -4.0 [-8.0, -1.0] |
| pcm-text-128k|synth:S2_multikey | 100 | 97 | 87.0 | 86.0 | -1.0 [-5.0, +2.0] |
| pcm-text-128k|synth:S2_multivalue | 100 | 81 | 81.0 | 78.0 | -3.0 [-8.0, +2.0] |
| pcm-text-128k|babilong:qa1 | 100 | 93 | 56.0 | 53.0 | -3.0 [-7.0, +0.0] |
| pcm-text-128k|babilong:qa2 | 100 | 86 | 11.0 | 11.0 | +0.0 [-3.0, +3.0] |
| pcm-text-128k|babilong:qa3 | 100 | 92 | 26.0 | 21.0 | -5.0 [-10.0, -1.0] |
| pcm-text-128k|babilong:qa4 | 100 | 96 | 41.0 | 42.0 | +1.0 [+0.0, +3.0] |
| pcm-text-128k|babilong:qa5 | 100 | 98 | 68.0 | 68.0 | +0.0 [-3.0, +3.0] |

## E16 (M1 at 128K, original 32,768) against E2 (original 40,960)

| Family | Pairs | Acc. E2 | Acc. E16 | E16 - E2 [95% CI] | P-T - M1 with E2 | P-T - M1 with E16 | H1 reading changes |
|---|---|---|---|---|---|---|---|
| S2 | 80 | 31.2 | 33.8 | +2.5 [-10.0, +15.0] | +55.0 [+42.5, +67.5] | +52.5 [+40.0, +65.0] | no |
| BABILong | 200 | 26.0 | 26.0 | +0.0 [-5.5, +5.5] | +19.0 [+11.5, +26.5] | +19.0 [+11.0, +27.5] | no |

Prompts plus answers above 131,072 tokens: 0 (max 0 over).

