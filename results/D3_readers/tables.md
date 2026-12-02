# D3 summary (scripts/d3_summary.py)

## G5 (Q8_0 - BF16, Qwen3-8B, every stage-1 pair)
pooled -0.1 [-0.5, +0.3] points, n 1600, identical 98.3%: PASS

| Stage | Reader | Method | Task | Length | n | Acc | CI | at budget | prompt tokens |
|---|---|---|---|---|---|---|---|---|---|
| e17s1 | 8b-q8 | n0-8b-q8-c16k | synth:S1 | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8254 |
| e17s1 | 8b-q8 | n0-8b-q8-c16k | synth:S2_multikey | 8k | 100 | 98.0 | [95.0, 100.0] | 0.0 | 8256 |
| e17s1 | 8b-q8 | n0-8b-q8-c16k | synth:S2_multivalue | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8259 |
| e17s1 | 8b-q8 | n0-8b-q8-c16k | synth:S3_h3 | 8k | 100 | 37.0 | [28.0, 47.0] | 0.0 | 8265 |
| e17s1 | 8b-q8 | n0-8b-q8-c16k | babilong:qa1 | 8k | 100 | 86.0 | [79.0, 92.0] | 0.0 | 7632 |
| e17s1 | 8b-q8 | n0-8b-q8-c16k | babilong:qa2 | 8k | 100 | 54.0 | [44.0, 64.0] | 0.0 | 7593 |
| e17s1 | 8b-q8 | n0-8b-q8-c16k | babilong:qa3 | 8k | 100 | 29.0 | [20.0, 38.0] | 0.0 | 7738 |
| e17s1 | 8b-q8 | n0-8b-q8-c16k | babilong:qa4 | 8k | 100 | 57.0 | [47.0, 67.0] | 0.0 | 7543 |
| e17s1 | 8b-q8 | n0-8b-q8-c16k | babilong:qa5 | 8k | 100 | 80.0 | [72.0, 87.0] | 0.0 | 7654 |
| e17s1 | 8b-q8 | n0-8b-q8-c16k | code:CR1 | 8k | 100 | 95.0 | [90.0, 99.0] | 0.0 | 8248 |
| e17s1 | 8b-q8 | n0-8b-q8-c16k | code:CR2 | 8k | 100 | 4.0 | [1.0, 8.0] | 0.0 | 8245 |
| e17s1 | 8b-q8 | pt-8b-q8-c16k | synth:S2_multikey | 128k | 100 | 95.0 | [90.0, 99.0] | 0.0 | 8329 |
| e17s1 | 8b-q8 | pt-8b-q8-c16k | synth:S2_multivalue | 128k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8315 |
| e17s1 | 8b-q8 | pt-8b-q8-c16k | babilong:qa1 | 128k | 100 | 77.0 | [69.0, 85.0] | 1.0 | 8440 |
| e17s1 | 8b-q8 | pt-8b-q8-c16k | babilong:qa2 | 128k | 100 | 9.0 | [4.0, 15.0] | 0.0 | 8472 |
| e17s1 | 8b-q8 | pt-code-8b-q8-c16k | code:CR2 | 128k | 100 | 0.0 | [0.0, 0.0] | 0.0 | 8041 |
| e17s1 | 8b-bf16 | n0-8b-bf16-c16k | synth:S1 | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8254 |
| e17s1 | 8b-bf16 | n0-8b-bf16-c16k | synth:S2_multikey | 8k | 100 | 97.0 | [93.0, 100.0] | 0.0 | 8256 |
| e17s1 | 8b-bf16 | n0-8b-bf16-c16k | synth:S2_multivalue | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8259 |
| e17s1 | 8b-bf16 | n0-8b-bf16-c16k | synth:S3_h3 | 8k | 100 | 39.0 | [30.0, 49.0] | 0.0 | 8265 |
| e17s1 | 8b-bf16 | n0-8b-bf16-c16k | babilong:qa1 | 8k | 100 | 87.0 | [80.0, 93.0] | 0.0 | 7632 |
| e17s1 | 8b-bf16 | n0-8b-bf16-c16k | babilong:qa2 | 8k | 100 | 54.0 | [44.0, 64.0] | 0.0 | 7593 |
| e17s1 | 8b-bf16 | n0-8b-bf16-c16k | babilong:qa3 | 8k | 100 | 28.0 | [19.0, 37.0] | 0.0 | 7738 |
| e17s1 | 8b-bf16 | n0-8b-bf16-c16k | babilong:qa4 | 8k | 100 | 59.0 | [49.0, 68.0] | 0.0 | 7543 |
| e17s1 | 8b-bf16 | n0-8b-bf16-c16k | babilong:qa5 | 8k | 100 | 80.0 | [72.0, 87.0] | 0.0 | 7654 |
| e17s1 | 8b-bf16 | n0-8b-bf16-c16k | code:CR1 | 8k | 100 | 95.0 | [90.0, 99.0] | 0.0 | 8248 |
| e17s1 | 8b-bf16 | n0-8b-bf16-c16k | code:CR2 | 8k | 100 | 2.0 | [0.0, 5.0] | 0.0 | 8245 |
| e17s1 | 8b-bf16 | pt-8b-bf16-c16k | synth:S2_multikey | 128k | 100 | 95.0 | [90.0, 99.0] | 0.0 | 8329 |
| e17s1 | 8b-bf16 | pt-8b-bf16-c16k | synth:S2_multivalue | 128k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8315 |
| e17s1 | 8b-bf16 | pt-8b-bf16-c16k | babilong:qa1 | 128k | 100 | 78.0 | [70.0, 86.0] | 1.0 | 8440 |
| e17s1 | 8b-bf16 | pt-8b-bf16-c16k | babilong:qa2 | 128k | 100 | 9.0 | [4.0, 15.0] | 0.0 | 8472 |
| e17s1 | 8b-bf16 | pt-code-8b-bf16-c16k | code:CR2 | 128k | 100 | 0.0 | [0.0, 0.0] | 0.0 | 8041 |
| e17s2 | 8b-q6k | n0-8b-q6k-c16k | synth:S1 | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8254 |
| e17s2 | 8b-q6k | n0-8b-q6k-c16k | synth:S2_multikey | 8k | 100 | 98.0 | [95.0, 100.0] | 0.0 | 8256 |
| e17s2 | 8b-q6k | n0-8b-q6k-c16k | synth:S2_multivalue | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8259 |
| e17s2 | 8b-q6k | n0-8b-q6k-c16k | synth:S3_h3 | 8k | 100 | 41.0 | [32.0, 51.0] | 0.0 | 8265 |
| e17s2 | 8b-q6k | n0-8b-q6k-c16k | babilong:qa1 | 8k | 100 | 87.0 | [80.0, 93.0] | 0.0 | 7632 |
| e17s2 | 8b-q6k | n0-8b-q6k-c16k | babilong:qa2 | 8k | 100 | 53.0 | [43.0, 63.0] | 0.0 | 7593 |
| e17s2 | 8b-q6k | n0-8b-q6k-c16k | babilong:qa3 | 8k | 100 | 30.0 | [21.0, 39.0] | 0.0 | 7738 |
| e17s2 | 8b-q6k | n0-8b-q6k-c16k | babilong:qa4 | 8k | 100 | 56.0 | [46.0, 66.0] | 0.0 | 7543 |
| e17s2 | 8b-q6k | n0-8b-q6k-c16k | babilong:qa5 | 8k | 100 | 76.0 | [67.0, 84.0] | 0.0 | 7654 |
| e17s2 | 8b-q6k | n0-8b-q6k-c16k | code:CR1 | 8k | 100 | 95.0 | [90.0, 99.0] | 0.0 | 8248 |
| e17s2 | 8b-q6k | n0-8b-q6k-c16k | code:CR2 | 8k | 100 | 2.0 | [0.0, 5.0] | 0.0 | 8245 |
| e17s2 | 8b-q4km | n0-8b-q4km-c16k | synth:S1 | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8254 |
| e17s2 | 8b-q4km | n0-8b-q4km-c16k | synth:S2_multikey | 8k | 100 | 98.0 | [95.0, 100.0] | 0.0 | 8256 |
| e17s2 | 8b-q4km | n0-8b-q4km-c16k | synth:S2_multivalue | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8259 |
| e17s2 | 8b-q4km | n0-8b-q4km-c16k | synth:S3_h3 | 8k | 100 | 42.0 | [32.0, 52.0] | 0.0 | 8265 |
| e17s2 | 8b-q4km | n0-8b-q4km-c16k | babilong:qa1 | 8k | 100 | 87.0 | [80.0, 93.0] | 0.0 | 7632 |
| e17s2 | 8b-q4km | n0-8b-q4km-c16k | babilong:qa2 | 8k | 100 | 54.0 | [44.0, 64.0] | 0.0 | 7593 |
| e17s2 | 8b-q4km | n0-8b-q4km-c16k | babilong:qa3 | 8k | 100 | 31.0 | [22.0, 40.0] | 0.0 | 7738 |
| e17s2 | 8b-q4km | n0-8b-q4km-c16k | babilong:qa4 | 8k | 100 | 53.0 | [43.0, 63.0] | 0.0 | 7543 |
| e17s2 | 8b-q4km | n0-8b-q4km-c16k | babilong:qa5 | 8k | 100 | 80.0 | [72.0, 88.0] | 0.0 | 7654 |
| e17s2 | 8b-q4km | n0-8b-q4km-c16k | code:CR1 | 8k | 100 | 97.0 | [93.0, 100.0] | 0.0 | 8248 |
| e17s2 | 8b-q4km | n0-8b-q4km-c16k | code:CR2 | 8k | 100 | 1.0 | [0.0, 3.0] | 0.0 | 8245 |
| e17s2 | 8b-udq4kxl | n0-8b-udq4kxl-c16k | synth:S1 | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8254 |
| e17s2 | 8b-udq4kxl | n0-8b-udq4kxl-c16k | synth:S2_multikey | 8k | 100 | 98.0 | [95.0, 100.0] | 0.0 | 8256 |
| e17s2 | 8b-udq4kxl | n0-8b-udq4kxl-c16k | synth:S2_multivalue | 8k | 100 | 99.0 | [97.0, 100.0] | 0.0 | 8259 |
| e17s2 | 8b-udq4kxl | n0-8b-udq4kxl-c16k | synth:S3_h3 | 8k | 100 | 41.0 | [31.0, 51.0] | 0.0 | 8265 |
| e17s2 | 8b-udq4kxl | n0-8b-udq4kxl-c16k | babilong:qa1 | 8k | 100 | 83.0 | [75.0, 90.0] | 0.0 | 7632 |
| e17s2 | 8b-udq4kxl | n0-8b-udq4kxl-c16k | babilong:qa2 | 8k | 100 | 52.0 | [42.0, 62.0] | 0.0 | 7593 |
| e17s2 | 8b-udq4kxl | n0-8b-udq4kxl-c16k | babilong:qa3 | 8k | 100 | 28.0 | [19.0, 37.0] | 0.0 | 7738 |
| e17s2 | 8b-udq4kxl | n0-8b-udq4kxl-c16k | babilong:qa4 | 8k | 100 | 61.0 | [51.0, 70.0] | 0.0 | 7543 |
| e17s2 | 8b-udq4kxl | n0-8b-udq4kxl-c16k | babilong:qa5 | 8k | 100 | 76.0 | [68.0, 84.0] | 0.0 | 7654 |
| e17s2 | 8b-udq4kxl | n0-8b-udq4kxl-c16k | code:CR1 | 8k | 100 | 95.0 | [90.0, 99.0] | 0.0 | 8248 |
| e17s2 | 8b-udq4kxl | n0-8b-udq4kxl-c16k | code:CR2 | 8k | 100 | 3.0 | [0.0, 7.0] | 0.0 | 8245 |
| e17s2 | 8b-iq4xs | n0-8b-iq4xs-c16k | synth:S1 | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8254 |
| e17s2 | 8b-iq4xs | n0-8b-iq4xs-c16k | synth:S2_multikey | 8k | 100 | 98.0 | [95.0, 100.0] | 0.0 | 8256 |
| e17s2 | 8b-iq4xs | n0-8b-iq4xs-c16k | synth:S2_multivalue | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8259 |
| e17s2 | 8b-iq4xs | n0-8b-iq4xs-c16k | synth:S3_h3 | 8k | 100 | 33.0 | [24.0, 42.0] | 0.0 | 8265 |
| e17s2 | 8b-iq4xs | n0-8b-iq4xs-c16k | babilong:qa1 | 8k | 100 | 83.0 | [75.0, 90.0] | 0.0 | 7632 |
| e17s2 | 8b-iq4xs | n0-8b-iq4xs-c16k | babilong:qa2 | 8k | 100 | 53.0 | [43.0, 63.0] | 0.0 | 7593 |
| e17s2 | 8b-iq4xs | n0-8b-iq4xs-c16k | babilong:qa3 | 8k | 100 | 30.0 | [21.0, 39.0] | 0.0 | 7738 |
| e17s2 | 8b-iq4xs | n0-8b-iq4xs-c16k | babilong:qa4 | 8k | 100 | 54.0 | [44.0, 64.0] | 0.0 | 7543 |
| e17s2 | 8b-iq4xs | n0-8b-iq4xs-c16k | babilong:qa5 | 8k | 100 | 78.0 | [70.0, 86.0] | 0.0 | 7654 |
| e17s2 | 8b-iq4xs | n0-8b-iq4xs-c16k | code:CR1 | 8k | 100 | 96.0 | [92.0, 99.0] | 0.0 | 8248 |
| e17s2 | 8b-iq4xs | n0-8b-iq4xs-c16k | code:CR2 | 8k | 100 | 1.0 | [0.0, 3.0] | 0.0 | 8245 |
| floors | 8b-q8 | n0-8b-q8-c16k | synth:S1 | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8254 |
| floors | 8b-q8 | n0-8b-q8-c16k | synth:S2_multikey | 8k | 100 | 98.0 | [95.0, 100.0] | 0.0 | 8256 |
| floors | 8b-q8 | n0-8b-q8-c16k | synth:S2_multivalue | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8259 |
| floors | 8b-q8 | n0-8b-q8-c16k | synth:S3_h2 | 8k | 100 | 63.0 | [54.0, 72.0] | 0.0 | 8265 |
| floors | 8b-q8 | n0-8b-q8-c16k | synth:S3_h3 | 8k | 100 | 37.0 | [28.0, 47.0] | 0.0 | 8265 |
| floors | 8b-q8 | n0-8b-q8-c16k | synth:S3_h4 | 8k | 100 | 20.0 | [12.0, 28.0] | 1.0 | 8265 |
| floors | 8b-q8 | n0-8b-q8-c16k | synth:S4_count | 8k | 100 | 7.0 | [2.0, 12.0] | 0.0 | 8256 |
| floors | 8b-q8 | n0-8b-q8-c16k | synth:S4_freq | 8k | 100 | 75.0 | [66.0, 83.0] | 0.0 | 8256 |
| floors | 8b-q8 | n0-8b-q8-c16k | babilong:qa1 | 8k | 100 | 86.0 | [79.0, 92.0] | 0.0 | 7632 |
| floors | 8b-q8 | n0-8b-q8-c16k | babilong:qa2 | 8k | 100 | 54.0 | [44.0, 64.0] | 0.0 | 7593 |
| floors | 8b-q8 | n0-8b-q8-c16k | babilong:qa3 | 8k | 100 | 29.0 | [20.0, 38.0] | 0.0 | 7738 |
| floors | 8b-q8 | n0-8b-q8-c16k | babilong:qa4 | 8k | 100 | 57.0 | [47.0, 67.0] | 0.0 | 7543 |
| floors | 8b-q8 | n0-8b-q8-c16k | babilong:qa5 | 8k | 100 | 80.0 | [72.0, 87.0] | 0.0 | 7654 |
| floors | 8b-q8 | n0-8b-q8-c16k | babilong:qa6 | 8k | 100 | 89.0 | [83.0, 95.0] | 0.0 | 7643 |
| floors | 8b-q8 | n0-8b-q8-c16k | babilong:qa7 | 8k | 100 | 12.0 | [6.0, 19.0] | 0.0 | 7633 |
| floors | 8b-q8 | n0-8b-q8-c16k | babilong:qa8 | 8k | 100 | 50.0 | [40.0, 60.0] | 0.0 | 7641 |
| floors | 8b-q8 | n0-8b-q8-c16k | babilong:qa9 | 8k | 100 | 95.0 | [90.0, 99.0] | 0.0 | 7573 |
| floors | 8b-q8 | n0-8b-q8-c16k | babilong:qa10 | 8k | 100 | 56.0 | [46.0, 66.0] | 0.0 | 7611 |
| floors | 8b-q8 | n0-8b-q8-c16k | code:CR1 | 8k | 100 | 95.0 | [90.0, 99.0] | 0.0 | 8248 |
| floors | 8b-q8 | n0-8b-q8-c16k | code:CR2 | 8k | 100 | 4.0 | [1.0, 8.0] | 0.0 | 8245 |
| floors | 8b-q8 | n0-8b-q8-c16k | code:CR3 | 8k | 100 | 2.0 | [0.0, 5.0] | 36.0 | 8251 |
| floors | 8b-q8 | n0-8b-q8-c16k | code:CR4 | 8k | 100 | 9.0 | [4.0, 15.0] | 0.0 | 8236 |
| floors | 4b | n0-4b-c16k | synth:S1 | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8254 |
| floors | 4b | n0-4b-c16k | synth:S2_multikey | 8k | 100 | 96.0 | [92.0, 99.0] | 0.0 | 8256 |
| floors | 4b | n0-4b-c16k | synth:S2_multivalue | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8259 |
| floors | 4b | n0-4b-c16k | synth:S3_h2 | 8k | 100 | 74.0 | [65.0, 83.0] | 0.0 | 8265 |
| floors | 4b | n0-4b-c16k | synth:S3_h3 | 8k | 100 | 40.0 | [31.0, 50.0] | 0.0 | 8265 |
| floors | 4b | n0-4b-c16k | synth:S3_h4 | 8k | 100 | 26.0 | [18.0, 35.0] | 15.0 | 8265 |
| floors | 4b | n0-4b-c16k | synth:S4_count | 8k | 100 | 4.0 | [1.0, 8.0] | 0.0 | 8256 |
| floors | 4b | n0-4b-c16k | synth:S4_freq | 8k | 100 | 71.0 | [62.0, 80.0] | 0.0 | 8256 |
| floors | 4b | n0-4b-c16k | babilong:qa1 | 8k | 100 | 82.0 | [74.0, 89.0] | 0.0 | 7632 |
| floors | 4b | n0-4b-c16k | babilong:qa2 | 8k | 100 | 42.0 | [32.0, 52.0] | 0.0 | 7593 |
| floors | 4b | n0-4b-c16k | babilong:qa3 | 8k | 100 | 32.0 | [23.0, 41.0] | 0.0 | 7738 |
| floors | 4b | n0-4b-c16k | babilong:qa4 | 8k | 100 | 52.0 | [42.0, 62.0] | 0.0 | 7543 |
| floors | 4b | n0-4b-c16k | babilong:qa5 | 8k | 100 | 76.0 | [67.0, 84.0] | 0.0 | 7654 |
| floors | 4b | n0-4b-c16k | babilong:qa6 | 8k | 100 | 81.0 | [73.0, 88.0] | 0.0 | 7643 |
| floors | 4b | n0-4b-c16k | babilong:qa7 | 8k | 100 | 23.0 | [15.0, 31.0] | 0.0 | 7633 |
| floors | 4b | n0-4b-c16k | babilong:qa8 | 8k | 100 | 44.0 | [34.0, 54.0] | 0.0 | 7641 |
| floors | 4b | n0-4b-c16k | babilong:qa9 | 8k | 100 | 87.0 | [80.0, 93.0] | 0.0 | 7573 |
| floors | 4b | n0-4b-c16k | babilong:qa10 | 8k | 100 | 66.0 | [56.0, 75.0] | 0.0 | 7611 |
| floors | 4b | n0-4b-c16k | code:CR1 | 8k | 100 | 98.0 | [95.0, 100.0] | 0.0 | 8248 |
| floors | 4b | n0-4b-c16k | code:CR2 | 8k | 100 | 17.0 | [10.0, 24.0] | 1.0 | 8245 |
| floors | 4b | n0-4b-c16k | code:CR3 | 8k | 100 | 1.0 | [0.0, 3.0] | 27.0 | 8251 |
| floors | 4b | n0-4b-c16k | code:CR4 | 8k | 100 | 0.0 | [0.0, 0.0] | 0.0 | 8236 |
| floors | 4b-2507 | n0-4b-2507-c16k | synth:S1 | 8k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 8250 |
| floors | 4b-2507 | n0-4b-2507-c16k | synth:S2_multikey | 8k | 100 | 99.0 | [97.0, 100.0] | 0.0 | 8252 |
| floors | 4b-2507 | n0-4b-2507-c16k | synth:S2_multivalue | 8k | 100 | 98.0 | [95.0, 100.0] | 0.0 | 8255 |
| floors | 4b-2507 | n0-4b-2507-c16k | synth:S3_h2 | 8k | 100 | 73.0 | [64.0, 82.0] | 4.0 | 8261 |
| floors | 4b-2507 | n0-4b-2507-c16k | synth:S3_h3 | 8k | 100 | 46.0 | [36.0, 56.0] | 17.0 | 8261 |
| floors | 4b-2507 | n0-4b-2507-c16k | synth:S3_h4 | 8k | 100 | 19.0 | [12.0, 27.0] | 22.0 | 8261 |
| floors | 4b-2507 | n0-4b-2507-c16k | synth:S4_count | 8k | 100 | 5.0 | [1.0, 10.0] | 0.0 | 8252 |
| floors | 4b-2507 | n0-4b-2507-c16k | synth:S4_freq | 8k | 100 | 88.0 | [81.0, 94.0] | 0.0 | 8252 |
| floors | 4b-2507 | n0-4b-2507-c16k | babilong:qa1 | 8k | 100 | 86.0 | [79.0, 92.0] | 3.0 | 7628 |
| floors | 4b-2507 | n0-4b-2507-c16k | babilong:qa2 | 8k | 100 | 42.0 | [32.0, 52.0] | 8.0 | 7589 |
| floors | 4b-2507 | n0-4b-2507-c16k | babilong:qa3 | 8k | 100 | 28.0 | [19.0, 37.0] | 0.0 | 7734 |
| floors | 4b-2507 | n0-4b-2507-c16k | babilong:qa4 | 8k | 100 | 59.0 | [49.0, 69.0] | 0.0 | 7539 |
| floors | 4b-2507 | n0-4b-2507-c16k | babilong:qa5 | 8k | 100 | 82.0 | [74.0, 89.0] | 1.0 | 7650 |
| floors | 4b-2507 | n0-4b-2507-c16k | babilong:qa6 | 8k | 100 | 89.0 | [82.0, 95.0] | 0.0 | 7639 |
| floors | 4b-2507 | n0-4b-2507-c16k | babilong:qa7 | 8k | 100 | 35.0 | [26.0, 44.0] | 0.0 | 7629 |
| floors | 4b-2507 | n0-4b-2507-c16k | babilong:qa8 | 8k | 100 | 56.0 | [46.0, 66.0] | 0.0 | 7637 |
| floors | 4b-2507 | n0-4b-2507-c16k | babilong:qa9 | 8k | 100 | 92.0 | [86.0, 97.0] | 0.0 | 7569 |
| floors | 4b-2507 | n0-4b-2507-c16k | babilong:qa10 | 8k | 100 | 61.0 | [51.0, 70.0] | 0.0 | 7607 |
| floors | 4b-2507 | n0-4b-2507-c16k | code:CR1 | 8k | 100 | 98.0 | [95.0, 100.0] | 0.0 | 8244 |
| floors | 4b-2507 | n0-4b-2507-c16k | code:CR2 | 8k | 100 | 2.0 | [0.0, 5.0] | 30.0 | 8241 |
| floors | 4b-2507 | n0-4b-2507-c16k | code:CR3 | 8k | 100 | 4.0 | [1.0, 8.0] | 38.0 | 8247 |
| floors | 4b-2507 | n0-4b-2507-c16k | code:CR4 | 8k | 100 | 4.0 | [1.0, 8.0] | 0.0 | 8232 |
| curves | 8b-q8 | n0-8b-q8-c32k | synth:S2_multikey | 16k | 100 | 97.0 | [93.0, 100.0] | 0.0 | 16432 |
| curves | 8b-q8 | n0-8b-q8-c32k | synth:S2_multivalue | 16k | 100 | 97.0 | [93.0, 100.0] | 0.0 | 16435 |
| curves | 8b-q8 | n0-8b-q8-c32k | babilong:qa1 | 16k | 100 | 80.0 | [72.0, 87.0] | 0.0 | 15412 |
| curves | 8b-q8 | n0-8b-q8-c32k | babilong:qa2 | 16k | 100 | 50.0 | [40.0, 60.0] | 0.0 | 15432 |
| curves | 8b-q8 | n0-8b-q8-c32k | babilong:qa3 | 16k | 100 | 29.0 | [20.0, 38.0] | 0.0 | 15495 |
| curves | 8b-q8 | n0-8b-q8-c32k | babilong:qa4 | 16k | 100 | 61.0 | [51.0, 70.0] | 0.0 | 15329 |
| curves | 8b-q8 | n0-8b-q8-c32k | babilong:qa5 | 16k | 100 | 72.0 | [63.0, 80.0] | 1.0 | 15308 |
| curves | 8b-q8 | n0-8b-q8-c32k | code:CR1 | 16k | 100 | 85.0 | [78.0, 92.0] | 3.0 | 16395 |
| curves | 8b-q8 | n0-8b-q8-c32k | synth:S2_multikey | 32k | 100 | 95.0 | [90.0, 99.0] | 0.0 | 32623 |
| curves | 8b-q8 | n0-8b-q8-c32k | synth:S2_multivalue | 32k | 100 | 94.0 | [89.0, 98.0] | 1.0 | 32626 |
| curves | 8b-q8 | n0-8b-q8-c32k | babilong:qa1 | 32k | 99 | 68.7 | [59.6, 77.8] | 0.0 | 30948 |
| curves | 8b-q8 | n0-8b-q8-c32k | babilong:qa2 | 32k | 99 | 46.5 | [37.4, 56.6] | 0.0 | 30945 |
| curves | 8b-q8 | n0-8b-q8-c32k | babilong:qa3 | 32k | 99 | 31.3 | [22.2, 40.4] | 0.0 | 30975 |
| curves | 8b-q8 | n0-8b-q8-c32k | babilong:qa4 | 32k | 100 | 56.0 | [46.0, 65.0] | 1.0 | 30892 |
| curves | 8b-q8 | n0-8b-q8-c32k | babilong:qa5 | 32k | 100 | 71.0 | [62.0, 80.0] | 0.0 | 30913 |
| curves | 8b-q8 | n0-8b-q8-c32k | code:CR1 | 32k | 100 | 77.0 | [69.0, 85.0] | 3.0 | 32549 |
| curves | 4b-2507 | n0-4b-2507-c32k | synth:S2_multikey | 16k | 100 | 95.0 | [90.0, 99.0] | 0.0 | 16428 |
| curves | 4b-2507 | n0-4b-2507-c32k | synth:S2_multivalue | 16k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 16431 |
| curves | 4b-2507 | n0-4b-2507-c32k | babilong:qa1 | 16k | 100 | 74.0 | [65.0, 82.0] | 9.0 | 15408 |
| curves | 4b-2507 | n0-4b-2507-c32k | babilong:qa2 | 16k | 100 | 42.0 | [32.0, 52.0] | 8.0 | 15428 |
| curves | 4b-2507 | n0-4b-2507-c32k | babilong:qa3 | 16k | 100 | 26.0 | [18.0, 35.0] | 0.0 | 15491 |
| curves | 4b-2507 | n0-4b-2507-c32k | babilong:qa4 | 16k | 100 | 64.0 | [54.0, 73.0] | 0.0 | 15325 |
| curves | 4b-2507 | n0-4b-2507-c32k | babilong:qa5 | 16k | 100 | 76.0 | [67.0, 84.0] | 0.0 | 15304 |
| curves | 4b-2507 | n0-4b-2507-c32k | code:CR1 | 16k | 100 | 96.0 | [92.0, 99.0] | 2.0 | 16391 |
| curves | 4b-2507 | n0-4b-2507-c32k | synth:S2_multikey | 32k | 100 | 96.0 | [92.0, 99.0] | 0.0 | 32619 |
| curves | 4b-2507 | n0-4b-2507-c32k | synth:S2_multivalue | 32k | 100 | 98.0 | [95.0, 100.0] | 0.0 | 32622 |
| curves | 4b-2507 | n0-4b-2507-c32k | babilong:qa1 | 32k | 99 | 67.7 | [58.6, 76.8] | 7.1 | 30944 |
| curves | 4b-2507 | n0-4b-2507-c32k | babilong:qa2 | 32k | 99 | 34.3 | [25.3, 43.4] | 16.2 | 30941 |
| curves | 4b-2507 | n0-4b-2507-c32k | babilong:qa3 | 32k | 99 | 28.3 | [20.2, 37.4] | 0.0 | 30971 |
| curves | 4b-2507 | n0-4b-2507-c32k | babilong:qa4 | 32k | 100 | 61.0 | [51.0, 70.0] | 0.0 | 30888 |
| curves | 4b-2507 | n0-4b-2507-c32k | babilong:qa5 | 32k | 100 | 75.0 | [66.0, 83.0] | 1.0 | 30909 |
| curves | 4b-2507 | n0-4b-2507-c32k | code:CR1 | 32k | 100 | 91.0 | [85.0, 96.0] | 2.0 | 32545 |
| validity | 8b-q8 | nc-8b-q8-c16k | code:CR1 | 128k | 100 | 0.0 | [0.0, 0.0] | 1.0 | 67 |
| validity | 8b-q8 | nc-8b-q8-c16k | code:CR2 | 128k | 100 | 0.0 | [0.0, 0.0] | 2.0 | 62 |
| validity | 8b-q8 | nc-8b-q8-c16k | code:CR3 | 128k | 100 | 0.0 | [0.0, 0.0] | 27.0 | 68 |
| validity | 8b-q8 | nc-8b-q8-c16k | code:CR4 | 128k | 100 | 0.0 | [0.0, 0.0] | 0.0 | 53 |
| validity | 8b-q8 | m3t-code-8b-q8-c32k | code:CR1 | 128k | 100 | 95.0 | [90.0, 99.0] | 0.0 | 507 |
| validity | 8b-q8 | m3t-code-8b-q8-c32k | code:CR2 | 128k | 100 | 10.0 | [5.0, 16.0] | 2.0 | 1204 |
| validity | 8b-q8 | m3t-code-8b-q8-c32k | code:CR3 | 128k | 100 | 17.0 | [10.0, 24.0] | 7.0 | 1440 |
| validity | 8b-q8 | m3t-code-8b-q8-c32k | code:CR4 | 128k | 100 | 5.0 | [1.0, 10.0] | 0.0 | 4567 |
| validity | 8b-q8 | m3t-8b-q8-c32k | synth:S2_multikey | 128k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 462 |
| validity | 8b-q8 | m3t-8b-q8-c32k | synth:S2_multivalue | 128k | 100 | 100.0 | [100.0, 100.0] | 0.0 | 1630 |
| validity | 8b-q8 | m3t-8b-q8-c32k | babilong:qa1 | 128k | 100 | 90.0 | [84.0, 95.0] | 0.0 | 2406 |
| validity | 8b-q8 | m3t-8b-q8-c32k | babilong:qa2 | 128k | 100 | 47.0 | [37.0, 57.0] | 0.0 | 6245 |
| validity | 8b-q8 | m3t-8b-q8-c32k | babilong:qa3 | 128k | 100 | 29.0 | [20.0, 38.0] | 0.0 | 17299 |
| validity | 8b-q8 | m3t-8b-q8-c32k | babilong:qa4 | 128k | 100 | 63.0 | [53.0, 72.0] | 0.0 | 936 |
| validity | 8b-q8 | m3t-8b-q8-c32k | babilong:qa5 | 128k | 100 | 79.0 | [71.0, 87.0] | 0.0 | 7081 |
| ctx_check | 8b-q8 | n0-8b-q8-c32k | synth:S2_multikey | 8k | 20 | 100.0 | [100.0, 100.0] | 0.0 | 8256 |
| ctx_check | 8b-q8 | n0-8b-q8-c32k | babilong:qa1 | 8k | 20 | 85.0 | [70.0, 100.0] | 0.0 | 7623 |

## Floors (D-027) at native 8K
- 8b-q8: S1 100.0/50.0 pass, S2 99.0/50.0 pass, S3 40.0/50.0 fail, S4 41.0/45.0 fail, BABILong 61.2/32.4 pass, BABILong-ext 60.4/50.0 pass, CR1 95.0/50.0 pass, CR2 4.0/50.0 fail, CR3 2.0/50.0 fail, CR4 9.0/18.2 fail
- 4b: S1 100.0/50.0 pass, S2 98.0/50.0 pass, S3 46.7/50.0 fail, S4 37.5/45.0 fail, BABILong 56.8/32.4 pass, BABILong-ext 60.2/50.0 pass, CR1 98.0/50.0 pass, CR2 17.0/50.0 fail, CR3 1.0/50.0 fail, CR4 0.0/18.2 fail
- 4b-2507: S1 100.0/50.0 pass, S2 98.5/50.0 pass, S3 46.0/50.0 fail, S4 46.5/45.0 pass, BABILong 59.4/32.4 pass, BABILong-ext 66.6/50.0 pass, CR1 98.0/50.0 pass, CR2 2.0/50.0 fail, CR3 4.0/50.0 fail, CR4 4.0/18.2 fail

G6: {'read': True, 'reader': '8b-q8', 'passing': ['S1', 'S2', 'BABILong', 'BABILong-ext', 'CR1'], 'n_passing': 5, 'required': ['CR1', 'CR2'], 'passes': False}
G7: {'read': True, 'passes': True}
consumer-hardware: {'read': True, 'min_diff': -0.01, 'variant': '8b-q4km'}

## Native 8K references (family accuracy, D-027 threshold, ECL90 floor)
- 8b-q8 S1: 100.0 [100.0, 100.0] threshold 50.0 floor 30.0 retained
- 8b-q8 S2: 99.0 [97.5, 100.0] threshold 50.0 floor 30.0 retained
- 8b-q8 S3: 40.0 [35.0, 45.0] threshold 50.0 floor 30.0 not retained
- 8b-q8 S4: 41.0 [36.0, 46.0] threshold 45.0 floor 30.0 not retained
- 8b-q8 BABILong: 61.2 [57.2, 65.2] threshold 32.4 floor 32.4 retained
- 8b-q8 BABILong-ext: 60.4 [57.0, 63.8] threshold 50.0 floor 73.3 retained
- 8b-q8 CR1: 95.0 [90.0, 99.0] threshold 50.0 floor 30.0 retained
- 8b-q8 CR2: 4.0 [1.0, 8.0] threshold 50.0 floor 30.0 not retained
- 8b-q8 CR3: 2.0 [0.0, 5.0] threshold 50.0 floor 30.0 not retained
- 8b-q8 CR4: 9.0 [4.0, 15.0] threshold 18.2 floor 30.0 not retained
- 4b S1: 100.0 [100.0, 100.0] threshold 50.0 floor 30.0 retained
- 4b S2: 98.0 [96.0, 99.5] threshold 50.0 floor 30.0 retained
- 4b S3: 46.7 [41.3, 52.0] threshold 50.0 floor 30.0 not retained
- 4b S4: 37.5 [32.5, 42.0] threshold 45.0 floor 30.0 not retained
- 4b BABILong: 56.8 [52.8, 60.8] threshold 32.4 floor 32.4 retained
- 4b BABILong-ext: 60.2 [56.4, 64.0] threshold 50.0 floor 73.3 retained
- 4b CR1: 98.0 [95.0, 100.0] threshold 50.0 floor 30.0 retained
- 4b CR2: 17.0 [10.0, 24.0] threshold 50.0 floor 30.0 not retained
- 4b CR3: 1.0 [0.0, 3.0] threshold 50.0 floor 30.0 not retained
- 4b CR4: 0.0 [0.0, 0.0] threshold 18.2 floor 30.0 not retained
- 4b-2507 S1: 100.0 [100.0, 100.0] threshold 50.0 floor 30.0 retained
- 4b-2507 S2: 98.5 [96.5, 100.0] threshold 50.0 floor 30.0 retained
- 4b-2507 S3: 46.0 [41.0, 51.0] threshold 50.0 floor 30.0 not retained
- 4b-2507 S4: 46.5 [42.5, 50.0] threshold 45.0 floor 30.0 retained
- 4b-2507 BABILong: 59.4 [55.6, 63.2] threshold 32.4 floor 32.4 retained
- 4b-2507 BABILong-ext: 66.6 [63.0, 70.2] threshold 50.0 floor 73.3 retained
- 4b-2507 CR1: 98.0 [95.0, 100.0] threshold 50.0 floor 30.0 retained
- 4b-2507 CR2: 2.0 [0.0, 5.0] threshold 50.0 floor 30.0 not retained
- 4b-2507 CR3: 4.0 [1.0, 8.0] threshold 50.0 floor 30.0 not retained
- 4b-2507 CR4: 4.0 [1.0, 8.0] threshold 18.2 floor 30.0 not retained

## Native curves (retained core families)
- 8b-q8 S2: 8k 99.0 [97.5, 100.0]; 16k 97.0 [94.5, 99.0] ratio 0.980; 32k 94.5 [91.5, 97.5] ratio 0.955
- 8b-q8 BABILong: 8k 61.2 [57.2, 65.2]; 16k 58.4 [54.4, 62.4] ratio 0.954; 32k 54.7 [50.5, 58.9] ratio 0.894
- 8b-q8 CR1: 8k 95.0 [90.0, 99.0]; 16k 85.0 [78.0, 92.0] ratio 0.895; 32k 77.0 [69.0, 85.0] ratio 0.811
- 4b-2507 S2: 8k 98.5 [96.5, 100.0]; 16k 97.5 [95.0, 99.5] ratio 0.990; 32k 97.0 [94.5, 99.0] ratio 0.985
- 4b-2507 BABILong: 8k 59.4 [55.6, 63.2]; 16k 56.4 [52.4, 60.4] ratio 0.949; 32k 53.3 [49.2, 57.3] ratio 0.897
- 4b-2507 CR1: 8k 98.0 [95.0, 100.0]; 16k 96.0 [92.0, 99.0] ratio 0.980; 32k 91.0 [85.0, 96.0] ratio 0.929

## Evidence-only ceilings (8b-q8, tight oracle at 128k)
- synth:S2_multikey: oracle 100.0 [100.0, 100.0] native 8K 98.0 [95.0, 100.0] prompt 462 (max 499)
- synth:S2_multivalue: oracle 100.0 [100.0, 100.0] native 8K 100.0 [100.0, 100.0] prompt 1630 (max 1728)
- babilong:qa1: oracle 90.0 [84.0, 95.0] native 8K 86.0 [79.0, 92.0] prompt 2406 (max 4205)
- babilong:qa2: oracle 47.0 [37.0, 57.0] native 8K 54.0 [44.0, 64.0] prompt 6245 (max 12655)
- babilong:qa3: oracle 29.0 [20.0, 38.0] native 8K 29.0 [20.0, 38.0] prompt 17299 (max 29325)
- babilong:qa4: oracle 63.0 [53.0, 72.0] native 8K 57.0 [47.0, 67.0] prompt 936 (max 993)
- babilong:qa5: oracle 79.0 [71.0, 87.0] native 8K 80.0 [72.0, 87.0] prompt 7081 (max 19354)
- code:CR1: oracle 95.0 [90.0, 99.0] native 8K 95.0 [90.0, 99.0] prompt 507 (max 777)
- code:CR2: oracle 10.0 [5.0, 16.0] native 8K 4.0 [1.0, 8.0] prompt 1204 (max 1787)
- code:CR3: oracle 17.0 [10.0, 24.0] native 8K 2.0 [0.0, 5.0] prompt 1440 (max 2740)
- code:CR4: oracle 5.0 [1.0, 10.0] native 8K 9.0 [4.0, 15.0] prompt 4567 (max 7543)
- family S2: oracle 100.0 [100.0, 100.0] native 8K 99.0 [97.5, 100.0]
- family BABILong: oracle 61.6 [57.8, 65.4] native 8K 61.2 [57.2, 65.2]
- family CR1: oracle 95.0 [90.0, 99.0] native 8K 95.0 [90.0, 99.0]
- family CR2: oracle 10.0 [5.0, 16.0] native 8K 4.0 [1.0, 8.0]
- family CR3: oracle 17.0 [10.0, 24.0] native 8K 2.0 [0.0, 5.0]
- family CR4: oracle 5.0 [1.0, 10.0] native 8K 9.0 [4.0, 15.0]

## Context check: {'tasks': {'synth:S2_multikey': {'n': 20, 'identical': 1.0, 'acc_long': 1.0, 'acc_short': 1.0}, 'babilong:qa1': {'n': 20, 'identical': 1.0, 'acc_long': 0.85, 'acc_short': 0.85}}, 'n': 40, 'identical': 1.0, 'diff': 0.0}

## Budget flags (> 10% of answers at the budget)
- {'stage': 'floors', 'reader': '8b-q8', 'method': 'n0-8b-q8-c16k', 'task': 'code:CR3', 'length': '8k', 'at_budget': 0.36}
- {'stage': 'floors', 'reader': '4b', 'method': 'n0-4b-c16k', 'task': 'synth:S3_h4', 'length': '8k', 'at_budget': 0.15}
- {'stage': 'floors', 'reader': '4b', 'method': 'n0-4b-c16k', 'task': 'code:CR3', 'length': '8k', 'at_budget': 0.27}
- {'stage': 'floors', 'reader': '4b-2507', 'method': 'n0-4b-2507-c16k', 'task': 'synth:S3_h3', 'length': '8k', 'at_budget': 0.17}
- {'stage': 'floors', 'reader': '4b-2507', 'method': 'n0-4b-2507-c16k', 'task': 'synth:S3_h4', 'length': '8k', 'at_budget': 0.22}
- {'stage': 'floors', 'reader': '4b-2507', 'method': 'n0-4b-2507-c16k', 'task': 'code:CR2', 'length': '8k', 'at_budget': 0.3}
- {'stage': 'floors', 'reader': '4b-2507', 'method': 'n0-4b-2507-c16k', 'task': 'code:CR3', 'length': '8k', 'at_budget': 0.38}
- {'stage': 'curves', 'reader': '4b-2507', 'method': 'n0-4b-2507-c32k', 'task': 'babilong:qa2', 'length': '32k', 'at_budget': 0.16161616161616163}
- {'stage': 'validity', 'reader': '8b-q8', 'method': 'nc-8b-q8-c16k', 'task': 'code:CR3', 'length': '128k', 'at_budget': 0.27}

## Typical errors on the CR tasks
- 8b-q8/native/8k code:CR1 (n 100): {'correct': 95, "the repository's original default": 4, 'another integer': 1}; top [('False', 2), ('55961', 2), ('502006', 1)]
- 8b-q8/native/8k code:CR2 (n 100): {"the asked function's own step constant": 48, 'the last constant (no step added)': 25, 'another integer': 16, 'another integer within 100': 5, 'correct': 4, 'the last constant plus some of the steps': 2}; top [('97', 3), ('52', 3), ('44', 3)]
- 8b-q8/native/8k code:CR3 (n 100): {'some callers plus other names': 64, 'none of the callers': 22, 'all callers plus other names': 11, 'correct': 2, 'some callers missing': 1} recall 0.44 precision 0.22; top [('async_step_user, async_step_reauth_confi', 1), ('replace_with_bnb_linear, adapt_fourovers', 1), ('get_hitl_detail_content_detail, EcrHook.', 1)]
- 8b-q8/native/8k code:CR4 (n 100): {'overcount by 2 or more': 34, 'undercount by 2 or more': 31, 'off by one': 26, 'correct': 9}; top [('14', 53), ('5', 31), ('4', 7)]
- 4b/native/8k code:CR1 (n 100): {'correct': 98, "the repository's original default": 2}; top [('55961', 2), ('3', 2), ('502006', 1)]
- 4b/native/8k code:CR2 (n 100): {"the asked function's own step constant": 46, 'correct': 17, 'another integer': 17, 'the last constant (no step added)': 11, 'the last constant plus some of the steps': 7, 'another integer within 100': 1, "a deeper function's step constant": 1}; top [('52', 2), ('76', 2), ('31', 2)]
- 4b/native/8k code:CR3 (n 100): {'some callers plus other names': 59, 'none of the callers': 32, 'all callers plus other names': 5, 'some callers missing': 3, 'correct': 1} recall 0.33 precision 0.18; top [('async_step_user, async_step_otp, async_s', 1), ('replace_with_bnb_linear, dequantize_and_', 1), ('track_daskeaxdrior_shurtdrun, get_hitl_d', 1)]
- 4b/native/8k code:CR4 (n 100): {'undercount by 2 or more': 100}; top [('3', 66), ('4', 18), ('2', 7)]
- 4b-2507/native/8k code:CR1 (n 100): {'correct': 98, 'no integer': 1, "the repository's original default": 1}; top [('55961', 2), ('502006', 1), ('1511507', 1)]
- 4b-2507/native/8k code:CR2 (n 100): {"the asked function's own step constant": 78, 'another integer': 10, 'the last constant (no step added)': 7, 'no integer': 3, 'correct': 2}; top [('To determine what integer the function `', 7), ('44', 3), ('65', 3)]
- 4b-2507/native/8k code:CR3 (n 100): {'some callers plus other names': 58, 'none of the callers': 22, 'all callers plus other names': 10, 'some callers missing': 6, 'correct': 4} recall 0.45 precision 0.35; top [('The function `track_jiotrus_plaustwion` ', 1), ('replace_with_bnb_linear, dequantize_and_', 1), ('get_hitl_detail_content_detail, EcrHook,', 1)]
- 4b-2507/native/8k code:CR4 (n 100): {'undercount by 2 or more': 86, 'off by one': 7, 'correct': 4, 'overcount by 2 or more': 3}; top [('3', 63), ('12', 19), ('4', 11)]
- 8b-q8/oracle/128k code:CR1 (n 100): {'correct': 95, "the repository's original default": 4, 'another integer': 1}; top [('False', 2), ('1109630', 1), ('8818426', 1)]
- 8b-q8/oracle/128k code:CR2 (n 100): {"the asked function's own step constant": 41, 'another integer': 30, 'the last constant (no step added)': 13, 'correct': 10, 'another integer within 100': 3, 'the last constant plus some of the steps': 1, 'no integer': 1, "a later function's value (first steps not added)": 1}; top [('85', 3), ('71', 2), ('38', 2)]
- 8b-q8/oracle/128k code:CR3 (n 100): {'some callers plus other names': 49, 'all callers plus other names': 18, 'correct': 17, 'some callers missing': 15, 'none of the callers': 1} recall 0.73 precision 0.69; top [('ignore_missing_translations,rest_api_fai', 1), ('convert_rope_params_to_dict, _validate_m', 1), ('test_create_cluster_cleanup_failure_does', 1)]
- 8b-q8/oracle/128k code:CR4 (n 100): {'undercount by 2 or more': 59, 'off by one': 24, 'overcount by 2 or more': 12, 'correct': 5}; top [('5', 34), ('14', 33), ('4', 21)]

## Throughput (rule 5.5.4, from the rows)
- n0-8b-q8-c16k: 4205 tok/s over 3300 rows (median prompt 8235); D0 reader_8b at 8192: 4290; ratio 1.02
- pt-8b-q8-c16k: 4186 tok/s over 400 rows (median prompt 8392); D0 reader_8b at 8192: 4290; ratio 1.02
- pt-code-8b-q8-c16k: 4192 tok/s over 100 rows (median prompt 8063); D0 reader_8b at 8192: 4290; ratio 1.02
- n0-8b-bf16-c16k: 3313 tok/s over 1100 rows (median prompt 8235); D0 reader_8b at 8192: 4290; ratio 1.30
- pt-8b-bf16-c16k: 3287 tok/s over 400 rows (median prompt 8392); D0 reader_8b at 8192: 4290; ratio 1.31
- pt-code-8b-bf16-c16k: 3305 tok/s over 100 rows (median prompt 8063); D0 reader_8b at 8192: 4290; ratio 1.30
- n0-8b-q6k-c16k: 3782 tok/s over 1100 rows (median prompt 8235); D0 reader_8b at 8192: 4290; ratio 1.13
- n0-8b-q4km-c16k: 4082 tok/s over 1100 rows (median prompt 8235); D0 reader_8b at 8192: 4290; ratio 1.05
- n0-8b-udq4kxl-c16k: 4071 tok/s over 1100 rows (median prompt 8235); D0 reader_8b at 8192: 4290; ratio 1.05
- n0-8b-iq4xs-c16k: 4396 tok/s over 1100 rows (median prompt 8235); D0 reader_8b at 8192: 4290; ratio 0.98
- n0-4b-c16k: 6522 tok/s over 2200 rows (median prompt 8234); D0 reader_4b at 8192: 6640; ratio 1.02
- n0-4b-2507-c16k: 6517 tok/s over 2200 rows (median prompt 8230); D0 reader_4b_2507 at 8192: 6766; ratio 1.04
- n0-8b-q8-c32k: 3620 tok/s over 1637 rows (median prompt 16436); D0 reader_8b at 8192: 4290; ratio 1.19
- n0-4b-2507-c32k: 5229 tok/s over 1597 rows (median prompt 16650); D0 reader_4b_2507 at 8192: 6766; ratio 1.29
- m3t-code-8b-q8-c32k: 4383 tok/s over 60 rows (median prompt 5684); D0 reader_8b at 8192: 4290; ratio 0.98
- m3t-8b-q8-c32k: 4107 tok/s over 250 rows (median prompt 9367); D0 reader_8b at 8192: 4290; ratio 1.04

Commits of the rows used: ['589d9c3d47ec1c082e94de6e140730a5afd0e5ff', '59b1fa65e29748bc45c0a67bcd6034edae867403', 'b4938badc84c7b94bb4a056f74c551f1e78265c1']; dirty rows: False
Cells not used (requirement not met): [{'stage': 'curves', 'reader': '8b-q8', 'task': 'code:CR2', 'length': '16k', 'pilot_rows': 5}, {'stage': 'curves', 'reader': '8b-q8', 'task': 'synth:S3_h3', 'length': '16k', 'pilot_rows': 0}, {'stage': 'curves', 'reader': '8b-q8', 'task': 'code:CR2', 'length': '32k', 'pilot_rows': 5}, {'stage': 'curves', 'reader': '8b-q8', 'task': 'synth:S3_h3', 'length': '32k', 'pilot_rows': 0}, {'stage': 'curves', 'reader': '4b-2507', 'task': 'code:CR2', 'length': '16k', 'pilot_rows': 5}, {'stage': 'curves', 'reader': '4b-2507', 'task': 'synth:S3_h3', 'length': '16k', 'pilot_rows': 0}, {'stage': 'curves', 'reader': '4b-2507', 'task': 'code:CR2', 'length': '32k', 'pilot_rows': 5}, {'stage': 'curves', 'reader': '4b-2507', 'task': 'synth:S3_h3', 'length': '32k', 'pilot_rows': 0}, {'stage': 'validity', 'reader': '8b-q8', 'task': 'synth:S3_h3', 'length': '128k', 'pilot_rows': 0}]
