# D2 summary (code suite)

## Repositories

| Repository | Tag | Commit | License | Python share | .py files | Usable | Usable tokens | Archive MiB | Split |
|---|---|---|---|---|---|---|---|---|---|
| home-assistant/core | 2026.11.3 | 92da9f154079 | Apache-2.0 | 1.00 | 20,292 | 18,525 | 27,764,722 | 49.1 | test |
| huggingface/transformers | v5.25.0 | 100a003cfc88 | Apache-2.0 | 1.00 | 4,903 | 4,903 | 18,246,976 | 24.7 | test |
| apache/airflow | 3.4.0 | 619a787ac81e | Apache-2.0 | 0.87 | 7,622 | 7,622 | 14,746,514 | 87.6 | test |
| sympy/sympy | 1.14.0 | fe935ceb3038 | BSD-3-Clause | 0.99 | 1,572 | 1,572 | 8,451,582 | 8.5 | test |
| saltstack/salt | v3008.5 | d4054cdd2ebb | Apache-2.0 | 0.97 | 3,037 | 3,033 | 8,187,092 | 18.2 | test |
| pandas-dev/pandas | v3.1.2 | c00460c6f860 | BSD-3-Clause | 0.91 | 1,441 | 1,441 | 6,573,540 | 6.1 | test |
| scipy/scipy | v1.18.1 | e4e854eaa8f1 | BSD-3-Clause | 0.65 | 1,113 | 1,109 | 6,551,896 | 25.3 | test |
| sqlalchemy/sqlalchemy | rel_2_1_9 | 41415001f434 | MIT | 1.00 | 679 | 677 | 4,734,312 | 5.9 | test |
| django/django | 6.1.3 | f16e25dcb9fe | BSD-3-Clause | 0.97 | 2,923 | 2,917 | 4,174,148 | 16.0 | test |
| scikit-learn/scikit-learn | 1.9.1 | 866c0f51e756 | BSD-3-Clause | 0.92 | 962 | 962 | 3,798,993 | 8.3 | test |
| astropy/astropy | v8.0.3 | b31ef844b284 | BSD-3-Clause | 0.69 | 997 | 997 | 3,786,112 | 7.8 | test |
| matplotlib/matplotlib | v3.11.2 | d3ca9172e392 | other | 0.94 | 911 | 911 | 2,761,511 | 34.0 | left out: license other (GitHub: None) |
| networkx/networkx | networkx-3.7 | 49ca2290b80c | BSD-3-Clause | 1.00 | 693 | 693 | 1,901,302 | 3.1 | train |
| pydata/xarray | v2026.09.0 | 2f3339b20e6e | Apache-2.0 | 1.00 | 241 | 241 | 1,793,516 | 3.2 | train |
| dask/dask | 2026.11.0 | d360736af103 | BSD-3-Clause | 1.00 | 367 | 367 | 1,603,437 | 11.4 | train |
| sphinx-doc/sphinx | v9.2.0 | 7b2c103eaa4c | BSD-2-Clause | 0.73 | 775 | 746 | 1,036,010 | 9.4 | left out: 1,036,010 usable tokens < 1,050,000 |

## Documents

| Split, length | N | Target | Min | Median | Max | Files (median) | Attempts (median / max) | MiB |
|---|---|---|---|---|---|---|---|---|
| test|8k | 100 | 8,192 | 8,113 | 8,153 | 8,189 | 10 | 18.5 / 283 | 4.4 |
| test|16k | 100 | 16,384 | 16,224 | 16,299 | 16,357 | 16 | 7 / 77 | 7.8 |
| test|32k | 100 | 32,768 | 32,441 | 32,453 | 32,463 | 26 | 4 / 50 | 14.5 |
| test|64k | 100 | 65,536 | 64,913 | 65,157 | 65,491 | 31 | 2 / 24 | 28.0 |
| test|128k | 100 | 131,072 | 129,762 | 130,349 | 130,727 | 50 | 1 / 7 | 54.6 |
| test|256k | 300 | 262,144 | 259,524 | 260,610 | 261,540 | 113 | 1 / 6 | 321.8 |
| test|512k | 50 | 524,288 | 519,050 | 521,025 | 522,962 | 184 | 1 / 2 | 107.4 |
| test|1M | 50 | 1,048,576 | 1,038,691 | 1,042,574 | 1,045,938 | 405 | 1 / 3 | 212.5 |
| train|8k | 50 | 8,192 | 8,111 | 8,144 | 8,188 | 9 | 16.5 / 155 | 2.1 |
| train|32k | 50 | 32,768 | 32,441 | 32,450 | 32,468 | 20 | 7 / 416 | 6.8 |
| train|128k | 50 | 131,072 | 129,845 | 130,392 | 130,721 | 48 | 1 / 6 | 25.0 |
| train|256k | 30 | 262,144 | 259,807 | 260,804 | 261,460 | 82 | 1 / 3 | 29.4 |
| train|1M | 20 | 1,048,576 | 1,040,007 | 1,043,104 | 1,045,837 | 252 | 1 / 2 | 77.7 |

Length below the target, in 0.1% bins (test and train):

| Split, length | 0.0-0.1% | 0.1-0.2% | 0.2-0.3% | 0.3-0.4% | 0.4-0.5% | 0.5-0.6% | 0.6-0.7% | 0.7-0.8% | 0.8-0.9% | 0.9-1.0% |
|---|---|---|---|---|---|---|---|---|---|---|
| test|8k | 3 | 1 | 15 | 22 | 16 | 13 | 15 | 7 | 6 | 2 |
| test|16k | 0 | 1 | 11 | 19 | 14 | 22 | 15 | 11 | 5 | 2 |
| test|32k | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 |
| test|64k | 1 | 0 | 9 | 9 | 16 | 19 | 23 | 12 | 6 | 5 |
| test|128k | 0 | 0 | 5 | 17 | 16 | 18 | 19 | 22 | 1 | 2 |
| test|256k | 0 | 0 | 25 | 39 | 50 | 46 | 69 | 44 | 13 | 14 |
| test|512k | 0 | 0 | 4 | 4 | 7 | 8 | 14 | 9 | 0 | 4 |
| test|1M | 0 | 0 | 4 | 9 | 6 | 10 | 14 | 6 | 0 | 1 |
| train|8k | 1 | 0 | 0 | 8 | 8 | 9 | 3 | 6 | 9 | 6 |
| train|32k | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 50 |
| train|128k | 0 | 0 | 2 | 10 | 11 | 13 | 6 | 6 | 1 | 1 |
| train|256k | 0 | 0 | 3 | 2 | 9 | 9 | 4 | 2 | 1 | 0 |
| train|1M | 0 | 0 | 4 | 3 | 2 | 8 | 2 | 0 | 1 | 0 |

## Evidence depth deciles (test documents)

| Task | Items | D0 | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | Designated item in decile index mod 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CR1 (every item) | 900 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 900 |
| CR1 (designated) | 900 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | |
| CR2 (every item) | 2630 | 370 | 272 | 255 | 251 | 221 | 239 | 233 | 229 | 262 | 298 | 900 |
| CR2 (designated) | 900 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | |
| CR3 (every item) | 2720 | 290 | 256 | 236 | 262 | 274 | 270 | 258 | 281 | 293 | 300 | 900 |
| CR3 (designated) | 900 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | |
| CR4 (every item) | 8989 | 937 | 935 | 881 | 830 | 906 | 883 | 876 | 973 | 909 | 859 | 0 |

k (CR2, CR3) and n (CR4) over test documents: CR1: {1: 900}; CR2: {2: 340, 3: 290, 4: 270}; CR3: {2: 270, 3: 340, 4: 290}; CR4: {5: 97, 6: 79, 7: 67, 8: 79, 9: 93, 10: 70, 11: 81, 12: 80, 13: 96, 14: 77, 15: 81}

## External code tasks (Qwen3 tokens)

| Task | Items | Context min / median / max | Prompt min / median / max | Fit 32K with answer |
|---|---|---|---|---|
| LongCodeQA 32K | 113 (27 repositories) | 2,821 / 22,693 / 32,550 | 2,961 / 22,819 / 32,704 | 113 |
| LongCodeQA 64K | 76 (16 repositories) | 31,248 / 49,439 / 76,606 | 31,343 / 49,608 / 76,715 | 5 |
| LongCodeQA 128K | 92 (20 repositories) | 70,731 / 90,258 / 133,260 | 70,933 / 90,405 / 133,405 | 0 |
| LongCodeQA 256K | 65 (15 repositories) | 134,879 / 170,601 / 244,380 | 134,985 / 170,740 / 244,548 | 0 |
| LongCodeQA 512K | 47 (11 repositories) | 259,654 / 359,405 / 562,331 | 259,771 / 359,578 / 562,534 | 0 |
| LongCodeQA 1M | 50 (9 repositories) | 552,070 / 875,184 / 973,895 | 552,191 / 875,365 / 974,063 | 0 |
| InfiniteBench code_debug | 394 | 75,371 / 110,971 / 202,537 | 75,539 / 111,147 / 202,715 | 0 |
| InfiniteBench code_run | 400 | 84,728 / 95,570 / 98,279 | 84,805 / 95,646 / 98,354 | 0 |

Items per Qwen3 prompt-length bin:

| Task | <= 32K | 32K-64K | 64K-128K | 128K-256K | 256K-512K | 512K-1M | > 1M |
|---|---|---|---|---|---|---|---|
| LongCodeQA 32K | 113 | 0 | 0 | 0 | 0 | 0 | 0 |
| LongCodeQA 64K | 5 | 58 | 13 | 0 | 0 | 0 | 0 |
| LongCodeQA 128K | 0 | 0 | 91 | 1 | 0 | 0 | 0 |
| LongCodeQA 256K | 0 | 0 | 0 | 65 | 0 | 0 | 0 |
| LongCodeQA 512K | 0 | 0 | 0 | 1 | 43 | 3 | 0 |
| LongCodeQA 1M | 0 | 0 | 0 | 0 | 0 | 50 | 0 |
| InfiniteBench code_debug | 0 | 0 | 249 | 145 | 0 | 0 | 0 |
| InfiniteBench code_run | 0 | 0 | 400 | 0 | 0 | 0 | 0 |

32K documents: 400 questions; largest prompt plus answer budget 32,661 tokens; 0 above 32,768.

Cost model (pcm/cost.py): Qwen3-8B 8,190,735,360 parameters, embedder 595,776,512.

| Document | Dense | PCM, 1 question | PCM, 10 questions | Reader only |
|---|---|---|---|---|
| 128K | 7.21e+15 | 3.15e+14 (23x) | 1.74e+14 (41x) | 46x |
| 256K | 2.46e+16 | 4.71e+14 (52x) | 1.90e+14 (130x) | 155x |
| 1M | 3.41e+17 | 1.41e+15 (243x) | 2.83e+14 (1205x) | 2155x |

Sizes on disk: archives 0.31 GiB, documents 0.87 GiB, order caches 14 MiB, LongCodeQA length cache 0.04 MiB.

Rebuild check: 46 of 46 documents rebuilt identically (commit 7bda071).
