# D8 · Demand paging

Stopped on train. H14-R was not tested on held-out data.

E25 uses Qwen3-8B Q8_0, f16 KV, greedy decoding and no prompt cache. P-T uses 512-token pages and a 16,384-token budget. P-D begins with identical pages. Each valid search re-ranks units by hybrid retrieval and adds up to 8,192 tokens in source order, subject to reader capacity. After two searches the reader must answer. Other replies are scored as given.

## Training decision

D-077 fixes ten cases each from qa2 at 128K, qa3 at 64K and CR2 a2 at 128K on train. The first five per cell are included pilots. Selection maximizes accuracy, breaking ties by valid fraction and then configuration order. Zero attempts counts as zero validity.

**direct** — If the excerpts lack information needed to answer, reply with a single line LOOKUP: <words to search for> replacing the placeholder with your search terms. Otherwise answer as requested.

Valid searches 0/7 (0.0%). Paired change +3.33 points.

**bridge** — Check each link needed to answer. If a link is missing, search for the specific missing name, object or function. Output only LOOKUP: followed by a space and the search words on one line. If the evidence is sufficient, answer as requested.

Valid searches 9/12 (75.0%). Paired change +0.00 points.

Selected **direct**. Both 50% valid attempts and +2 points are required to continue. The former token cap is retired under D-073. Only the pooled 128K gain of at least five points with positive paired 95% lower bound decides H14-R. The 256K panel is diagnostic.

## Why training stopped

A request must occupy the entire reply as a single LOOKUP: line. A reply containing the word LOOKUP with additional explanation counts as an attempt and is scored as an answer.

**direct** gained 1 correct answers (babilong:qa3) and lost 0 (none). Searches ran on 0 of 30 questions. Of 7 malformed attempts, 7 embedded a request in a longer response. Mean prompt ratio to P-T was 1.002×. The observed change cannot be attributed to newly retrieved pages.

**bridge** gained 2 correct answers (babilong:qa2, code:CR2@a2) and lost 2 (babilong:qa2, babilong:qa3). Searches ran on 5 of 30 questions. Of 3 malformed attempts, 3 embedded a request in a longer response. Mean prompt ratio to P-T was 1.511×. This comparison includes both the instruction and the additional pages.

These are tuning results on a small shared panel. They do not estimate held-out performance. Pilot and remaining rows share identical inference code. Only the report generator and tests changed between the two commits.

## Per question

Logical tokens count repeated prefixes. Seconds sum preparation and execution per question. Preparation may overlap other questions. Index caches can warm across arms, so these are descriptive service costs. No wall-clock speedup is inferred.

| Panel and arm | N | Accuracy | Lookups | Prompt | Output | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| train babilong:qa2 128k pt | 10 | 40.0% | 0.00 | 16639.0 | 7.1 | 9.519 |
| train pooled pt | 30 | 30.0% | 0.00 | 16556.6 | 155.9 | 9.023 |
| train babilong:qa3 64k pt | 10 | 20.0% | 0.00 | 16764.3 | 10.0 | 5.338 |
| train code:CR2@a2 128k pt | 10 | 30.0% | 0.00 | 16266.6 | 450.6 | 12.213 |
| train babilong:qa2 128k direct | 10 | 40.0% | 0.00 | 16675.0 | 7.1 | 5.555 |
| train pooled direct | 30 | 33.3% | 0.00 | 16592.6 | 71.4 | 6.420 |
| train babilong:qa3 64k direct | 10 | 30.0% | 0.00 | 16800.3 | 10.0 | 5.350 |
| train code:CR2@a2 128k direct | 10 | 30.0% | 0.00 | 16302.6 | 197.0 | 8.355 |
| train babilong:qa2 128k bridge | 10 | 40.0% | 0.30 | 24919.5 | 8.7 | 8.484 |
| train pooled bridge | 30 | 30.0% | 0.30 | 25011.2 | 115.8 | 10.043 |
| train babilong:qa3 64k bridge | 10 | 10.0% | 0.20 | 22517.9 | 11.2 | 7.321 |
| train code:CR2@a2 128k bridge | 10 | 40.0% | 0.40 | 27596.1 | 327.6 | 14.325 |

## Totals by turn

Seconds include selection and generation. Initial preparation is counted separately above. Every reply, search, page list, prompt hash and generation timing is in results/E25_demand/runs.jsonl under selection.turns. Only the terminal reply is scored.

| Panel and arm | Turn | N | Attempts | Valid | Prompt | Output | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| train babilong:qa2 128k pt | 1 | 10 | 0 | 0 | 166390 | 71 | 88.284 |
| train babilong:qa3 64k pt | 1 | 10 | 0 | 0 | 167643 | 100 | 50.004 |
| train code:CR2@a2 128k pt | 1 | 10 | 0 | 0 | 162666 | 4506 | 114.594 |
| train babilong:qa2 128k direct | 1 | 10 | 0 | 0 | 166750 | 71 | 48.923 |
| train babilong:qa3 64k direct | 1 | 10 | 0 | 0 | 168003 | 100 | 50.240 |
| train code:CR2@a2 128k direct | 1 | 10 | 7 | 0 | 163026 | 1970 | 76.393 |
| train babilong:qa2 128k bridge | 1 | 10 | 2 | 2 | 166900 | 67 | 49.282 |
| train babilong:qa2 128k bridge | 2 | 2 | 1 | 1 | 49620 | 11 | 16.718 |
| train babilong:qa2 128k bridge | 3 | 1 | 0 | 0 | 32675 | 9 | 12.059 |
| train babilong:qa3 64k bridge | 1 | 10 | 1 | 1 | 168153 | 96 | 50.102 |
| train babilong:qa3 64k bridge | 2 | 1 | 1 | 1 | 24692 | 6 | 8.146 |
| train babilong:qa3 64k bridge | 3 | 1 | 0 | 0 | 32334 | 10 | 11.693 |
| train code:CR2@a2 128k bridge | 1 | 10 | 5 | 2 | 163176 | 2772 | 88.182 |
| train code:CR2@a2 128k bridge | 2 | 2 | 2 | 2 | 49311 | 42 | 16.931 |
| train code:CR2@a2 128k bridge | 3 | 2 | 0 | 0 | 63474 | 462 | 30.825 |
