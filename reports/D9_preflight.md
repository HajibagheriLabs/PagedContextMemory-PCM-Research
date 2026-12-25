# E26 · Replication plan for the 8B reader

D-090 freezes the test order and endpoints before inference. The [configuration](../configs/d9_seeds.yaml) gives the cell sizes. The [manifest](../results/E26_seeds/plan.json) fixes the first five examples per cell, all dense inputs, answer reserves and method hashes. The [runner](../scripts/run_d9.py) verifies source hashes and rejects a changed pilot prefix when extending the plan.

Each seed contributes 24 non-dense cells per length across S1, both S2 variants and three code tasks. P-T and P-A use 512-token pages. P-T has a 16,384-token budget and P-A uses the same ceiling with threshold −4. M0 and the tight oracle complete the comparison. Each cell has 100 questions at 128K and 300 at 256K. M1 adds five 128K cells per seed at 30 questions each, omitting S1. The 530 pilot answers count toward the 19,500 planned answers. Keep seed-specific results and the original D5 panel separate.

For M1 the three code questions share the document prefix in CR1, CR2@a2, CR3 order. Only the first measures cold prefill. The synthetic questions use independent prefills. An interruption within a code document may invalidate a warm timing. Inspect the journal before retrying and retain all attempts.

## Measured input sizes and projected cost

The manifest covers 300 dense questions across both seeds. With output reserved, S2 key and value reach 130,955 and 131,022 positions respectively. Both use 131,072 positions at 4.0×. Code reaches 131,863 and uses 132,096 at 4.1×. **The code setting exceeds the vendor 4.0× range.** Report it separately from within-range measurements.

The [timing references](../results/E26_seeds/planning.json) give 1.84 hours for the pilot and 41.23 hours including the pilot for all cells, before loading, input generation and other overhead. These estimates multiply mean seed-zero row seconds by planned counts across both seeds. The runner reads E18, E18w, E19, E20 and E21. Where CR3 lacks matching timings it uses the slowest available code task for that method and length. The reference and sample count accompany every estimate.

Run only the pilot first. Audit counts, failures, cold throughput, prefix reuse, peak memory and elapsed time before deciding on the full run. Replace the preliminary projection with pilot measurements and obtain approval before proceeding.
