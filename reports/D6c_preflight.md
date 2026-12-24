# E30 preflight and pilot handover

H16 remains untested. No benchmark answer was requested. The [freeze](../results/E30_native/freeze.json) binds D-089, via the frozen implementation and configuration, to the [manifest](../results/E30_native/manifest.json) and [page records](../results/E30_native/pages.json). The code revision for the probe was 56ac4ab.

The 720 paired questions cover 640 sources. The two code tasks share documents. All 400 BABILong IDs appeared in [E20](../results/E20_grid/runs.jsonl), which used all 100 ordered IDs in each relevant cell. The generated inputs including reserve span 62672 to 65531 and 126017 to 131067 positions. BABILong spans 56927 to 63987 and 109967 to 126667 on its own grid. Of 203 rejected candidates, 186 failed capacity, 16 normalization and one contained a control token. Each task and length has 20 native-first and 20 paged-first pairs. The five-pair pilot splits order 2 to 3 or 3 to 2 in each cell.

The [disjoint probe](../results/E30_native/probes.jsonl) evaluated 64040 native and 16419 paged positions from empty caches, including instructions and template. Both identical repeats reused all but one position and matched output hashes. This checks transport only. [Startup](../results/E30_native/loads.jsonl) took 92.625 seconds. The [ledger](../results/E30_native/clock.json) charged 131.813 seconds through the probe.

The [planning estimate](../results/E30_native/pilot_estimate.json) uses [E28](../results/E28_readiness/runs.jsonl) capacity and decoding measurements and [E29](../results/E29_transfer/runs.jsonl) indexing costs. Allow roughly 1.5 to 3 hours for 180 cold answers and their repeats. These are scenarios, not confidence limits. Reconcile attempts and project remaining cost from the pilot before any full run.
