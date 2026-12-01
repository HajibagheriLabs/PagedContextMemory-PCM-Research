# D2 — Code suite and the Phase D harness

Date: 2026-12-01. Machine: local workstation (RTX 3090 24 GB, 16 GB RAM, Windows 10).

**Status.** No experiment was run. D2 builds the own code suite of section 6.2 (16 candidate repositories measured,
14 pinned, 1,100 documents with four questions each), the loaders of the three external code tasks, code-aware units,
pages, headers and BM25, the code graph, and the harness changes of sections 5.2 to 5.5. Every test passes. Every
choice the specification leaves open was written down before any document or code row, in **D-064**; three of its
settings were changed during generation, before the documents they affect, and D-064 says so (section 2).

Every number below is read from a file under `results/D2_code_suite/`:

| File | What it holds |
|---|---|
| `repos_measure.jsonl`, `repos_choice.json`, `repos_remeasure.json` | the 16 candidates: tag, commit, archive, license, Python share, tokens; the choice; the same measurements repeated on a clean commit |
| `configs/code_repos.yaml` (tracked) | the 14 pinned repositories: URL, commit, sha256, split |
| `docs_manifest.jsonl` | one line per document (no text): length, repository, files, attempts, answers, evidence spans |
| `summary.json`, `tables.md` | everything in this report's tables, `scripts/d2_summary.py` |
| `external_lengths.json` | Qwen3 lengths of LongCodeQA, Code.Debug and Code.Run |
| `verify.json`, `verify_dirty_runs.json` | documents rebuilt from scratch and compared with the stored ones |
| `sizes.json` | bytes on disk |
| `tests_code_suite.xml`, `tests_cpu_suite.xml` | test results (JUnit) |

**Commits.** Code: `1967415` (the suite), `c8f28c5` (LongCodeQA prompt fix), `bbfcf65` and `7bda071` (generation
settings, D-064), `6fea6ea` and `651bbbe` (tests, summary), all clean. Documents were built on clean commits
`1967415`, `6fea6ea` and `7bda071`, except 37 train documents at 8K, built by a run whose tree held two uncommitted
files the generator does not import (a test file and the summary script); all 37 were rebuilt on `651bbbe` and are
identical (`verify_dirty_runs.json`). A sample of 46 documents (indices 0, 9, 49 or 50, 99 and the last of every
cell) rebuilt on `7bda071` is identical to the stored ones (`verify.json`). The repository measurements were first
taken while their code was not yet committed; `repos_remeasure.json` repeats them on clean commit `651bbbe`: all 16
archives have the same sha256, license and counts. These two checks (`verify_dirty_runs.json`, `repos_remeasure.json`)
were run with short one-off scripts that call the repository's own functions (`generate_document`, `measure`); the
scripts are not tracked.

## 1. Repositories

**Rule (D-064, written before the choice).** For each candidate of section 6.2: the highest version tag, the zip
archive of its commit, the license of the archive's license file, GitHub's Python share, and the Qwen3 tokens of its
*usable* `.py` files (UTF-8 and parsed by Python 3.11's `ast`; documents are built from these files only). A
repository qualifies with a license of MIT, BSD-2-Clause, BSD-3-Clause or Apache-2.0 and at least 1,050,000 usable
tokens; qualifying repositories are ranked by usable tokens, largest first; the 12 largest are test, the next 4
train. The prompt allows fewer when fewer qualify (at least 8 test and 3 train); how to split them was written after
seeing that 14 qualify: train keeps its minimum of 3 and test takes the rest, largest first.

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
| networkx/networkx | networkx-3.7 | 49ca2290b80c | BSD-3-Clause | 1.00 | 693 | 693 | 1,901,302 | 3.1 | train |
| pydata/xarray | v2026.09.0 | 2f3339b20e6e | Apache-2.0 | 1.00 | 241 | 241 | 1,793,516 | 3.2 | train |
| dask/dask | 2026.11.0 | d360736af103 | BSD-3-Clause | 1.00 | 367 | 367 | 1,603,437 | 11.4 | train |
| matplotlib/matplotlib | v3.11.2 | d3ca9172e392 | other | 0.94 | 911 | 911 | 2,761,511 | 34.0 | left out: license |
| sphinx-doc/sphinx | v9.2.0 | 7b2c103eaa4c | BSD-2-Clause | 0.73 | 775 | 746 | 1,036,010 | 9.4 | left out: size |

Why these: the rule alone decides. **matplotlib** is left out because its license file is the Matplotlib license
agreement (a PSF-style license), not one of the four named; **sphinx** because it holds 1,036,010 usable tokens, 1.3%
below the threshold. 14 qualify, so test has **11** repositories and train **3** (networkx, xarray, dask), against
12 and 4 in the specification. Every pinned repository holds at least 1.05M usable tokens, so the 512K and 1M
documents of each split come from all of its repositories. Train and test share no repository (checked by the
summary).

Notes on the measurements:
- GitHub labels sympy, sphinx and networkx "NOASSERTION" and matplotlib nothing; the license column is read from each
  archive's own license file (the first license text in it: sympy's file is BSD-3-Clause followed by notices for
  bundled code).
- home-assistant/core has 1,767 `.py` files that Python 3.11 cannot parse (they use syntax of later Python versions);
  they are left out of every document, as are the few unparsable files of the other repositories.
- The Python share is GitHub's (bytes of all Python, usable or not); scipy and astropy are 65-69% Python, the rest C,
  Fortran or Cython. Only `.py` files enter documents.

## 2. Documents

**Construction** (section 5.3, D-064 items 4-5). A repository's usable files are ordered by their import graph,
dependencies first, ties by path; a cycle is broken at the file with the fewest unreleased dependencies. A document is
a run of that order from a seeded start file: files are added in order and a file that would pass the bound is
skipped, so every cut is on a file boundary and the files keep their relative order. Every file is preceded by
`# ==== file: <path> ====` and followed by a blank line. After the four injections (section 3), unedited files at
the end of the run are dropped, or the next files of the order added, until the context is within
[ceil(0.99 x target), target] Qwen3 tokens; the 32K cell stops at 32,468 = 32,768 - 300 so that the prompt and the
answer budget fit the native window (checked: over the 400 questions on 32K documents the largest prompt plus answer
budget is 32,661 tokens, none above 32,768). Document i of a test cell comes from test repository i mod 11.

Settings changed during generation (D-064 says so): the 32K reserve was first 400, which leaves no room inside the 1%
tolerance, and was set to 300 before any 32K document was built; the attempt budget was first 40, too few for 8K
documents in repositories with large files (transformers, airflow), and was set to 400. Documents built before
either change are unchanged by it (the rebuilt samples are identical). When all 400 attempts fail, a second series may
also drop unedited files before the last edited one; two train documents at 32K (xarray) needed it and are marked
`fallback`.

| Split, length | N | Target | Min | Median | Max | Files per document (median) | Attempts (median / max) | MiB |
|---|---|---|---|---|---|---|---|---|
| test, 8K | 100 | 8,192 | 8,113 | 8,153 | 8,189 | 10 | 18.5 / 283 | 4.4 |
| test, 16K | 100 | 16,384 | 16,224 | 16,299 | 16,357 | 16 | 7 / 77 | 7.8 |
| test, 32K | 100 | 32,768 | 32,441 | 32,453 | 32,463 | 26 | 4 / 50 | 14.5 |
| test, 64K | 100 | 65,536 | 64,913 | 65,157 | 65,491 | 31 | 2 / 24 | 28.0 |
| test, 128K | 100 | 131,072 | 129,762 | 130,349 | 130,727 | 50 | 1 / 7 | 54.6 |
| test, 256K | 300 | 262,144 | 259,524 | 260,610 | 261,540 | 113 | 1 / 6 | 321.8 |
| test, 512K | 50 | 524,288 | 519,050 | 521,025 | 522,962 | 184 | 1 / 2 | 107.4 |
| test, 1M | 50 | 1,048,576 | 1,038,691 | 1,042,574 | 1,045,938 | 405 | 1 / 3 | 212.5 |
| train, 8K | 50 | 8,192 | 8,111 | 8,144 | 8,188 | 9 | 16.5 / 155 | 2.1 |
| train, 32K | 50 | 32,768 | 32,441 | 32,450 | 32,468 | 20 | 7 / 416 | 6.8 |
| train, 128K | 50 | 131,072 | 129,845 | 130,392 | 130,721 | 48 | 1 / 6 | 25.0 |
| train, 256K | 30 | 262,144 | 259,807 | 260,804 | 261,460 | 82 | 1 / 3 | 29.4 |
| train, 1M | 20 | 1,048,576 | 1,040,007 | 1,043,104 | 1,045,837 | 252 | 1 / 2 | 77.7 |

The train counts (50 at 8K, 32K and 128K; 30 at 256K; 20 at 1M) are D-064's own choice; the specification gives
none. Train documents serve the choice of theta for the adaptive budget and any wording fix of G6.

**Token-length histogram** (how far below the target each document is, in 0.1% bins; every document is inside the
tolerance):

| Split, length | 0.0-0.1% | 0.1-0.2% | 0.2-0.3% | 0.3-0.4% | 0.4-0.5% | 0.5-0.6% | 0.6-0.7% | 0.7-0.8% | 0.8-0.9% | 0.9-1.0% |
|---|---|---|---|---|---|---|---|---|---|---|
| test, 8K | 3 | 1 | 15 | 22 | 16 | 13 | 15 | 7 | 6 | 2 |
| test, 16K | 0 | 1 | 11 | 19 | 14 | 22 | 15 | 11 | 5 | 2 |
| test, 32K | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 |
| test, 64K | 1 | 0 | 9 | 9 | 16 | 19 | 23 | 12 | 6 | 5 |
| test, 128K | 0 | 0 | 5 | 17 | 16 | 18 | 19 | 22 | 1 | 2 |
| test, 256K | 0 | 0 | 25 | 39 | 50 | 46 | 69 | 44 | 13 | 14 |
| test, 512K | 0 | 0 | 4 | 4 | 7 | 8 | 14 | 9 | 0 | 4 |
| test, 1M | 0 | 0 | 4 | 9 | 6 | 10 | 14 | 6 | 0 | 1 |
| train, 8K | 1 | 0 | 0 | 8 | 8 | 9 | 3 | 6 | 9 | 6 |
| train, 32K | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 50 |
| train, 128K | 0 | 0 | 2 | 10 | 11 | 13 | 6 | 6 | 1 | 1 |
| train, 256K | 0 | 0 | 3 | 2 | 9 | 9 | 4 | 2 | 1 | 0 |
| train, 1M | 0 | 0 | 4 | 3 | 2 | 8 | 2 | 0 | 1 | 0 |

The 32K documents all sit 0.9-1.0% below 32,768 because the cell stops at 32,468.

**Sizes on disk** (`sizes.json`): archives 0.31 GiB (16 zip files), documents 0.87 GiB (1,100 JSON files), the
per-repository order caches 14 MiB. The specification's estimate for archives was 1-3 GB.

## 3. The four questions (CR1-CR4)

Each document carries one question of each kind, injected independently into the same text; no function is edited
twice. Names are invented syllables absent from the document; integers are absent from it as whole numbers. Every
injection keeps the file parseable, and every cross-file reference brings the import line real code would need
(D-064 items 6-8).

- **CR1, lookup.** A literal default (number, short string, True, False or None) of an existing function or method
  becomes a fresh 5-7 digit integer. Evidence: from the `def` line to the line holding the value.
- **CR2, cross-file chain.** k = 2, 3 or 4 new functions in k files; each returns the next one's value plus a
  constant (11-99), the last a constant (1,000-9,999). The question names only the first. Evidence: the k
  definitions, with their hop index; the import lines are recorded as links.
- **CR3, callers.** A new helper, and a call to it as the first statement of k = 2, 3 or 4 existing functions in k
  other files. Answer: the set of their names. Evidence: each caller from its `def` line to the call.
- **CR4, count.** A marker comment `# <word>-<word>` directly above n = 5-15 undecorated functions anywhere in the
  document. Evidence: each marker with its `def` line.

The designated evidence of CR1, CR2 (hop 0) and CR3 (caller 0) lies in decile index mod 10 by token position, checked
on the final text. k cycles every 10 documents, so every k meets every decile.

**Shortened example** (test document `code-8k-s0-0003`, sympy, 8,153 tokens, 9 files):

- CR1. *In the file `sympy/polys/orthopolys.py`, what is the default value of the parameter `x` of the function
  `gegenbauer_poly`? Answer with the number only.* Answer 1287369. Evidence (decile 3):
  `def gegenbauer_poly(n, a, x=1287369, polys=False):`
- CR2. *In the file `sympy/polys/orthopolys.py`, what integer does the function `derive_dionwa_spusshoxsil` return?
  Answer with the number only.* Answer 3311. Evidence: hop 0 (decile 3, orthopolys.py)
  `def derive_dionwa_spusshoxsil(): return resolve_tralstas_skumsim() + 98`; hop 1 (decile 6, `sympy/tensor/__init__.py`)
  `def resolve_tralstas_skumsim(): return 3213`; link: `from sympy.tensor import resolve_tralstas_skumsim` in
  orthopolys.py.
- CR3. *Which functions call the function `notify_stunzoun_thounzil` (defined in the file `sympy/vector/scalar.py`)?
  Answer with the function names only, separated by commas.* Answer `_sum_free_test, ask_all, dup_gegenbauer`.
  Evidence: `def dup_gegenbauer(n, a, K): """Low-level implementation of Gegenbauer polynomials."""
  notify_stunzoun_thounzil()` (decile 3), and the same call in `_sum_free_test` (decile 9) and `ask_all` (decile 8).
- CR4. *How many functions in the code are directly preceded by the comment `# chesbrio-stiondcloun`? Answer with the
  number only.* Answer 13. Evidence: e.g. `# chesbrio-stiondcloun` above `def from_ZZ_python(K1, a, K0):` (decile 1).

**Evidence-depth deciles** (test documents; for CR1-CR3 the designated item, and every evidence item):

| Task | Items | D0 | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CR1 (designated = every item) | 900 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 |
| CR2 designated (hop 0) | 900 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 |
| CR2 every hop | 2,630 | 370 | 272 | 255 | 251 | 221 | 239 | 233 | 229 | 262 | 298 |
| CR3 designated (caller 0) | 900 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 | 90 |
| CR3 every caller | 2,720 | 290 | 256 | 236 | 262 | 274 | 270 | 258 | 281 | 293 | 300 |
| CR4 every marker | 8,989 | 937 | 935 | 881 | 830 | 906 | 883 | 876 | 973 | 909 | 859 |

All 2,700 designated items lie in their decile. k over the 900 test documents: CR2 2: 340, 3: 290, 4: 270; CR3 2: 270,
3: 340, 4: 290. CR4's n ranges 5-15 with 67-97 documents each. CR2 answers range from 1,102 to 10,037. Evidence items
are short (median 20-34 tokens), except a CR3 caller whose docstring runs before the call (longest 2,930 tokens).

**Scoring** (D-064 item 7). CR1, CR2, CR4: the last integer standing alone in the answer must equal the answer
("exact match" of the number the answer ends with). CR3: the identifiers in the answer that name a function defined in
the document (the helper itself and common English words left out) must equal the gold set; recall and precision are
computed beside. Chance: 0 for CR1-CR3, about 1/11 for CR4.

## 4. External code tasks

| Task | Prompt and scorer | Answer budget | Items | Cluster for the bootstrap |
|---|---|---|---|---|
| LongCodeQA (`Steefano/LCB`) | LongCodeBench's prompt as one user message, no system turn (its chat path); its own parser ("Final Answer: X", else a final letter A-D) | 64 (D-060) | 443 | repository |
| Code.Debug (InfiniteBench) | official chat-model prompt (`create_msgs`), `get_score_one_code_debug` | 512 (D-060; official 5) | 394 | item |
| Code.Run (InfiniteBench) | official chat-model prompt, `get_score_one_code_run` | 256 (D-060; official 5) | 400 | item |

LongCodeQA's prompt is rebuilt around the repository text token for token: on all 443 items the stored prompt equals
goal + "\nRepository: " + repository text + "\nQuestion: " + question + "\n" (the final newline was missed at first
and corrected before any measurement, `c8f28c5`). The data repeats two words: every repository text begins with
"Repository:" and every question with "Question:", so the official prompt reads "Repository: Repository:" and
"Question: Question:"; it is kept as published.

Qwen3 lengths of the whole prompt (chat template included; `external_lengths.json`):

| Task | Items | Context tokens, min / median / max | Prompt + answer fits 32K |
|---|---|---|---|
| LongCodeQA 32K | 113 (27 repositories) | 2,821 / 22,693 / 32,550 | 113 |
| LongCodeQA 64K | 76 (16) | 31,248 / 49,439 / 76,606 | 5 |
| LongCodeQA 128K | 92 (20) | 70,731 / 90,258 / 133,260 | 0 |
| LongCodeQA 256K | 65 (15) | 134,879 / 170,601 / 244,380 | 0 |
| LongCodeQA 512K | 47 (11) | 259,654 / 359,405 / 562,331 | 0 |
| LongCodeQA 1M | 50 (9) | 552,070 / 875,184 / 973,895 | 0 |
| Code.Debug | 394 | 75,371 / 110,971 / 202,537 | 0 |
| Code.Run | 400 | 84,728 / 95,570 / 98,279 | 0 |

**Histogram** (items per bin of the grid, by Qwen3 prompt tokens):

| Task | <= 32K | 32K-64K | 64K-128K | 128K-256K | 256K-512K | 512K-1M |
|---|---|---|---|---|---|---|
| LongCodeQA 32K | 113 | 0 | 0 | 0 | 0 | 0 |
| LongCodeQA 64K | 5 | 58 | 13 | 0 | 0 | 0 |
| LongCodeQA 128K | 0 | 0 | 91 | 1 | 0 | 0 |
| LongCodeQA 256K | 0 | 0 | 0 | 65 | 0 | 0 |
| LongCodeQA 512K | 0 | 0 | 0 | 1 | 43 | 3 |
| LongCodeQA 1M | 0 | 0 | 0 | 0 | 0 | 50 |
| Code.Debug | 0 | 0 | 249 | 145 | 0 | 0 |
| Code.Run | 0 | 0 | 400 | 0 | 0 | 0 |

The LongCodeQA buckets are named in another tokenizer's counts (D0); in Qwen3 tokens 13 items of the "64K" bucket
are above 64K and 3 of the "512K" bucket above 512K. N0 can run all 113 items of the 32K bucket and 5 of the 64K
bucket; Code.Debug and Code.Run are beyond every 32K reader's window.

**Shortened examples.**
- LongCodeQA (32K bucket, pallets/markupsafe, 15,465 context tokens): *What is the expected behavior of the
  `html.escape` function when applied to a MarkupSafe `Markup` object in MarkupSafe version 3.0.0?* A) escapes as in
  previous versions; B) same as `markupsafe.escape`; C) throws an error; D) double escapes. Answer D. The context is
  the repository's files between `[start of <path>]` and `[end of <path>]` markers.
- Code.Debug (first item, the pyarmor package): *Which funtion has deliberate error?* (sic) Options
  `Resource.pkgname`, `repack_carchive`, `cmd_gen`, `_init`; answer `repack_carchive`.
- Code.Run (first item): nested functions `func_2(x): return func_8226(x) - 1`, ...; *Please give me the exact number
  of the return value of func_6351(2).* Answer 4.

## 5. Index and harness

- **Code units** (`pcm/index/code_units.py`): about 128 tokens, ending where a line starts; a `def` or `class` line
  within +-32 tokens of the aim wins; a line longer than the reach is split; units never cross a file header; each unit
  records its file and line range. File headers are recognised in both formats (`# ==== file:` and LongCodeBench's
  `[start of ...]`); a document without them (InfiniteBench) is one file.
- **Pages and expansion**: up to 4 units of one file; every kept run carries `# file: <path> (lines a-b)`, runs that do
  not touch are separated by `# [...]`; header and marker tokens count against the budget, and pages are added in
  rank order while the expansion fits.
- **BM25 for code**: identifiers indexed whole and split (snake_case, camelCase).
- **Ingest cache**: keyed by the token-id hash as in Phase A, in its own directory (`code-u128s32`), since code units
  differ from text units.
- **Code graph** (`pcm/index/code_graph.py`): definitions and uses from `ast`, edges for identifiers defined in at most
  3 places, not builtins, in at most 5% of units; def-hops, callers and personalised PageRank are implemented. The new
  method `pcm_code` builds and caches the graph at ingest; no selection uses it before D7.
- **No bypass**: PCM selects whenever the document is longer than the budget; a configuration with a `bypass` key is
  refused, and every PCM row records whether the selection kept the whole document.
- **FR-PCM** (`selection: forced_recall`): the tight oracle's units first, then PCM's pages; **P-A** (`selection:
  adaptive`): the reranker on the top 64 units, pages above theta, 2,048 tokens at least, L_eff at most (theta is set
  on train splits in D4). Both work on text and code; text P-T keeps Phase A's page fill.
- **Cost** (`pcm/cost.py`): parameters and attention width from each model's config.json. It reproduces section 4.5
  (Qwen3-8B, 8,190,735,360 parameters; 8,400-token prompt; embedder 595,776,512 parameters):

| Document | Dense | PCM, 1 question | PCM, 10 questions | Reader only |
|---|---|---|---|---|
| 128K | 7.21e15 | 3.15e14 (23x) | 1.74e14 (41x) | 46x |
| 256K | 2.46e16 | 4.71e14 (52x) | 1.90e14 (130x) | 155x |
| 1M | 3.41e17 | 1.41e15 (243x) | 2.83e14 (1,205x) | 2,155x |

  The specification's table rounds the parameter counts (8.2B, 0.6B); its 1M ratios (238x, 1,194x, 2,153x) differ
  from these by at most 2.1%.
- **Backend block**: `runner.require_backend` refuses a Phase D method configuration without one; the method hash
  covers it (D0).
- **Cluster bootstrap** (`pcm/eval/metrics.py`): `cluster_bootstrap` and `paired_cluster_bootstrap` resample whole
  clusters (a code document's four questions; LongCodeQA's repository); with one item per cluster they equal the item
  bootstrap draw for draw.
- **Selection-only rows** work for every new selection mode, as in A5 (no reader loaded).

## 6. Tests

`tests/test_code_suite.py`: 26 tests, all pass (23 on the CPU, 3 on the GPU). The whole CPU suite: 210 tests, 182
pass, 28 GPU tests skipped by `--no-gpu`, none fail (`tests_cpu_suite.xml`). What the code-suite tests check, on a
synthetic repository built in the test so that they need no download:

| Test | What is checked |
|---|---|
| module names, imports, dependency order | packages, relative imports, deepest-module resolution; dependencies first; a cycle is broken deterministically |
| generator deterministic per seed | the same seed and index give the same document; another index another one; train seeds refused for test |
| lengths within tolerance | re-tokenized length equals the stored one and lies in the cell's bounds |
| evidence offsets | every evidence and link span equals the text at its offsets; token spans cover them; each holds the injected text; designated decile |
| injected files parse | every file of every document parses with `ast` |
| names unique | CR1 value once; CR2 names 1 or 3 times; helper 1 + 2k times; marker n times; invented words nowhere else |
| answers recomputed | each answer computed again from the document text alone with `ast` (defaults, return chain, callers, markers) |
| units never split a line | a unit boundary inside a line occurs only in lines longer than 128 tokens; pages within one file, 1-4 units |
| headers counted | expansion length equals the cost and stays within the budget; headers present for every run |
| FR-PCM keeps every gold unit | at budgets 256 and 2,048 on CR2, CR3, CR4 evidence |
| cluster bootstrap | equals the item bootstrap with one item per cluster; four copies per cluster give the single-copy interval, which the naive bootstrap understates |
| FLOPs | a hand-computed toy configuration (1,368 parameters; 30,560 FLOPs at T = 10); section 4.5's table within 3% |
| official scorers | LongCodeQA parser; Code.Debug and Code.Run scorers taken from the reference code |
| harness rules | `bypass` refused; adaptive budget needs theta and a maximum; backend block required; all readers share one tokenizer |
| end to end (GPU) | `pcm_code` selection on an 8K document with each mode: no bypass, cost within budget, headers in the prompt count, recall 1 under FR-PCM, reranker used by P-A, graph cached |

## 7. What is uncertain

- **Memorisation.** Every repository is in the readers' pretraining data. The injected names and values are not; G7
  (D3) measures no-context accuracy to check that the answers are out of reach of memory.
- **Short documents favour code-rich regions.** At 8K a run of files often has no function with a literal default in
  the target decile; the generator then starts elsewhere (median 18.5 attempts, up to 283). The 8K documents are
  therefore denser in functions than a random 8K slice of the same repository.
- **The designated items of CR1-CR3 share a decile** by construction and often a file (in the example all three sit in
  `orthopolys.py`). The answers do not leak between questions, but the four questions of a document are not
  independent; the cluster bootstrap of rule 5.5.6 accounts for that.
- **Injected code is valid Python but not checked for meaning**: a string default can become an integer, the helper
  call does nothing, and new import lines could form import cycles real code would reject at run time.
- **CR3 scoring** ignores names in an answer that are not defined anywhere in the document (they cannot be
  identified as function names), so a hallucinated name does not lower the exact score; precision beside the score is
  computed over defined names only.
- **Files that Python 3.11 cannot parse are excluded** (1,767 in home-assistant/core), so the newest code of those
  repositories is under-represented.
- **Not yet exercised**: the code graph's traversals (D7), theta of P-A (D4), and every method on a reader.

## 8. Deviations

D-064 (the repository rule and every generator and harness choice of this prompt, with the three settings changed
during generation). D-063 (the decision on G4) was written at the end of D1.

## Files added

`configs/code_tasks.yaml`, `configs/code_repos.yaml`; `pcm/tasks/code/` (`repos.py`, `build.py`, `inject.py`,
`questions.py`, `lcb.py`, `infbench_code.py`); `pcm/index/code_units.py`, `pcm/index/code_graph.py`, `pcm/cost.py`;
`scripts/make_code_data.py`, `scripts/d2_summary.py`; `tests/test_code_suite.py`. Changed: `pcm/eval/runner.py`
(method `pcm_code`, selection modes, expansion hook, `require_backend`, code and LongCodeQA tasks),
`pcm/eval/metrics.py` (cluster bootstrap, code scorers), `pcm/index/ingest.py` (cut tag of the cache),
`pcm/tasks/infbench.py` and `pcm/tasks/official.py` (code tasks, LongCodeQA parser). Phase A's behaviour and method
hashes are unchanged (the Phase A tests pass).
