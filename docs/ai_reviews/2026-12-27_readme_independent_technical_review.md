# README Independent Technical Review

## Scope and method

This review checks `README.md` against the current repository implementation, CLI help, tests, and project status. It is a documentation/technical-delivery review; no production or test code was changed.

Verification in the `mvtec-benchmark` Conda environment:

- `python -m pytest -o pythonpath=src -q` fails during collection because `tests/test_batch_benchmark.py:94-95` has an empty `except SystemExit:` block (`IndentationError`).
- `python -m pytest -o pythonpath=src -q --ignore=tests/test_batch_benchmark.py` reports `96 passed`, with 2 dependency deprecation warnings.
- `python scripts/run_benchmark.py --help` confirms CLI models `patchcore`, `padim`, and `dummy`.
- `python scripts/run_batch_benchmark.py --help` confirms a separate batch runner that is not documented in the README.

## Overall assessment

Verdict: **Requires Significant Revisions**.

The README has a useful high-level architecture and basic workflow, but it is not currently an execution-ready contract for a new user. Several defaults, supported models, dataset requirements, output paths, and test counts contradict the checked-in code. Most seriously, the documented quick-start command defaults to `data/mvtec`, while the CLI actually defaults to `D:\datasets\mvtec-ad`; either path requires a `samples.json` manifest, despite the README calling the manifest optional and claiming support for the standard folder hierarchy.

## Findings

### P0 — Full test command is currently broken

**Evidence:** `tests/test_batch_benchmark.py:94-95`.

The `except SystemExit:` statement is immediately followed by the next test definition, so Python raises `IndentationError` during collection. Therefore the README claim of `86 passed, 100% success rate` cannot be reproduced. The current repository has 96 tests passing only when the broken batch test module is excluded; the full suite has no passing result until the syntax error is fixed.

**Recommendation:** repair the test module, rerun the full suite, and update the README with the verified count from the same command. Until then, document the status as failing collection rather than a passed suite.

### P1 — Dataset preparation instructions describe an unsupported fallback

**Evidence:** `README.md:62-69`; `src/benchmark/datasets/mvtec.py:19-30`.

The README says `samples.json` is “optional / recommended” and says the pipeline accepts either a manifest or the standard MVTec folder hierarchy. `MVTecDatasetAdapter` unconditionally raises `FileNotFoundError` when `samples.json` is absent and only parses the manifest schema with a top-level `samples` key. There is no standard-folder fallback in the adapter.

**Recommendation:** either implement the standard-folder adapter path or explicitly state that the current implementation requires a Voxel51-style `samples.json` manifest, including required sample fields and mask paths.

### P1 — The documented dataset default is wrong

**Evidence:** `README.md:65,102`; `scripts/run_benchmark.py:101`.

README documents `data/mvtec` as the default dataset root. The CLI default is the Windows-specific absolute path `D:\datasets\mvtec-ad`. A user following the README without passing `--dataset-root` will not use the documented location and will normally receive a missing-file error.

**Recommendation:** make the code and README use one portable default, preferably `data/mvtec`, or require `--dataset-root` with no misleading default.

### P1 — Model support and defaults are incomplete/inaccurate

**Evidence:** `README.md:8,100,105`; `scripts/run_benchmark.py:88-106` and `scripts/run_benchmark.py:207-247`.

The CLI supports `patchcore`, `padim`, and `dummy`, but README lists only PatchCore and Dummy. The README says PatchCore defaults to `wide_resnet50_2`; the code defaults to `resnet18`. PaDiM has a `--seed` option and its own adapter but is not documented with a runnable command or configuration description.

**Recommendation:** document all three models and copy defaults directly from `parse_args()`. Add a PaDiM example and clarify which options apply only to PatchCore versus PaDiM.

### P1 — Output layout is incomplete and partly incorrect

**Evidence:** `README.md:35-37,113-127`; `scripts/run_benchmark.py:150,271-347`; `src/benchmark/utils/exporter.py:85-117`.

The single-run CLI writes to `outputs/results`, but the architecture/status materials also refer to `outputs/runs/` without an implementation. The actual JSON filename contains a short `run_id` and timestamp; the CSV is an append-only `benchmark_summary.csv`. With `--visualize`, heatmaps are written below `outputs/visualizations/<category>/<run_id-prefix>/`, while charts use the shared visualization directory. These semantics are not documented.

**Recommendation:** define the actual directory tree and explicitly describe JSON fields, CSV append behavior, `run_id`, and visualization subdirectories. Remove references to `outputs/runs/` unless implemented.

### P1 — Batch benchmark capability is absent from the README

**Evidence:** `scripts/run_batch_benchmark.py:15-31,177-223`.

The repository contains a 15-category batch runner with `--force`, `--summary-only`, failure logging, and summary artifacts, but README does not explain how to invoke it, resume behavior, or output locations (`outputs/full/results`, `outputs/full/visualizations`, `outputs/full/summary`). This is material functionality for the stated benchmark pipeline.

**Recommendation:** add a Batch Benchmark section with an example, argument syntax, resume behavior, exit-code semantics, and output files. Do not claim full-suite validation until the batch test module is repaired.

### P2 — Test inventory and validation language are stale

**Evidence:** `README.md:138-144`; repository contains 13 test modules including `test_batch_benchmark.py` and `test_padim.py`.

The README says 86 tests and lists coverage that does not reflect the current repository. The current executable state is “full collection fails”; a partial run reports 96 passed only after excluding the broken batch module. The README also does not mention the two dependency `FutureWarning`s observed during testing.

**Recommendation:** replace hard-coded counts with a command plus a verified result generated at release time, or update the count only after the full suite passes. Keep warnings separate from pass/fail status.

### P2 — CLI examples omit operational assumptions

The commands do not state that a manifest must exist, anomaly samples require valid mask files, pretrained weights may need downloading, or `--visualize` retains prediction arrays for rendering. These omissions make the examples look more turnkey than they are.

**Recommendation:** add a prerequisites/limitations subsection covering manifest validation, pretrained-weight/network requirements, CPU/GPU expectations, and visualization memory cost.

## Section-by-section review

| Section | Assessment | Required action |
|---|---|---|
| Project overview | Directionally correct | Add PaDiM and distinguish baseline from real models. |
| System architecture | Partially accurate | Align output paths and show batch runner/heatmap flow. |
| Environment setup | Incomplete | Pin or report verified dependency versions and pretrained-weight requirements. |
| Dataset preparation | Inaccurate | Correct manifest optionality/fallback claim and provide actual schema. |
| Execution | Inaccurate defaults | Correct dataset root, backbone, and model list; add PaDiM. |
| Visualization/summarization | Mostly accurate | Document exact output subdirectories and `--visualize` behavior. |
| Results output | Partially accurate | Document JSON/CSV naming and run identity. |
| Testing | Incorrect | Repair collection failure, rerun full suite, then publish verified count. |
| AI usage log | Present | Keep it synchronized with review stages. |

## Recommended README structure

1. Scope, supported models, and known limitations
2. Requirements and environment creation
3. Dataset contract: manifest schema, paths, masks, and validation
4. Single-run CLI: all arguments and accurate defaults
5. Batch benchmark: 15 categories, resume/force behavior, and exit codes
6. Outputs: JSON, CSV, summaries, charts, heatmaps, and run IDs
7. Reproducibility: seeds, pretrained weights, device, and image size
8. Testing and verification status
9. Troubleshooting
10. AI usage disclosure

## Priority plan

- **P0:** Fix `tests/test_batch_benchmark.py` collection syntax and rerun the complete test command.
- **P1:** Correct dataset contract/default path, model list/defaults, and output/batch-runner documentation.
- **P2:** Improve reproducibility, troubleshooting, dependency/version notes, and replace stale hard-coded test counts.

## Final delivery decision

**Not ready for submission as a technical README.** The implementation may be usable after following source-level assumptions, but the README currently causes a clean-user setup failure and reports validation status that cannot be reproduced from the checkout. It becomes reviewable after the P0/P1 items are resolved and the README is regenerated from verified CLI behavior.
## Resolution Status — Current (2026-12-27)

| Finding | Status | Evidence |
|---|---|---|
| README dataset contract and unsupported fallback wording | Done | Current README requires the manifest schema and documents the actual paths. |
| README defaults, model list, batch runner, outputs, and test status | Done | Current README reflects the CLI/source and records the verified 116-test result. |
