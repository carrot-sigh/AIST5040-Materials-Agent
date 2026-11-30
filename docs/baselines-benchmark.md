# Baselines and independent benchmark

The new policies use `Planner.select_action(State) -> Action` and the existing `run_agent`, `visible_candidate_pool`, evaluator adapters, memory and artifact exporter. No GPT Planner or Fixed scientific behavior is changed. Default budget remains 8; the budget controller now also accepts up to 32 attempts. Failures consume an attempt. Duplicate/invalid actions remain controlled by the runtime. Each output directory must be new.

## Reproduce CPU validation

From the repository root, use the existing environment. No installation is necessary with `PYTHONPATH=src`.

```bash
source ../.venvs/mattergen/bin/activate
export PYTHONPATH=src
validation_root=$(mktemp -d results/baseline_validation.XXXXXX)
for method in random classical; do
  CUDA_VISIBLE_DEVICES='' python -m materials_agent.baselines.experiment \
    --method "$method" --physics mock --seed 42 --budget 8 --candidate-count 64 \
    --candidate-dir results/fixed_v0/candidate_pool \
    --screening-csv results/fixed_v0/screening.csv \
    --include-structure-features --allow-initial-max-force \
    --output-dir "$validation_root/$method"
done
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests
```

Repeat with a new output directory to replay. Compare `selected_candidates.json`, `candidate_manifest.json`, `decisions.jsonl` and `relaxation_results.csv`; elapsed wall time and paths in configuration can differ. `--candidate-count` asserts the exact eligible pool size and never silently truncates it. Both baseline entry points accept `--physics chgnet --device cuda:0 --fmax 0.05 --max-steps 500` for a separately authorized real run. They use the existing CHGNetEvaluator and cell relaxation remains enabled. `--budget 32 --candidate-count 256` requires an actual shared 256-candidate pool and covering screening/identity manifest.

Outputs are the same six JSON/JSONL/CSV artifacts and optional `relaxed/` directory as the Agent. Mock outputs are explicitly synthetic and are refused as scientific benchmark findings. No baseline imports the benchmark or OpenAI clients.

## Random policy

At each attempt, sort unevaluated candidate IDs and select uniformly using a local PRNG. Its seed is SHA256 of the configured seed and history length, allowing replay from State without serializing RNG state. Feedback values, formulas and geometry do not affect the choice. Failed attempts are excluded from subsequent selection. A different seed can change the sequence. No screening calls are launched.

## Classical adaptive policy

The objective is a **relaxation-success proxy**, not thermodynamic stability or S.U.N. prediction. Public formula yields elemental fractions when geometry is disabled. When enabled, add geometry-v1 atom/species counts, volume, density and six lattice parameters. Include initial force only when present in the runtime-projected State. The planner never opens CIFs, screening CSVs or other experiment results.

For scalar descriptor j, use public-pool min/max normalization `(x_j-min_j)/(max_j-min_j)` with scale 1 for constant columns. Impute missing scalars with the public-pool median and append a missingness indicator. Element fractions use zero for absent elements and their natural [0,1] scale. Distance d is RMS Euclidean descriptor distance. This is descriptor distance internal to the classical policy, not a new structure-similarity feature exposed to the Agent.

Cold start selects the largest SHA256(seed, candidate ID) tie key. Subsequently, for prior observation i:

- Failed: `q_i = -1`.
- Converged: `q_i = 1/(1+F_i/0.05)`, or 1 when final force is unavailable.
- Not converged: `q_i = -0.25 - 0.75 F_i/(0.05+F_i)`, or -0.25 when final force is unavailable.

For candidate c, `w_ci = exp(-4 d_ci²)` and

```
score(c) = sum_i(w_ci q_i)/(1 + sum_i(w_ci)) + exploration * min_i(d_ci)
```

The zero-valued unit prior shrinks unsupported predictions toward neutral. Default exploration is 0.5; `--exploration` configures it. Select maximum score, breaking ties with the seeded SHA256 key. Recompute scores after every observation. No energy or runtime reward is used. A controlled test fixes pool, first action and budget, then swaps a converged observation for a failed one: the next action moves from a nearby candidate to a distant one.

## Benchmark scientific protocol

Primary input is **the CHGNet-relaxed CIF** of each successfully returned CHGNet relaxation, including nonconverged returns. Failed attempts remain in the denominator and cannot count as discoveries. IDs/order come from `selected_candidates.json`, joined strictly to runtime `relaxation_results.csv` or legacy Fixed `screening.csv`. Missing rows, missing CIFs or evaluation exceptions remain unavailable; they do not disappear from the attempt curve. Source and evaluated CIF hashes and paths are recorded per candidate. Benchmark writes only to a fresh independent directory.

Two explicit modes exist:

1. `structure-only` parses existing CHGNet-relaxed CIFs on CPU. It can compute within-run uniqueness; Stable, Novel and S.U.N. remain unavailable.
2. `mattersim` starts from the same CHGNet-relaxed CIFs and performs an additional MatterSim relaxation. Every method must use this same mode, checkpoint and reference configuration for the primary comparison. Matcher, hull and novelty operate on MatterSim-relaxed structures in this mode.

Reuse upstream `mattergen.evaluation.utils.relaxation.relax_structures`, which uses official MatterSim `Potential.from_checkpoint` and `BatchRelaxer`. Current upstream defaults are FIRE, EXPCELLFILTER and force threshold 0.05 eV/Å. **This upstream batch relaxer has no maximum step limit**; a hard process timeout can be imposed externally for a smoke test. It reloads the checkpoint for each candidate in this conservative adapter; batch/cached-model optimization is deferred until real validation. Whole relaxation-call wall time includes loading. Separate model initialization and GPU compute time are unavailable, not inferred. Local weights are mandatory and resolved to an absolute path to avoid upstream model-alias downloads.

Stable uses the official `MetricsEvaluator.from_structures_and_energies` and `EnergyMetricsCapability.energy_above_hull` with an explicit reference object. Total MatterSim energy (not per-atom energy) is passed to upstream correction/entry construction and phase diagrams. Default stable criterion is `E_above_hull <= 0.1 eV/atom`, configurable with `--stability-threshold-ev-atom`. The correction is explicitly TRI2024 (recommended upstream) or MP2020 and must agree with the reference. Upstream constructs phase diagrams from reference chemical subsystems, checks terminal phases, applies corrections via its VasprunLike entry builder and checks supported reference/correction names. Missing terminal energies, corrections, or invalid hull values produce unavailable stability with errors, never convergence-based labels. These are MLFF-estimated stability labels, not DFT confirmation.

Reference files must be actual local gzip-compressed LMDB datasets accepted by upstream `LMDBGZSerializer`. Require an explicit dataset name, version, and `DFT-PBE-MP-compatible` energy-convention declaration; record file SHA256. This declaration is the experiment owner's responsibility and cannot prove scientific compatibility for arbitrary custom files. The adapter currently supports the official DFT-PBE-compatible corrected-reference path; it does not support an uncorrected custom MatterSim-energy corpus. Reference phase coverage still needs scientific review for every experiment.

Unique uses a documented pymatgen `StructureMatcher` fallback rather than MatterGen's more permissive disorder matcher: ltol=0.2, stol=0.3, angle_tol=5°, primitive_cell=True, scale=True, attempt_supercell=False, allow_subset=False, default SpeciesComparator. Only ordered crystals are supported by this fallback. Translations and symmetry-equivalent arrangements can match; filenames play no role. Deduplication is within a single run in attempt order, first representative retained. Across methods each run is deduplicated independently with identical settings. Composition must match according to the matcher. This protocol is explicit and is **not claimed to reproduce MatterGen's default disordered-matcher results**.

Novel uses the same matcher against the explicit reference corpus. The upstream reference indexes chemical system; only entries with matching reduced formula need matching under this protocol. Reference absence means Novel unavailable. Dataset name/version/hash and preparation (official serialized, oxidation-state-cleaned corrected entries) must be supplied/documented. No local candidate directory is substituted for a novelty corpus.

S.U.N.@K is the **count**, not fraction, of attempts with Stable, Unique and Novel all true within K attempts. Also export rates with attempts (including failed CHGNet relaxations) as denominator. All three components must be computable for a successful candidate; if any is missing, its S.U.N. is unavailable. Aggregates containing unavailable rows stay unavailable instead of assuming zero. Known failed CHGNet attempts receive false discovery-component flags as ineligible attempts, not physical instability/novelty conclusions. Curves include K=1 through the requested budget. Early stops plateau after the actual attempted prefix and record budget shortfall. A `--max-candidates 1` smoke run is flagged as partial and must not be presented as a full @8 evaluation.

Artifacts are `benchmark_config.json`, `per_candidate_results.csv`, `summary.json`, `metrics_by_budget.csv`, `evaluation_errors.jsonl` and optional `evaluated/` CIFs. Selection costs are retained under `source_costs`; final benchmarking wall time, setup, MatterSim calls and cache reuse are separate. No final label returns to Planner State.

## Current prerequisites and real smoke command

Inspection found MatterSim 1.1.2, MatterGen 1.0.3, pymatgen 2024.10.29 and CHGNet 0.4.2. MatterGen checkout revision is `92423660a8bd70e83679086e88f88596d484dc16`. Official evaluation imports succeed on CPU. No MatterSim checkpoint was found in the installed package or inspected caches. Both checked-in Alex-MP reference `.gz` files are Git LFS pointers; TRI2024 describes a 906,892,717-byte download, not an available dataset. No model/reference was downloaded.

CPU-only validation on existing Fixed outputs:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src python -m materials_agent.evaluation.evaluator \
  --run-dir results/fixed_v0 --output-dir "$validation_root/fixed_structure_benchmark" --budget 8
```

After separately obtaining compatible local weights and a reviewed reference dataset, the following runs **one real MatterSim relaxation** on an existing CHGNet output. GPU execution and downloads require approval; this command was not run. CPU inference is supported but may be slow; GPU is optional for one small crystal and recommended for throughput.

```bash
PYTHONPATH=src timeout 300s python -m materials_agent.evaluation.evaluator \
  --run-dir results/fixed_v0 --output-dir results/mattersim_smoke_new \
  --backend mattersim --checkpoint /path/to/local/MatterSim-v1.0.0-1M.pth \
  --reference /path/to/local/reference_TRI2024correction.gz \
  --reference-name Alex-MP-TRI2024 --reference-version reviewed-release-or-commit \
  --reference-energy-convention DFT-PBE-MP-compatible \
  --correction TRI2024 --device cuda:0 --budget 8 --max-candidates 1
```

Omit reference arguments to test model loading/relaxation/uniqueness alone with explicitly unavailable Stable/Novel/S.U.N. A timeout leaves partial output; retry in a new directory. Before full benchmarking, review reference corrections/coverage and validate that the configured energy convention matches upstream entry corrections. Official scientific background: https://github.com/microsoft/mattergen/blob/main/README.md (Evaluation and custom reference dataset sections).

## Fairness and timing audit

The shared-pool loader reuses only identity, formula, pre-physics validity/dedup flags, and explicitly enabled features/initial forces from the existing screening table. Final relaxed forces, energies, ranks, selections and hidden labels never enter policy state. Random ignores visible physics/features even when granted them. Geometry computation time is separately recorded. With shared screening enabled, each policy attributes 64 reused single-point calls and 1.268924958 s historical call wall time in this pool; newly executed screening remains zero. These are logical protocol costs and historical reused work, not new GPU expenditure. With scores hidden, historical scoring is not attributed to selection; the historical Fixed run still used 64 scores. Do not call these unequal-information runs the primary matched comparison.

The archived GPT run had initial scores hidden. A future primary comparison must either enable shared screening for GPT/Random/Classical as well, or explicitly compare information/cost regimes; it cannot silently combine archived runs. This implementation does not rerun or modify GPT. Fixed has its existing selection/pool schema; the benchmark adapter reads it without changing its algorithm. Real Random/Classical use the same CHGNet wrapper/settings as GPT and Fixed, but no new real physics has been executed here.

Fixed `run_fixed_screening` starts its total timer after pymatgen matcher/Structure imports, before directory setup, optional generation, candidate listing/hash IDs, CIF loads, pairwise validity/deduplication, CIF copies, lazy CHGNet model loading, scoring, ranking, relaxations and result CSV writing. `single_point` times prediction and force processing; `relax_structure` times optimizer setup, relaxation, final prediction and CIF export. Successful per-call sums use these helper-reported times; failures use caller timers. The total timer stops before summary/config construction; metadata version/git collection after that is excluded. Process startup and imports before total timer are also excluded. CHGNet lazy imports/model/GPU initialization and pool preparation fall inside total time but outside successful helper sums.

The historical difference is `159.959104210 - 1.268924958 - 1.965233121 = 156.724946131 s`. The log cannot apportion it among model load, CIF parsing, matching or other uninstrumented work. No CUDA events/synchronization-based GPU profiling was recorded. Thus it is wall-clock overhead with unresolved allocation, not a measured 156.7 s model initialization or GPU time. A future backward-compatible instrumentation change could add separate pool preparation, model initialization and orchestration timers; the existing archived records remain untouched.

## Before real comparisons

Obtain/review the local checkpoint and reference corpus, authorize a one-candidate MatterSim smoke test, then benchmark all successful selected structures with an identical frozen evaluation config. Run real Random/Classical 64→8 with the existing shared CHGNet settings after approval; bring GPT's visibility regime into agreement through a separately authorized run. Use multiple seeds and report costs/uncertainty. For 256→32, first provide one shared 256-CIF pool and matching provenance table, then keep all four methods' settings and benchmark reference fixed. Missing S.U.N. components must be resolved before scientific discovery-efficiency claims.

## Validation completed in this implementation

`CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python -m pytest -q tests` completed with **69 passed, 0 failed, 0 skipped**, compared with 46 tests in the inspected checkout (the task's 35-test count was stale). The 23 additional test cases cover the new policies, 32-attempt support, feedback sensitivity, failed-attempt accounting, strict tri-state aggregation, real structure duplicate matching, incomplete/missing records, local-only mocked MatterSim adapter calls, errors and reference requirements. Existing leakage tests remain passing. No real LLM, MatterSim or GPU calculations were run; only upstream import availability was checked.

CPU artifacts are under `results/baseline_validation.GYJVv3/` (ignored experiment outputs, not tracked source changes):

| Run | Attempts | Distinct selections | Synthetic returned / failed | Synthetic converged |
| --- | --- | --- | --- | --- |
| `random_shared_1`, `random_shared_2` | 8 each | 8 each | 6 / 2 | 3 |
| `classical_shared_1`, `classical_shared_2` | 8 each | 8 each | 8 / 0 | 5 |

Both methods used all 64 existing MatterGen CIFs, seed 42, geometry-v1 and visible historical initial forces. All four runs recorded 64 reused screening calls and zero new screening calls. For each method the paired manifests, selected IDs, decisions and CSV results were byte-for-byte identical. These are synthetic evaluator outcomes for software validation and provide no evidence of scientific superiority.

`fixed_structure_final/` and `gpt_structure_final/` validated the legacy Fixed and shared-runtime real-CHGNet artifact paths on CPU, respectively. Both contained eight evaluable CIFs, eight unique representatives under this fallback matcher, and **unavailable** Stable/Novel/S.U.N.; no new relaxation or energy inference was performed. An earlier `random/` run also validates geometry enabled with initial forces hidden; earlier structure-only validation artifacts were preserved.

Changed files: `pyproject.toml`; `src/materials_agent/agent/budget.py`; `src/materials_agent/baselines/{random_search,heuristic_search,experiment}.py`; `src/materials_agent/evaluation/{evaluator,metrics,mattersim_backend}.py`; `tests/{test_baselines,test_benchmark,test_agent_runtime}.py`; `docs/{baselines-benchmark,agent-phase1,interfaces}.md`. The only existing runtime adjustment was expanding the budget's allowed maximum to 32 while retaining default 8 and updating its boundary test. Scientific tools, existing Fixed behavior, GPT Planner and shared contracts were preserved. No branch change, commit or push was performed.
