# Benchmark V3.1 — Model-consistent local reference hull validation

Date: 2026-11-27. The implementation is isolated in `src/materials_agent/evaluation/v3/`. Existing V2 source, prompts, entry points, selection strategies and historical results were preserved. The working tree already contained unrelated modifications; they were retained. No GPT API calls, candidate generation, downloads, dependency upgrades, commits or pushes were performed.

## Historical audit

The joined final per-model classifications and hull availability are in `results/benchmark_v31_20261127_final/candidate_v31_results.csv`. Full IDs, compositions, forbidden elements, EOS provenance and legacy hull distances are in `results/benchmark_v31_20261127_final/historical_audit.json` and `.csv`. Here the legacy distance retains its original signed convention; it is not reused as a model-consistent energy.

| Candidate ID | Reduced formula | Chemical system | Forbidden | Elements | Old S.U.N. | CHGNet K / MatterSim K (GPa) | Legacy distance (eV/atom) | EOS / V3.1 decision |
|---|---|---|---|---|---|---|---|---|
| gen_12-569f4de39f2f | BiPdPt2 | Bi-Pd-Pt | Pd, Pt | fail | False | 134.527 / 158.214 | 0.020451 | both EOS valid; element rejection |
| gen_23-b777dac96b3b | SrCdHgPd | Cd-Hg-Pd-Sr | Cd, Hg, Pd | fail | False | 58.737 / 46.863 | 0.157942 | both EOS valid; element rejection |
| gen_29-a5b3033d048e | DyCdHgPd | Cd-Dy-Hg-Pd | Cd, Dy, Hg, Pd | fail | False | 83.684 / 78.224 | 0.056733 | both EOS valid; element rejection |
| gen_56-8428c1213ba7 | ZrNbOsRu | Nb-Os-Ru-Zr | Os, Ru | fail | False | 221.715 / 206.682 | 0.065724 | both EOS valid; element rejection |
| gen_13-ecc73f7c086f | TbAs | As-Tb | As, Tb | fail | False | 70.886 / 77.234 | -0.000440 | both EOS valid; element rejection |
| gen_37-3721544830e6 | Ho3AgN | Ag-Ho-N | Ag, Ho | fail | False | 119.733 / 89.079 | 0.096415 | both EOS valid; element rejection |
| gen_35-9fccf7085c2e | CaCl6 | Ca-Cl | none | pass | True | 10.754 / 2.327 | 0.091175 | both EOS valid; property rejection; local hull validated |
| gen_39-1ae3991ace71 | Na2LiSbTe4 | Li-Na-Sb-Te | none | pass | False | 8.329 / 10.975 | 0.151362 | both EOS valid; property rejection; hull not computed |

The original S.U.N. hit is **gen_35-9fccf7085c2e, CaCl6**. It passes the proposed element rule and both local near-hull tests, remains unique and novel under the unchanged matching rules, but fails the >200 GPa property test in both models (10.754 / 2.327 GPa). ZrNbOsRu exceeds 200 GPa in both models but is rejected for Os/Ru. No missing physical properties were inferred.

## Proposed elemental configuration — NOT frozen

`configs/benchmark-v31-elements-proposed.json` records version `elements-v3.1-proposed-1`, all 46 allowed and 72 forbidden elements, and `frozen=false`, `approval=null`. It retains the provisional precious-metal exclusions Ru/Rh/Pd/Ag/Os/Ir/Pt/Au, rare earths including Sc/Y, selected toxic Be/As/Cd/Hg/Tl/Pb, and radioactive exclusions. It adds He/Ne/Ar/Kr/Xe relative to the provisional list and conservatively restricts Z≤83. No exclusion was adjusted to improve historical hit rate.

**Scientific/policy blocker:** the authoritative course proposal element list was not available locally, and the exact scientifically supported training-element sets of the pinned checkpoints were not established. Both architectures expose Z≤94 embeddings; this does not prove training coverage. The conservative domain is a proposal, not a verified model-support claim. Explicit project-owner approval and domain/proposal reconciliation are required before formal freeze.

## Reference extraction and coverage

Pinned archive SHA256: `ab1b4426901ff7b0f8af6ee9c3cc0dd2fbe4b65c758ef2a95683071492d1c51d`; frozen dataset version `5244495dd9a979ff71abc7548a0b14b9deb0069a`, internal name TRI2024correction. The complete 845,997-record novelty corpus was not changed.

`local_reference.py` enumerates all nonempty elemental subsets (7 ternary, 15 quaternary), extracts structures and retains IDs, aliases, structures, corrected/uncorrected DFT totals, adjustments, run metadata and source version. Deduplication is exact decorated-geometry SHA256, with deterministic lexical-ID representative selection; it does not collapse approximate/symmetry-equivalent polymorphs. Nonfinite metadata such as an unknown adjustment uncertainty is explicitly encoded as a `nonfinite_metadata` marker, not zero. DFT metadata is used only to select nested sets, never as ML hull energy.

| System | Subsystem | Available raw structures |
|---|---|---|
| Ca-Cl | Ca | 13 |
| Ca-Cl | Cl | 16 |
| Ca-Cl | Ca-Cl | 15 |
| Li-Na-Sb-Te | Li | 20 |
| Li-Na-Sb-Te | Na | 22 |
| Li-Na-Sb-Te | Sb | 15 |
| Li-Na-Sb-Te | Te | 13 |
| Li-Na-Sb-Te | Li-Na | 40 |
| Li-Na-Sb-Te | Li-Sb | 44 |
| Li-Na-Sb-Te | Li-Te | 19 |
| Li-Na-Sb-Te | Na-Sb | 16 |
| Li-Na-Sb-Te | Na-Te | 15 |
| Li-Na-Sb-Te | Sb-Te | 28 |
| Li-Na-Sb-Te | Li-Na-Sb | 19 |
| Li-Na-Sb-Te | Li-Na-Te | 5 |
| Li-Na-Sb-Te | Li-Sb-Te | 11 |
| Li-Na-Sb-Te | Na-Sb-Te | 19 |
| Li-Na-Sb-Te | Li-Na-Sb-Te | 1 |

Ca-Cl has **44 raw / 44 exact-unique structures**, with no missing terminals or indexed subsystems. Li-Na-Sb-Te has **287 raw structures** across all 15 subsystems; no new ML evaluations were performed for it, because the historical candidate already conclusively fails the validated property constraint. Nonzero subsystem counts do not establish scientific completeness.

Nested Ca-Cl reference sets retain every elemental polymorph plus compound phases at DFT hull distance ≤0, ≤0.1, ≤0.2 eV/atom, and all available structures: **30 / 39 / 44 / 44** structures. These are pilot sensitivity settings, not frozen benchmark thresholds.

## Same-model energies, cache and hull construction

`reference_cache.py` uses atomic JSON writes and relaxed CIFs, verifies energy-per-atom consistency and relaxed-CIF hashes on reuse, and keeps successful/failing outcomes resumable. Cache keys include input decorated structure, exact model/checkpoint identity, package versions/device, relaxation settings, dataset version and energy convention. A failed calculation is never a usable energy; retries require explicit opt-in. CHGNet and MatterSim keys are isolated.

Both references and the candidate use raw total calculator energy in eV after the same ASE FIRE + FrechetCellFilter full-cell, zero-external-pressure relaxation, fmax=0.03 eV/Å and max 300 steps. Candidate preparation starts from its existing model-specific EOS equilibrium CIF; no DFT/TRI corrections are applied to either model. Existing EOS config and source hashes are validated before reuse. Seven-point EOS results are retained; the new single equilibrium relaxation is not presented as a new EOS fit. For CaCl6, both repeated equilibrium checks took zero optimizer steps and had zero cell-volume shift, validating reuse of the existing EOS geometry.

`local_hull.py` uses pymatgen PhaseDiagram with **total energies**, checks same-model/configuration and dataset identity, and reports signed reference distance, nonnegative E-above-hull, reference version, competing phase IDs and decomposition. Atomic-fraction weights sum to one; a second coefficient gives full entry-formula units per candidate cell. Below-reference-hull candidates retain their negative signed value; only the nonnegative display field is clamped. Missing terminal phases invalidate the hull. Failed compound phases leave an explicitly incomplete approximate hull; the runner will not assign a stability label from an incomplete computation.

All local hulls remain **approximate**: complete extraction of an indexed corpus is not proof of a globally complete competing-phase set. The near-hull criterion remains strictly <0.1 eV/atom. Matching remains StructureMatcher ltol=.2, stol=.3, angle_tol=5, primitive_cell=True, scale=True, attempt_supercell=False, allow_subset=False. Uniqueness is first representative in original attempt order; novelty compares against the full frozen same-formula corpus, unpruned by DFT thresholds or elemental policy. CaCl6 has no same-formula entries in that corpus, so novelty is true under this explicit corpus definition.

## Actual bounded GPU pilot

Existing hardware was checked before execution: two RTX 5090 GPUs with about 32 GB each, both idle; GPU 0 was used. No full-dataset computation was launched. First-run artifacts: `results/benchmark_v31_20261127_pilot04/`; strict-metadata/cache-validation replay: `results/benchmark_v31_20261127_final/`.

| Model | Reference success / fail | Candidate success | First-run wall / initialization (s) | Replay ref hits / candidate hits | Replay new calculations |
|---|---|---|---|---|---|
| chgnet | 44 / 0 | 1 | 22.566 / 0.752 | 44 / 1 | 0 |
| mattersim | 44 / 0 | 1 | 26.928 / 1.214 | 44 / 1 | 0 |

Total newly executed equilibrium relaxations: **90 = 88 references + 2 candidate preparations**. All converged. The persistent cache has 90 records (~1.1 MB). GPU kernel seconds and peak VRAM were not instrumented and remain null; the reported times are wall-clock costs, not GPU compute seconds. Cached historical wall costs are recorded separately from new computation. Final cache-replay backend wall times were 0.842 / 1.301 seconds. Instrumented whole-run wall time was 12.348 seconds, including reference loading/extraction and aggregation, excluding Python import/startup and final cleanup. First-run whole-process time was not instrumented and is not inferred from these backend times. Four CHGNet and three MatterSim model-stable reference phases were checked at zero local hull distance.

| DFT-selected set | Reference count | CHGNet CaCl6 distance | MatterSim CaCl6 distance |
|---|---:|---:|---:|
| 0.0 | 30 | 0.04294338 | 0.08245373 |
| 0.1 | 39 | 0.04310421 | 0.08245523 |
| 0.2 | 44 | 0.05092246 | 0.08245523 |
| expanded_all | 44 | 0.05092246 | 0.08245523 |

All four reference selections keep CaCl6 below the 0.1 eV/atom threshold, although CHGNet distance shifts by ~0.008 eV/atom as references expand. This is observed sensitivity for one system only. Signed and nonnegative distances coincide here because the candidate lies above both reference hulls.

For the actual Ca2Cl12 candidate cell, CHGNet decomposes into 2×CaCl5 + 0.5×Cl4; MatterSim decomposes into 1×Ca2Cl4 + 4×Cl2. Both conserve Ca2Cl12. The exact reference IDs, atomic fractions and formula-unit coefficients are recorded in each pilot JSON. Candidate raw energies are −42.96613359 eV (CHGNet) and −39.47392273 eV (MatterSim); these are never compared across models as stability scores.

## Historical result and uncertainty accounting

| Result | CHGNet | MatterSim |
|---|---:|---:|
| Original legacy S.U.N.@8 | — | 1 |
| Legacy diagnostic S.U.N.P.@8 | — | 0 |
| Confirmed S.U.N.P. hits under proposed elements / validated EOS | 0 | 0 |
| Conclusive non-hits | 8 | 8 |
| Unresolved potential hits | 0 | 0 |
| Elemental rejection count | 6 | 6 |
| Bulk modulus rejection count | 7 | 7 |
| Confirmed local stability rejections | 0 | 0 |
| Missing local stability metrics | 7 | 7 |
| Confirmed uniqueness rejections | 0 | 0 |
| Confirmed newly evaluated novelty rejections | 0 | 0 |
| Missing newly evaluated novelty metrics | 7 | 7 |

Rejection counts overlap; unknown metrics are not counted as rejections. False dominates unknown in a conjunction: all eight candidates have a validated property or proposed elemental rejection, so no unresolved candidate could still satisfy every constraint. The missing Li-Na-Sb-Te hull is a missing scientific metric, **not** an unresolved potential discovery for this historical pool. The score of zero is conditional on the proposed policy and reused validated EOS; it is not a formally frozen benchmark score. Future candidates that pass all known constraints but lack a hull remain unresolved, and aggregate S.U.N.P. is null if any such potential hit remains.

## Tests and preserved artifacts

**107 passed, 0 failed, 0 skipped** in the CPU suite (`CUDA_VISIBLE_DEVICES=''`, 3.32 s; saved as `cpu_tests.log`); 93 existing plus 14 new V3.1 tests. Tests cover subsystem enumeration, deterministic extraction/dedup/provenance, missing terminals, analytical total-energy hulls and negative signed distances, decomposition mass balance, incompatible model and reference identities, failed/incomplete records, cache invalidation/corruption/isolation/reuse, synthetic extraction→cache→hull integration, conjunction logic, proposed-policy partition and frozen V2 source hashes. Existing dependency warnings remain (25 warnings), without test failures. No real models or APIs are called by the automated tests.

The frozen prompt/planner/entry hashes still match the V2 manifest. New files for this task: `configs/benchmark-v31-elements-proposed.json`; `evaluation/v3/local_reference.py`, `reference_cache.py`, `local_hull.py`, `pilot_v31.py`; `tests/test_local_hull_v31.py`; and this report. Outputs were written only to new directories, and CLI output directories must not already exist.

## Exact reproduction commands

```bash
cd ~/gxq/5040/AIST5040-Materials-Agent
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python -m pytest -q tests

# CPU-only extraction/workload audit; omit --execute
PYTHONPATH=src ../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.pilot_v31 \
  --run-dir results/gpt_v2_real_dev_20261120_130436 \
  --output-dir results/benchmark_v31_new_audit \
  --system Ca-Cl \
  --chgnet-checkpoint ../.venvs/mattergen/lib/python3.10/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar

# Bounded real pilot, or replay from persistent cache; output directory must be new
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=src \
../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.pilot_v31 \
  --run-dir results/gpt_v2_real_dev_20261120_130436 \
  --output-dir results/benchmark_v31_new_validation \
  --system Ca-Cl --execute --max-references 44 \
  --cache-dir results/reference_energy_cache_v31 \
  --chgnet-checkpoint ../.venvs/mattergen/lib/python3.10/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar
```

Pinned checkpoints: CHGNet SHA256 `d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1` (.3.0 checkpoint through chgnet .4.2); MatterSim SHA256 `28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be` (mattersim 1.1.2). ASE 3.25.0, pymatgen 2024.10.29, torch 2.7.1+cu128. Exact model, EOS and matcher configurations are in `pilot_config.json` and backend records.

## Freeze recommendation

The same-model local-hull infrastructure and one end-to-end system are validated. **Do not formally freeze Benchmark V3.1 yet.** Obtain explicit project-owner approval of the proposed elemental list after resolving the proposal/training-domain questions, and decide whether the documented local-corpus approximate hull definition is acceptable for the formal protocol. Broader reference coverage/sensitivity validation is needed for future element/property-compliant chemical systems. Computing 287 quaternary references is not necessary to prove the present historical candidate is a non-hit. No automatic transition to MatterGen integration is authorized or performed.
