# Benchmark V3 — S.U.N.P. EOS Progress Report

## Repository audit

- GPT V2 entry points are `materials_agent.agent.openai_v2_experiment` and `openai_planner_v2`; the exact frozen prompt and protocol live under `results/gpt_v2_dev.c2jMbr/`. The real run is `results/gpt_v2_real_dev_20261120_130436/`.
- The frozen Prompt V2, Planner V2 and V2 experiment entry checksums remain respectively `93d976...4991`, `015839...67d0`, and `c60443...9bf7f8`, matching the frozen protocol manifest. V2 files and behavior were not changed.
- CHGNet relaxations use `evaluation/chgnet_evaluator.py` and the existing `tools/chgnet.py` wrapper. MatterSim post-selection evaluation is `evaluation/evaluator.py` + `mattersim_backend.py`.
- S.U.N. aggregation is in `evaluation/metrics.py`; official MatterGen-compatible TRI2024 correction and hull calculations are in `mattersim_backend.py` through `TRI110Compatibility2024` and the pinned reference loader. Novelty uses exact reduced-formula reference filtering followed by pymatgen `StructureMatcher`; within-run uniqueness uses first representative order and matcher settings recorded in the benchmark config.
- The pinned TRI2024 file contains corrected DFT reference entries, not per-entry energies rescored by either CHGNet or MatterSim. Current Stable/Novel/S.U.N. results are explicitly MatterSim candidate energies against the official compatible corrected reference dataset. They cannot be reused as a CHGNet-consistent hull. No prior EOS/bulk-modulus implementation or EOS candidate output was found.
- Existing V2 candidate pool, relaxations and MatterSim labels were verified present. No candidate generation or GPT decision was rerun for V3.

V3 components are isolated under `src/materials_agent/evaluation/v3/`. The old runtime, GPT V2 planner, selection strategies and evaluator remain unchanged.

## Implemented protocol

The configurable elemental policy currently uses an explicit provisional default: precious metals Ru/Rh/Pd/Ag/Os/Ir/Pt/Au; rare earths including Sc/Y; selected toxic elements Be/As/Cd/Hg/Tl/Pb; and radioactive elements Tc/Po/At/Rn/Fr/Ra/Ac through Lr (including synthetic transactinides). Users can set an allowlist, replace the forbidden set, or both. Malformed symbols fail closed. The policy is marked provisional because the proposal did not name an authoritative element list; its JSON output has `elemental_constraint_pass`, `forbidden_elements`, and `failure_reason`.

EOS evaluates seven uniformly spaced cell volumes at 0.94–1.06 of the backend-specific zero-pressure equilibrium volume. First, a model-specific full-cell and internal-coordinate relaxation is performed to establish the zero-pressure starting structure. Each subsequent point isotropically scales the equilibrium cell (preserving its shape) and relaxes internal positions only with ASE FIRE. The fit is pymatgen Birch–Murnaghan BM3. Energies are total eV, volumes Å³ and bulk modulus uses the eV/Å³-to-GPa factor 160.21766208. All seven ionic relaxations must converge; EOS outputs also require positive finite modulus, a bracketed equilibrium volume, no more than 4% shift from the starting equilibrium volume and RMSE ≤0.01 eV/atom. Invalid/missing values are null, never zero. Each candidate record retains every sampled energy/volume, forces, convergence, steps, point runtimes, fit parameters/residuals and errors.

## Calibration

Calibration used the existing MatterGen environment, CHGNet 0.4.2 / MatterSim 1.1.2, CUDA device 0, seven points per material and model, and no downloads. Ideal representative structures were relaxed to each model's zero-pressure cell before EOS. Full records and CIFs are in `results/benchmark_v3_calibration_20261127/`.

| Material | Reference GPa | CHGNet GPa | CHGNet absolute error | MatterSim GPa | MatterSim absolute error |
|---|---:|---:|---:|---:|---:|
| Diamond | 443.0 | 427.54 | 15.46 | 448.94 | 5.94 |
| TiC | unavailable | 260.46 | null | 248.78 | null |
| TiN | unavailable | 258.94 | null | 282.33 | null |
| TiB₂ | 256.7 | 252.99 | 3.71 | 255.60 | 1.10 |
| Si | 99.2 | 77.79 | 21.41 | 89.29 | 9.91 |
| Al | 79.4 | 54.36 | 25.04 | 80.06 | 0.66 |
| MgO | 165.0 | 134.27 | 30.73 | 149.67 | 15.33 |

All 14 EOS fits and all 14 zero-pressure preparations converged. On the five materials with a retrieved comparison value, threshold classification at strictly >200 GPa agreed 5/5 for both models. The five-value MAE is 19.27 GPa for CHGNet and 6.59 GPa for MatterSim. TiC and TiN primary-source leads could not be verified sufficiently to claim errors: the TiC publisher page could not be retrieved, and TiN's publisher page returned access denied. Their model predictions are reported, but reference/error fields remain null. Diamond, Si, Al and MgO comparison values are from the JARVIS-DFT experimental-comparison documentation; TiB₂ is from the retrieved in-situ X-ray EOS study. These are a small calibration set, not proof of universal accuracy.

The reference comparisons are linked in the result JSON: [JARVIS-DFT documentation](https://jarvis-materials-design.github.io/dbdocs/jarvisdft/) and [TiB₂ in-situ X-ray EOS](https://pmc.ncbi.nlm.nih.gov/articles/PMC5198855/). Literature leads for TiC and TiN are recorded as unverified, not treated as calibration labels.

## Existing GPT V2 eight-candidate re-evaluation

New artifacts are in `results/gpt_v2_real_dev_20261120_130436/benchmark_v3_20261127/`. The previous benchmark output was read-only. EOS priority order was the old S.U.N. hit first, followed by original attempt order. All eight candidates were nonetheless evaluated with both models (56 volume points per model).

| Candidate | Formula | Element filter | Legacy Stable/Novel/Unique | Original S.U.N. | CHGNet K (GPa) | MatterSim K (GPa) |
|---|---|---|---:|---:|---:|---:|
| gen_12 | BiPdPt₂ | fail: Pd, Pt | T/F/T | F | 134.53 | 158.21 |
| gen_23 | SrCdHgPd | fail: Cd, Hg, Pd | F/T/T | F | 58.74 | 46.86 |
| gen_29 | DyCdHgPd | fail: Cd, Dy, Hg, Pd | T/F/T | F | 83.68 | 78.22 |
| gen_56 | ZrNbOsRu | fail: Os, Ru | T/F/T | F | 221.72 | 206.68 |
| gen_13 | TbAs | fail: As, Tb | T/F/T | F | 70.89 | 77.23 |
| gen_37 | Ho₃AgN | fail: Ag, Ho | T/F/T | F | 119.73 | 89.08 |
| gen_35 | CaCl₆ | pass | T/T/T | T | 10.75 | 2.33 |
| gen_39 | Na₂LiSbTe₄ | pass | F/T/T | F | 8.33 | 10.97 |

Six candidates fail the provisional elemental policy; only CaCl₆ and Na₂LiSbTe₄ pass. All sixteen candidate EOS fits converged. CHGNet EOS wall times sum to 8.39 seconds including 1.01 seconds model initialization; MatterSim sums to 6.96 seconds including 1.19 seconds initialization. Zero-pressure steps and each EOS point are recorded separately. Device kernel time is not measured and remains null.

The existing MatterSim result is S.U.N.@8 = 1. Reapplying the requested strict `<0.1 eV/atom` criterion leaves the old-protocol S.U.N. count at 1. With the provisional element rule, old MatterSim Stable/Novel/Unique plus both property constraints produce **0 legacy-protocol diagnostic S.U.N.P.@8**: the one prior S.U.N. candidate CaCl₆ has only 2.33 GPa MatterSim bulk modulus, below 200 GPa. This is a diagnostic only, not the strict V3 score.

Strict CHGNet and MatterSim S.U.N.P.@8 are **unavailable (null)** because a model-consistent set of competing-phase reference energies and matching correction/energy convention is not present. Do not combine CHGNet candidate energies or MatterSim candidate energies with DFT/TRI2024 hull entries and call that same-model stability. The current 1.0 legacy S.U.N. label is preserved in output columns and prior artifacts remain unchanged.

## CPU checks and commands

V3 unit tests: 7 passed. Whole CPU suite: 93 passed, 23 existing upstream/deprecation warnings, no failures.

```bash
cd ~/gxq/5040/AIST5040-Materials-Agent
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python -m pytest -q tests
```

Calibration command:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=src \
  ../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.cli calibrate \
  --device cuda:0 --output-dir results/benchmark_v3_calibration_20261127
```

Existing-run evaluation command:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=src \
  ../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.cli evaluate \
  --run-dir results/gpt_v2_real_dev_20261120_130436 \
  --output-dir results/gpt_v2_real_dev_20261120_130436/benchmark_v3_20261127 \
  --checkpoint results/mattersim_assets/mattersim-v1.0.0-1M.pth \
  --reference results/mattersim_assets/reference_TRI2024correction.gz --device cuda:0
```

## Remaining blockers before Benchmark V3 is scientifically complete

1. Confirm or replace the provisional element lists with the project owners' authoritative whitelist/blacklist.
2. Obtain compatible reference phase structures and energy calculations for CHGNet and MatterSim separately, using each model's energy convention, or define a scientifically justified common reference protocol. Recompute each model's hull and novelty corpus as needed; MatterSim's current DFT/TRI2024 hull remains a separate legacy metric.
3. Retrieve primary-source TiC and TiN EOS calibration references; ideally enlarge validation with structures spanning the 200 GPa decision boundary. Current successful 5/5 classification agreement has no near-threshold sample.
4. Freeze the final element policy, energy references/corrections, novelty corpus, and EOS tolerances before a new confirmatory candidate pool is evaluated.

No MatterGen integration, candidate generation, V2 modification, new API calls, or selection-policy changes were made in this task.
