# Phase 3D: real 64 → 8 comparison

Output: `results/phase3d.nL3104/`. Seed 42. Existing Fixed relaxations reused; 16 new CHGNet GPU relaxations and 24 MatterSim CPU relaxations executed successfully. No API calls, downloads, regenerated candidates, strategy changes, commits or pushes. Existing uncommitted work preserved.

## Protocol and verification

- Same 64 candidate IDs and input CIF hashes. Random/Classical manifests are identical, including geometry-v1 and initial maximum forces; shared budget 8 including failures. All 16 newly selected IDs are distinct within each run, all force converged, zero invalid decisions and zero failures.
- Frozen protocol before benchmark labels: `comparison_protocol.json`; source code hashes verified unchanged after all runs. Classical exploration 0.5, seed 42, no tuning using benchmark labels. Random remains uniform and ignores supplied descriptors/forces. Coverage audit is not passed to planners.
- CHGNet 0.4.2, CUDA device 0, fmax=0.05 eV/Å, max_steps=500, relax_cell=True; original generated CIF is the relaxation source. Fixed has the same recorded settings. The historical Fixed ranking consumed initial forces; geometry extraction was not part of that run and its immutable force-ranking policy does not consume geometry.
- MatterSim 1.1.2 CPU, same pinned v1.0.0-1M checkpoint and TRI2024 reference hashes as Phase 3C; reference archive internal name TRI2024correction, 845,997 entries. Benchmark starts from CHGNet-relaxed CIF and performs an additional MatterSim relaxation for every selected candidate.
- Official MatterGen TRI110Compatibility2024 correction and EnergyMetricsCapability; stable iff reference-relative hull distance <=0.1 eV/atom. Existing reference adjustments preserved, no double correction. A finite result does not certify exhaustive competing phases or experimental thermodynamic stability.
- Unique: first representative in attempt order within each method, StructureMatcher ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True, attempt_supercell=False, allow_subset=False. Novel: no matched structure with same reduced formula in the pinned reference corpus; this is corpus-relative novelty.
- S.U.N.@8 is an intersection count, not a percentage. Failed attempts would consume K and not count as discoveries. All current components are computable under this pinned-reference protocol, with incomplete coverage flagged separately.
- 81 CPU tests passed (23 upstream warnings, 3.20 seconds). Saved-observation replay reproduces both complete 8-step selection sequences without any physics or benchmark labels. All 24 source/evaluated CIF hashes and finite hull/energy results verified; all evaluation error logs empty. See `verification.json`.

## Results

| Method | Attempts | Force converged | Stable | Stable rate | Unique | Novel | S.U.N.@8 | Selected with missing subsystems |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | 8 | 8 | 6 | 75.0% | 8 | 2 | 0 | 0 |
| random | 8 | 8 | 5 | 62.5% | 8 | 4 | 2 | 1 |
| classical | 8 | 8 | 7 | 87.5% | 8 | 5 | 4 | 2 |

These are one-seed exploratory results, not statistical evidence of superiority. Fixed zero S.U.N. is a computed zero: its two Novel candidates are above the stability threshold.

## Fixed per-candidate results

All eight are Unique and have no known missing nonempty subsystems. Finite reference coverage still does not establish phase completeness.

| Candidate | Formula | Hull distance (eV/atom) | Stable | Novel | S.U.N. |
|---|---|---:|---|---|---|
| gen_56-8428c1213ba7 | ZrNbOsRu | 0.065724370 | True | False | False |
| gen_12-569f4de39f2f | BiPdPt2 | 0.020451409 | True | False | False |
| gen_55-306289fa612e | CaPrCu2 | 0.064145356 | True | False | False |
| gen_23-b777dac96b3b | SrCdHgPd | 0.157941645 | False | True | False |
| gen_13-ecc73f7c086f | TbAs | -0.000439579 | True | False | False |
| gen_29-a5b3033d048e | DyCdHgPd | 0.056732884 | True | False | False |
| gen_39-1ae3991ace71 | Na2LiSbTe4 | 0.151369919 | False | True | False |
| gen_37-3721544830e6 | Ho3AgN | 0.096415348 | True | False | False |

The small negative TbAs hull distance is preserved from the official reference-relative calculation, not clamped or replaced with zero.

## Coverage audit

All 64 candidates have finite-energy elemental endpoints (69 distinct elements). Of 432 distinct required nonempty chemical subsystems, 410 have entries and 22 are missing. 51 candidates have no known missing subsystem; 13 have incomplete reference coverage. `candidate_reference_coverage.csv` and `.json` list every candidate, subsystem counts, missing subsystems, phase counts and original CIF SHA256. Scientific completeness is null for every candidate; an empty missing list is not proof of completeness. No candidate was removed or reprioritized using this audit.

| Candidate | Formula | Missing subsystems |
|---|---|---|
| gen_11-4415a951b3a2 | Rb3Dy2TmSe6 | Dy-Rb-Tm |
| gen_19-45e4a195cacb | Tl3Ag(MoO4)2 | Ag-Mo, Mo-Tl, Ag-Mo-Tl |
| gen_2-41df0e5b33ab | Ba6HgPdCl2 | Ba-Cl-Hg-Pd |
| gen_24-f5d74a9d92fe | Nd2Sm2CN2 | C-N-Nd-Sm |
| gen_26-1cadf64b558d | LiVSnBr6 | Li-V, Br-Sn-V |
| gen_31-e0ee58afeb60 | SrTb(NiP)2 | P-Sr-Tb |
| gen_4-f4fca6bcaa8a | Pr2SmNbN4 | Nb-Sm, Nb-Pr-Sm |
| gen_44-13a83368d298 | BaTbAlNiO5 | Al-Ba-Tb, Ba-Ni-Tb, Al-Ba-Ni-Tb, Al-Ba-Ni-O-Tb |
| gen_47-1ca1099ba160 | CaHoHgPt | Ca-Hg-Ho-Pt |
| gen_53-a5fcbdb4824c | KTiCuSe3 | Cu-K-Ti |
| gen_60-64581e48fffe | Cd2CoSi | Cd-Co, Cd-Si, Cd-Co-Si |
| gen_7-01a3ad249ad3 | Zr3B6HRu8 | B-H-Ru-Zr |
| gen_9-e3627512f19e | Sr2YbSbO6 | Sb-Sr-Yb |

Selected incomplete cases: Random Nd2Sm2CN2 (missing C-N-Nd-Sm) contributes one of its two protocol S.U.N. discoveries; Classical Sr2YbSbO6 (missing Sb-Sr-Yb) and Rb3Dy2TmSe6 (missing Dy-Rb-Tm) are not Novel and do not contribute S.U.N. The Nd2Sm2CN2 Novel flag also reflects absence of that full chemical system in the corpus, so its discovery claim needs particular caution. Values remain reference-relative; no alternate threshold or post-hoc exclusion was introduced. Missing coverage is not a failed calculation. Additional competing phases can change hull distances and corpus expansion can change Novel.

All 24 results joined to per-candidate coverage are in `selected_candidate_results_with_coverage.csv`; all per-attempt curves are in each `*_benchmark/metrics_by_budget.csv`.

## Timing and costs

| Method | Comparable selection runtime (s) | CHGNet relaxation helper wall (s) | Benchmark runtime (s) | Benchmark setup (s) | MatterSim evaluation wall (s) |
|---|---:|---:|---:|---:|---:|
| fixed | null | 1.965 | 17.930 | 10.965 | 4.316 |
| random | 4.140 | 3.083 | 19.625 | 10.990 | 5.711 |
| classical | 4.100 | 3.032 | 20.827 | 10.982 | 7.518 |

- Historical Fixed total runtime 159.959104 s includes MatterGen generation: fixed_screening.py starts its timer before `_prepare_generated`, and the recorded config has generate_count=64 with generated archive present. It also includes validation/deduplication, CHGNet model loading, screening, relaxations and writing screening.csv. Screening + relaxation helper sums are only 3.234158 s; the remaining 156.724946 s cannot be assigned to individual phases from existing logs. Fixed selection-only wall time is null. Do not treat 159.96 versus 4.1 as a strategy speed comparison or subtract an invented generation time.
- Random/Classical runtime excludes pool loading/geometry extraction; extraction was respectively 0.096171/0.095762 s. Their external process wall times were 5.921990/5.870009 s. Fixed external process timing is unavailable. Selection runtimes include lazy CHGNet loading, but separate model initialization and GPU kernel time are not instrumented (null). Helper times are wall times, not GPU time.
- Every method is logically charged the same 64 historical screening calls, 1.268924958 s of recorded single-point helper wall time. This Phase executed zero new screening calls; all three reused the same existing screening information. Historical shared computation is physically executed once, not 3×64 new calls. No fresh screening compute is hidden or charged as free. Random ignores these values despite receiving them.
- Benchmark external process wall: Fixed 19.334830 s, Random 20.986648 s, Classical 22.238115 s. Benchmark runtimes above exclude some interpreter/import/cleanup overhead; setup is predominantly reference loading and is not a separately measured model initialization time. MatterSim evaluation includes the official helper and possible model loading, not GPU kernel time. Each method has 8 fresh benchmark relaxations, no benchmark cache reuse. Overlapping candidates were independently benchmarked.
- All API calls and API costs this Phase are zero. GPU compute seconds, hardware monetary cost and separate model initialization seconds are null. Benchmark cost is kept separate from selection; see comparison.csv/json and each *_process.json for commands, wall clocks and device/thread environment.
- Initial resource check: GPU0 RTX5090 15/32607 MiB, GPU1 142/32607 MiB, both utilization 0%; available RAM about54GiB and disk about157GB. Workload estimate was16CHGNet GPU attempts and up to24CPU MatterSim evaluations. Actual counts matched. No full256→32 run.

## GPT fairness preparation

Existing `results/gpt_geometry.bliLKG/chgnet_full` used real OpenAIPlanner and real CHGNet, same pool IDs/hashes, geometry-v1 and budget8; it hid initial force and charged zero historical screening calls. It is excluded from the primary table. Alias gpt-4.1-mini returned gpt-4.1-mini-2025-04-14; 92,936 input +977 output=93,913 tokens. Configured-rate estimate $0.0387376; invoice-confirmed actual billing is null. This Phase made no paid calls.

A future matched run must enable initial-force visibility and account for the same64 historical calls, while preserving geometry, budget and CHGNet settings. `gpt_fairness.json` records the exact differences. The following command is prepared only; it was not run and requires paid API authorization. Credentials remain in the existing ignored .env, loaded by the existing entry point. The model snapshot and rates below reproduce the prior configuration, not a claim about current account pricing.

```bash
cd ~/gxq/5040/AIST5040-Materials-Agent
OPENAI_MODEL=gpt-4.1-mini-2025-04-14 \
OPENAI_PROXY_URL=http://127.0.0.1:17897 \
OPENAI_INPUT_PRICE_PER_1M=0.4 OPENAI_OUTPUT_PRICE_PER_1M=1.6 \
OPENAI_CACHED_INPUT_PRICE_PER_1M=0.1 \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src \
../.venvs/mattergen/bin/python -m materials_agent.agent.openai_experiment \
  --candidate-dir results/fixed_v0/candidate_pool \
  --screening-csv results/fixed_v0/screening.csv \
  --include-structure-features --allow-initial-max-force \
  --chgnet --device cuda:0 --seed 42 --budget 8 \
  --output-dir results/gpt_phase3d_matched_seed42_NEW
```

## Reproduce

Run from the existing repo/environment; assets are local, no downloads are needed. Full reproduction reuses Fixed CHGNet CIFs and executes16newCHGNet +24MatterSim evaluations into a new directory, with no API calls:

```bash
cd ~/gxq/5040/AIST5040-Materials-Agent
bash results/phase3d.nL3104/reproduce.sh
```

The wrapper copies the audit/run/report scripts to a fresh directory. Each exact subprocess command and nonsecret environment is recorded in `*_process.json`. It refuses to overwrite existing stage outputs. For a standalone Random run:

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=src \
../.venvs/mattergen/bin/python -m materials_agent.baselines.experiment \
  --method random --physics chgnet --device cuda:0 --fmax .05 --max-steps 500 \
  --candidate-dir results/fixed_v0/candidate_pool --screening-csv results/fixed_v0/screening.csv \
  --candidate-count 64 --budget 8 --seed 42 --include-structure-features \
  --allow-initial-max-force --output-dir results/random_phase3d_seed42_NEW
```

Replace `--method random` by `--method classical` and use a different fresh output directory for Classical; default exploration stays0.5. Full benchmark commands are recorded verbatim in fixed_benchmark_process.json, random_benchmark_process.json and classical_benchmark_process.json. CPU verification:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONPATH=src ../.venvs/mattergen/bin/python -m pytest -q tests
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python results/phase3d.nL3104/finalize.py
```

CPU replay consumes saved CHGNet observations only, no new model evaluation. It reproduces decisions conditional on these observations; bitwise reproducibility of fresh GPU floating-point trajectories is not guaranteed.

## Next scientific steps

Authorize a matched GPT run and benchmark its eight structures with the same pinned configuration; then expand to prespecified multiple seeds with uncertainty estimates. Resolve/reference-audit the missing subsystems before stronger thermodynamic claims, especially Random Nd2Sm2CN2. Do not tune Classical or change reference/matcher settings in response to these outcomes. The full256→32experiment remains unstarted.
