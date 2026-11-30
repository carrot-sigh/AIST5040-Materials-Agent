# EXP-002 — MatterGen conditional high-K discovery pilot

Date: 2026-11-27. Status: **completed real development pilot; benchmark and elemental policy remain provisional**.

## Repository and environment audit

The existing V3.1 report, extraction/cache/hull modules, V3 EOS, shared Candidate contract, prior MatterGen wrapper and installed upstream interfaces were inspected before implementation. The previous `tools/mattergen.py` unconditional wrapper remains unchanged. Frozen GPT V2 prompts, planner and entry points remain unchanged, verified by their existing SHA256 regression test. Existing working-tree changes were preserved. No GPT APIs, new training, multi-round agents, baseline experiments, commits or pushes were used.

Python 3.10.20; mattergen 1.0.3, chgnet 0.4.2 with pinned 0.3.0 weights, mattersim 1.1.2, pymatgen 2024.10.29, ASE 3.25.0 and PyTorch 2.7.1+cu128. CUDA 12.8 advertises sm_120 support and the real generator and both calculators executed on GPU 0 (RTX 5090). Both GPUs were idle with >31 GiB free before launch. GPU kernel seconds and peak VRAM were not instrumented and remain null. Full versions, source commit and coverage notes: `results/exp002_20261127/environment_audit.json`.

The conditional checkpoint initially existed only as a 134-byte Git LFS pointer. The official Hugging Face artifact was fetched at immutable revision `5244495dd9a979ff71abc7548a0b14b9deb0069a` (562,814,862 bytes, download wall 16.92 s). SHA256 `50d4a51b109b178db98de82849d0ad14397b663526b2387caee3a643f27e326a` matches the local official repository LFS pin; config SHA256 `41dd8cdbeed13c13b2dcfa9d6657b79be3bf9c738bad75c57a6b40f9c948e73d`. Cached files were used through `--model_path`, with offline mode during generation. No scientific environment reinstall or large reference dataset download occurred.

## Element/training evidence and energy convention

The proposed policy in `configs/benchmark-v31-elements-proposed.json` is unchanged and unapproved. All 46 proposed allowed elements occur in MatterGen’s installed `SELECTED_ATOMIC_NUMBERS` sampling mask, including B/C/Ti. MatterGen’s official conditional sampler masks elements outside the requested chemical system; this does not guarantee that every requested element occurs, so exact adherence is checked afterward. See the [official MatterGen repository](https://github.com/microsoft/mattergen).

[MatterSim paper v1](https://arxiv.org/html/2405.04967v1) describes coverage of the first 89 elements; its [official model card](https://github.com/microsoft/mattersim/blob/main/MODEL_CARD.md) documents the released 1M checkpoint and training limitations. [CHGNet documentation](https://chgnet.lbl.gov/) identifies 0.3.0 as MPtrj-trained on MP trajectories with compatible training-energy corrections. Neither architectural embeddings nor this broad dataset description establish a complete quantitative per-element training-coverage table for the pinned checkpoint. B/C/Ti lie inside reported domains and were exercised by prior EOS calibration and this pilot, but element-specific accuracy is not guaranteed. Full supported-element verification remains a formal-freeze blocker.

References and candidates use each calculator’s own **raw total eV output**, including whatever convention is inherent in its training targets. No DFT/TRI corrections are reapplied and no CHGNet energy is mixed with MatterSim energy. DFT energies select sensitivity subsets only. Both models use identical documented ASE FIRE/FrechetCellFilter equilibrium settings (fmax .03 eV/Å, 300-step bound), and model-specific seven-point BM3 EOS from existing V3 modules.

## Implementation and frozen pilot configuration

New files: `src/materials_agent/tools/mattergen_conditioned.py`, `src/materials_agent/evaluation/v3/discovery_pilot.py`, `configs/exp002-high-k-pilot.json`, `tests/test_mattergen_integration.py`, and this report. Existing V3.1 scientific modules and frozen V2 are reused without modification.

The adapter calls the official `mattergen.scripts.generate` in a subprocess with a verified local checkpoint, B-C-Ti conditioning, target DFT hull 0.05 eV/atom, guidance 2.0, generation budget 16 and seed 42. Batch arithmetic generates exactly the requested budget, without ceiling-induced oversampling. The upstream 1000-step sampling configuration is retained. The trusted-checkpoint torch compatibility switch is scoped to this subprocess. Raw ZIP/EXTXYZ files, individual CIF bytes, numeric generation order, hash-based stable IDs, conditions, command, checkpoint/config hashes, errors and wall time are preserved. ZIP parsing never extracts arbitrary paths; malformed CIFs remain saved with errors.

Generation conditioning on DFT hull is a request to the pretrained model, not a measured CHGNet/MatterSim stability value. Seed 42 does not guarantee reproducibility across different hardware/software. There is no GPT planner or new autonomous search loop.

The fixed protocol is exact B/C/Ti composition-set equality, proposed element filtering, finite ordered positive-volume structures, pymatgen `is_valid(tol=.5 Å)`, then deterministic first-representative deduplication. StructureMatcher parameters remain ltol=.2, stol=.3, angle_tol=5°, primitive_cell=True, scale=True, attempt_supercell=False, allow_subset=False. No new structural-similarity Agent feature was introduced.

Eligible structures receive CHGNet original-CIF SPE energy and force evaluation. Ranking is ascending **signed SPE distance from the relaxed CHGNet reference hull**, with candidate-ID tie breaking. This is a static screening heuristic, not evidence of high bulk modulus or adaptation. Four IDs are fixed and hashed before candidate MatterSim evaluation. Both models independently relax exactly those original CIFs; MatterSim never receives a CHGNet-relaxed candidate as its starting structure. Four selected candidate slots correspond to four attempts per model; failed attempts do not trigger replacements.

## Bounded Ti–B–C reference coverage

Reference counts and workload were audited and reported before model calculations. Full Alex-MP/TRI2024 corpus version and hash are unchanged from V3.1. It provides **139 exact-unique structures** across all seven subsystems, including all elemental terminals. The largest cell has 240 atoms. The predeclared 64-atom cap retains **119** structures and excludes **20** larger records. No full Alex-MP computation was attempted.

| Subsystem | Full corpus | Retained ≤64 atoms | Excluded by cap |
|---|---:|---:|---:|
| B | 15 | 12 | 3 |
| B-C | 19 | 18 | 1 |
| B-C-Ti | 4 | 4 | 0 |
| B-Ti | 11 | 11 | 0 |
| C | 63 | 52 | 11 |
| C-Ti | 15 | 15 | 0 |
| Ti | 12 | 7 | 5 |

These exclusions are resource-limited coverage gaps, not failed calculations. The exact excluded IDs/formulas/sizes are in `reference_coverage_validated.json`. Subsystems having records does not establish a complete thermodynamic corpus. The protocol remains an approximate local hull.

Nested sets preserve all retained elemental polymorphs plus compounds satisfying the DFT selection cutoff. They contain **79 / 94 / 98 / 119** structures at DFT ≤0 / ≤0.1 / ≤0.2 / expanded-within-cap. The 20 excluded larger structures never enter these sets. Pilot estimates were several minutes to tens of minutes for up to 238 bounded reference attempts; measured reference-stage wall time was 304.40 seconds.

| Model | Successful refs | Unconverged refs | First-run cache hits | Model-stage wall (s) | Initialization (s) |
|---|---:|---:|---:|---:|---:|
| chgnet | 111 | 8 | 0 | 186.785 | 0.753 |
| mattersim | 112 | 7 | 0 | 106.701 | 1.279 |

Unconverged references are high-energy elemental polymorphs: 8 CHGNet (one B, seven C), 7 MatterSim (one B, six C). They remain unsuccessful cached records with errors, not usable PDEntry energies. Existing Ca-Cl cache entries do not match B-C-Ti structures, so first-pass reference hits were zero. Independent no-calculator replay hit all 238 reference and 8 candidate cache records, including explicitly unsuccessful reference records, with zero new physics calls.

## Generation and selection results

Actual generation: **16/16**, wall **93.65 s**. Chemical-system adherence **15/16 = 93.75%**; elemental pass **16/16 = 100%**; structural validity **16/16 = 100%**. One generated BC structure lacks Ti. Among the 15 chemically compliant valid structures, one is a StructureMatcher duplicate, leaving **14** eligible structures for 14 CHGNet SPE attempts; all 14 succeeded. Deduplication retention is 14/15 among compliant structures, 14/16 overall. SPE ranking wall time was **0.564 s**, excluding calculator initialization.

| Selection order | Candidate ID | Formula | Original SPE signed hull distance (eV/atom) |
|---|---|---|---:|
| 1 | exp002_010-a4f9d0e56ddc | Ti2BC | 0.006111 |
| 2 | exp002_015-bd2192e78b93 | Ti12B3C5 | 0.167382 |
| 3 | exp002_011-2970d3f9d3c6 | Ti3B3C4 | 0.223064 |
| 4 | exp002_007-6482005c305d | Ti7B2C5 | 0.223130 |

## Actual candidate evaluation

All **8/8 independent candidate equilibrium relaxations** and **8/8 EOS fits** succeeded; all 56 EOS volume points met convergence checks. The EOS module and quality thresholds were unchanged. The ~200 GPa classification is model-sensitive: Ti2BC is 196.38 GPa CHGNet versus 231.51 GPa MatterSim, while Ti7B2C5 is 212.91 versus 198.92 GPa. No threshold was changed to obtain a hit.

| Candidate | Model | Signed local hull distance (eV/atom) | K (GPa) | EOS | Unique | Novel | Final classification |
|---|---|---:|---:|---|---|---|---|
| exp002_010-a4f9d0e56ddc (Ti2BC) | chgnet | 0.000789 | 196.382 | success | True | False | non_hit |
| exp002_015-bd2192e78b93 (Ti12B3C5) | chgnet | 0.157479 | 139.523 | success | True | True | non_hit |
| exp002_011-2970d3f9d3c6 (Ti3B3C4) | chgnet | 0.204526 | 266.850 | success | True | True | non_hit |
| exp002_007-6482005c305d (Ti7B2C5) | chgnet | 0.217626 | 212.909 | success | True | True | non_hit |
| exp002_010-a4f9d0e56ddc (Ti2BC) | mattersim | 0.017710 | 231.507 | success | True | False | non_hit |
| exp002_015-bd2192e78b93 (Ti12B3C5) | mattersim | 0.152609 | 141.685 | success | True | True | non_hit |
| exp002_011-2970d3f9d3c6 (Ti3B3C4) | mattersim | 0.356308 | 190.178 | success | True | True | non_hit |
| exp002_007-6482005c305d (Ti7B2C5) | mattersim | 0.273070 | 198.921 | success | True | True | non_hit |

Novelty uses the complete unchanged reference corpus, filtered only by exact system/reduced formula before matching. Ti2BC has one matching-formula reference and matches it structurally for both models; the other three formulas have no entries in that corpus, giving Novel=True under this explicit corpus definition. This is database-relative novelty, not proof of universal novelty. Within-selected-run uniqueness is first representative in fixed selection order; all four are unique in both models.

Competing phases (atomic fraction coefficients and exact IDs are retained in candidate CSV/JSON; coefficients also include full formula units per candidate cell):

| Candidate formula | CHGNet competing phases | MatterSim competing phases |
|---|---|---|
| Ti2BC | Ti3 B4 [0.350000], Ti4 B4 [0.100000], Ti6 C5 [0.550000] | Ti4 B4 [0.300000], Ti6 C5 [0.550000], Ti1 B2 [0.150000] |
| Ti12B3C5 | Ti8 C4 [0.375000], Ti4 B4 [0.300000], Ti8 C5 [0.325000] | Ti4 B4 [0.300000], Ti6 C5 [0.137500], Ti2 C1 [0.562500] |
| Ti3B3C4 | Ti1 B2 [0.450000], C4 [0.250000], Ti1 C1 [0.300000] | Ti1 B2 [0.450000], C2 [0.250000], Ti1 C1 [0.300000] |
| Ti7B2C5 | Ti6 C5 [0.785714], Ti1 B2 [0.214286] | Ti6 C5 [0.785714], Ti1 B2 [0.214286] |

CPU postvalidation recomputed hull distances, checked every candidate decomposition against elemental mass balance, and checked model-stable reference phases lie on their own hull. Exact stable-reference checks are recorded in `evaluation_validated/summary.json`.

## Missing-reference interpretation: preserved raw outputs and conservative bounds

Raw `evaluation/` outputs are preserved. Initially the runner withheld every stability label because 8/7 reference calculations were incomplete, leaving two CHGNet candidates unresolved. A subsequent **CPU-only** validation writes separately to `evaluation_validated/` and applies a conservative, tested mathematical bound:

For a fixed candidate energy and unchanged valid reference energies, adding reference phases can only lower or preserve the convex hull. Therefore the computed signed distance on a subset is a **lower bound** on distance after adding the missing phases. If that lower bound is already ≥0.1 eV/atom, the candidate conclusively fails the near-hull condition even with missing phases. A value <0.1 never receives a positive stability label while required reference calculations remain unresolved. This does not claim global completeness or correctness of the underlying model.

Thus Ti12B3C5, Ti3B3C4 and Ti7B2C5 are conservative near-hull rejections for both models. Ti2BC remains stability-unresolved (0.00079 / 0.01771 eV/atom are diagnostics, not validated positive Stable labels), but it is conclusively non-novel. No unresolved candidate could still satisfy all S.U.N.P. components.

| Validated result | CHGNet | MatterSim |
|---|---:|---:|
| Confirmed provisional S.U.N.P. hits | 0 | 0 |
| Conclusive non-hits | 4 | 4 |
| Unresolved potential hits | 0 | 0 |
| Missing individual stability labels | 1 | 1 |
| Near-hull rejections from conservative bounds | 3 | 3 |
| Novelty rejections | 1 | 1 |
| Bulk-modulus rejections | 2 | 3 |
| Uniqueness rejections | 0 | 0 |

Counts overlap. This is a valid zero-hit **provisional pilot** result, not a formal frozen benchmark score or comparison against baselines.

## Reference sensitivity

| Candidate | Model | DFT ≤0 | DFT ≤0.1 | DFT ≤0.2 | Expanded within cap |
|---|---|---:|---:|---:|---:|
| Ti2BC | chgnet | 0.000789 | 0.000789 | 0.000789 | 0.000789 |
| Ti12B3C5 | chgnet | 0.146333 | 0.157479 | 0.157479 | 0.157479 |
| Ti3B3C4 | chgnet | 0.204526 | 0.204526 | 0.204526 | 0.204526 |
| Ti7B2C5 | chgnet | 0.217626 | 0.217626 | 0.217626 | 0.217626 |
| Ti2BC | mattersim | 0.017710 | 0.017710 | 0.017710 | 0.017710 |
| Ti12B3C5 | mattersim | 0.139958 | 0.152609 | 0.152609 | 0.152609 |
| Ti3B3C4 | mattersim | 0.356308 | 0.356308 | 0.356308 | 0.356308 |
| Ti7B2C5 | mattersim | 0.273070 | 0.273070 | 0.273070 | 0.273070 |

Ti12B3C5 shifts by about 0.011–0.013 eV/atom between the smallest and expanded subsets; other measured distances remain unchanged at shown precision. The diagnostic <0.1 classifications do not change across these sets. This limited sensitivity does **not** validate omitted >64-atom structures or unconverged polymorphs. Exact reference counts, model-stable IDs and decomposition changes are in `evaluation_validated/reference_sensitivity.csv`.

## Cost accounting and tests

New work: **238 reference equilibrium attempts** (223 converged, 15 unconverged), **14 CHGNet SPE screenings**, **8 candidate equilibrium attempts**, and **56 EOS fixed-volume samples**. Candidate budget is four distinct selected candidates evaluated independently by both models; the eight model-specific relaxations are not disguised as four physical calls. EOS samples and reference work are separate overheads.

Instrumented stage wall times: generation 93.65 s, reference stage 304.40 s, candidate evaluation stage 40.41 s; sum **438.46 s (~7.31 min)**. Stages exclude process import/startup, checkpoint download, development pauses, CPU postvalidation and tests. Candidate CHGNet stage was 18.87 s; MatterSim 9.75 s. Per-relaxation/point runtimes and initialization are recorded. These are wall times, **not GPU kernel seconds**. No inferred GPU timing or API cost is reported.

**117 CPU tests passed, 0 failed, 0 skipped, 30 dependency warnings**, 3.45 s (`cpu_tests_complete.log`): all previous 107 plus 10 new integration cases. Synthetic tests mock the generator/calculators and cover pinned-checkpoint checks, exact generation budget including non-divisible batches, output parsing/path safety, CIF preservation, invalid responses, deterministic IDs, chemical/element/structural filtering, duplicate handling, SPE budget/ties/failures, shared model-specific cache/hull/EOS compatibility, independent original inputs, failed attempts, and one-sided hull bounds. Frozen V2 verification continues to pass.

## Artifacts

- `configs/exp002-high-k-pilot.json`: provisional protocol and workload caps.
- `results/exp002_20261127/environment_audit.json`: environment/checkpoint/training evidence.
- `generation/raw/`, `generation/candidate_pool/`, `generation/candidate_manifest.json`, `generation/generation_metadata.json`: all generated outputs and provenance.
- `bounded_reference_manifest.json`, `reference_coverage_validated.json`, `chgnet_references.json`, `mattersim_references.json`: all selected/excluded/failed reference records and costs.
- `evaluation/`: immutable first-run screening, selected IDs, candidate outputs and initial conservative summary.
- `evaluation_validated/candidate_results.csv`, backend JSONs, `reference_sensitivity.csv`, `summary.json`: CPU-validated bounds, decompositions, EOS and final interpretation.
- `experiment_summary.json`: joined result/cost/test/blocker report.
- `results/reference_energy_cache_v31/`: persistent model-isolated reference/candidate JSON + relaxed CIF caches; keys include source structure, model/checkpoint, dataset and relaxation identity.

## Exact reproduction commands

Outputs must be new: generation/evaluation/validation refuse to replace existing stage directories, and reference-stage files also reject overwrites. The persistent energy cache is reused automatically. Re-running generation consumes generation compute again; do not rerun the completed generation merely to inspect it.

```bash
cd ~/gxq/5040/AIST5040-Materials-Agent
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python -m pytest -q tests

# Reproduce all stages into a new directory using the already downloaded official checkpoint
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=src \
../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.discovery_pilot \
  --stage all --config configs/exp002-high-k-pilot.json \
  --output-dir results/exp002_new_reproduction \
  --checkpoint-dir /home/user/.cache/huggingface/hub/models--microsoft--mattergen/snapshots/5244495dd9a979ff71abc7548a0b14b9deb0069a/checkpoints/chemical_system_energy_above_hull \
  --chgnet-checkpoint ../.venvs/mattergen/lib/python3.10/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar
```

The actual execution used separate `generate`, `references`, `evaluate`, then CPU-only `validate` stages, in that order, with the same configuration and `results/exp002_20261127`. For auditing already existing files without any physics, read `experiment_summary.json` and candidate CSV; a validate stage deliberately refuses to overwrite its existing output directory.

## Recommendation and remaining blockers

Stop at this pilot. The real end-to-end MatterGen→CHGNet screening→independent CHGNet/MatterSim hull/EOS workflow works, but it is **not ready for automatic expansion or formal freeze**. First investigate the 15 unconverged reference calculations, justify or expand the 64-atom reference cap and obtain owner approval of the elemental policy with stronger checkpoint-domain evidence. Positive discoveries will need complete computations within the declared local-reference protocol, with approximation clearly recorded. Ti2BC remains a useful reference/reproducibility control; its cross-model 200 GPa disagreement cautions against interpreting one-model borderline values as robust high-K discovery. A single 16→4 screening pilot establishes neither generalization nor selection efficiency.

After those checks, a separately authorized V-B-C pilot using a newly declared workload cap is reasonable. No V-B-C generation, large-scale search or baseline comparison was started.
