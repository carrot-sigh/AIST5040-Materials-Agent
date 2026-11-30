# Phase 2.1 — bounded reference remediation and cross-system high-K pilot

Status: provisional; no elemental-policy approval or benchmark freeze. The existing EXP-002 report, summary, candidate records and configuration were read before implementation. Existing working-tree changes and the frozen GPT V2 implementation were preserved. No GPT calls, new training, formal baselines, or commits/pushes.

## Predeclared shared reference policy

Both B-C-Ti and B-C-V use the same pinned Alex-MP/TRI2024 structure corpus and model checkpoints as EXP-002. Corrected DFT energies select reference-priority/sensitivity subsets only. Convex hulls use raw **total eV** independently from each model. No DFT correction is applied to ML predictions.

The priority distances are recomputed from DFT-energy metadata over the complete available local subsystem corpus, not asserted to be globally complete DFT hull distances. Original upstream entry metadata and adjustments remain separately traceable in the audits.

Keep all reference structures with <=64 atoms. Pool the >64-atom references across the two declared systems, deduplicate by exact decorated structure hash, then select at most 20 by ascending DFT hull distance, atom count, reference ID. Compute each selected large structure once per model with 300-step FIRE/FrechetCellFilter, fmax=0.03 eV/Å: **40 model-specific large-reference calculations maximum across both systems**. No retry is permitted for a failed large structure. This union priority is based on reference data, not generated candidate labels.

For failed <=64-atom references, allow exactly one separate 900-step attempt, from the **original reference structure**, using the same force/filter/optimizer/model/energy convention. The 15 original EXP-002 failures are the audited remediation set. B/C retries are reused by EXP-003; a newly failed V-containing small reference receives the same one-retry rule. Failed 900-step results are final for this phase. Original 300-step records are never overwritten. Larger step limits are different cache keys.

The global union contains 22 large structures. The declared budget retains 20 and omits two high-DFT carbon polymorphs: `mp-1197903-GGA` (80 atoms, 1.566139 eV/atom) and `mp-1182684-GGA` (80 atoms, 1.698018 eV/atom). High DFT distance is a priority signal, not proof that ML reference energies are irrelevant. Both systems retain **137/139** structures; B-C-Ti has 119 small +18 large, B-C-V has 122 small +15 large. All seven subsystems and elemental terminals have indexed structures before physical calculations.

The original 15 failures all stopped unconverged at 300 steps. Final force/filter-force/stress snapshots, original DFT metadata, composition, atom count, original/retry cache keys and actual optimization steps are in the completed audit. Several have atomic forces below threshold but cell-filter forces above threshold; no unverified physical failure explanation is asserted.

The preflight estimate was roughly 5–20 minutes for remediation plus additional V-reference work. Both RTX 5090 GPUs were idle before execution. Reference and candidate calculations use GPU 0; EXP-003 generation uses GPU 1 while reference remediation runs. Stage wall sums therefore are **not elapsed end-to-end time** or GPU kernel time. GPU compute seconds remain null.

## Scientific safeguards

An explicit hull option permits **only** the declared 300/900 optimization stopping-cap variation. Actual calculation identities and keys remain unchanged in records. All other identity fields (checkpoint, model, force criterion, optimizer, cell filter, energy convention, dataset version) must agree. Default callers still require exact identity equality.

Adding reference phases can only lower a fixed reference hull at fixed candidate energy. A signed distance lower bound >=0.1 eV/atom therefore rejects near-hull eligibility even if reference calculations are missing. A lower bound below threshold does not establish stability when references remain absent or unconverged. Filtering to common-successful or model-successful sets does not erase known omissions. Neither an approximate local hull nor its finite result proves full thermodynamic reference completeness.

EXP-002 candidates and EOS are reused without new candidate calculations. Its comparison covers original references, remediated original subset, expanded attempted subset, common-successful IDs across models, and each model's all-successful set, always with independent model energies.

EXP-003 repeats the existing 16->4 protocol: B-C-V, official `chemical_system_energy_above_hull`, conditioned hull .05 eV/atom, guidance 2.0, seed 42. Exact system-set equality, element/structure validity, deduplication and CHGNet original-CIF SPE hull ranking precede selection. Four fixed candidate IDs are saved before candidate MatterSim evaluation. Each model independently relaxes the same original generated CIF. Seven-point EOS (.94–1.06 V0), strict hull <.1, strict K>200 GPa and StructureMatcher settings remain unchanged. Failed attempts consume slots without replacement.

## Elemental-policy review

The proposed allowed set is unchanged (46 elements):

Al, B, Ba, Bi, Br, C, Ca, Cl, Co, Cr, Cs, Cu, F, Fe, Ga, Ge, H, Hf, I, In, K, Li, Mg, Mn, Mo, N, Na, Nb, Ni, O, P, Rb, Re, S, Sb, Se, Si, Sn, Sr, Ta, Te, Ti, V, W, Zn, Zr.

Explicit allowed/forbidden sets and per-element uncertainty annotations are exported to `configs/benchmark-phase21-elements-reviewed-proposal.json`. No outcome-based additions/removals were made. All allowed elements occur in the locally inspected MatterGen sampling mask. CHGNet architecture acceptance and the MatterSim paper's first-89-element domain are broad input/domain evidence, **not checkpoint-specific quantitative training-coverage validation**. Existing environment audit sources are retained with hashes. The original course-project proposal document was not present in the repository; exact fidelity to its designated blacklist remains unverified. Owner approval remains required.

## Deterministic physical-feedback prototype

`diagnostic_feedback.py` takes only actual CHGNet candidate rows and verifies both outer backend labels and the stored model identity. It exports scalar counts, pass rates with explicit valid denominators, hull-distance and valid-EOS bulk-modulus statistics, missing counts, successes/failures and three-state S.U.N.P. counts. Empty/missing statistics remain null.

Diagnostic output contains exactly the same scalar object plus candidate formulas/compositions, competing phases with coefficient convention, verified novelty-collision reference IDs, EOS quality, recorded failure modes, and hull-version/coverage uncertainties. A lower-bound instability rejection and a missing stability result have different labels. There are no speculative microscopic explanations. MatterSim records are rejected, and no GPT API or closed-loop search consumes these artifacts in this phase.

## Code changes

- New `evaluation/v3/remediation_pilot.py`: bounded audit/plan, immutable retry/cache orchestration, updated EXP-002 hull interpretation using reused EOS.
- New `evaluation/v3/diagnostic_feedback.py`: deterministic CHGNet-only scalar/diagnostic feedback.
- New `evaluation/v3/phase21_report.py`: CPU-only completed audits, cross-system tables, novelty replay, source preservation verification.
- Minimal compatible changes to `local_hull.py`: opt-in step-cap compatibility only.
- Minimal compatible changes to `discovery_pilot.py`: propagate declared step policy and count omitted references as unknown; optional generation ID prefix.
- Minimal compatible changes to `tools/mattergen_conditioned.py`: configurable safe ID prefix, default still `exp002`.
- New `configs/exp003-high-k-pilot.json`, reviewed proposed elemental configuration, `tests/test_phase21_remediation.py`, this report.

## Reproduction

Use a **new** output directory for a new experiment, and the persistent V3.1 cache. The actual directory is `results/phase21_20261127`. `prepare` performs a pinned CPU-only B-C-V extraction if its preflight manifest does not already exist, audits original failures/exclusions, saves preservation hashes, and declares the shared budget before physical execution. Never rerun generation to inspect existing results.

```bash
cd ~/gxq/5040/AIST5040-Materials-Agent
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python -m pytest -q tests

CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python \
  -m materials_agent.evaluation.v3.remediation_pilot --stage prepare --output-dir results/phase21_new

# Execute the already prepared bounded reference plan into its new experiment stage
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=src \
../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.remediation_pilot \
  --stage references --experiment exp002r --output-dir results/phase21_new

# Recompute original candidate hulls only; no new candidate relaxations or EOS
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python \
  -m materials_agent.evaluation.v3.remediation_pilot --stage recompute --output-dir results/phase21_new

# After reference remediation, apply the same shared plan to V-B-C (reuses caches)
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=src \
../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.remediation_pilot \
  --stage references --experiment exp003 --output-dir results/phase21_new

# Actual generation used --stage generate with the already pinned checkpoint cache.
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=src \
../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.discovery_pilot \
  --stage generate --config configs/exp003-high-k-pilot.json --output-dir results/phase21_new/exp003 \
  --checkpoint-dir /home/user/.cache/huggingface/hub/models--microsoft--mattergen/snapshots/5244495dd9a979ff71abc7548a0b14b9deb0069a/checkpoints/chemical_system_energy_above_hull \
  --chgnet-checkpoint ../.venvs/mattergen/lib/python3.10/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar

CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=src \
../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.discovery_pilot \
  --stage evaluate --config configs/exp003-high-k-pilot.json --output-dir results/phase21_new/exp003 \
  --chgnet-checkpoint ../.venvs/mattergen/lib/python3.10/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar

CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python \
  -m materials_agent.evaluation.v3.discovery_pilot --stage validate \
  --config configs/exp003-high-k-pilot.json --output-dir results/phase21_new/exp003 \
  --chgnet-checkpoint ../.venvs/mattergen/lib/python3.10/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar

CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python \
  -m materials_agent.evaluation.v3.phase21_report --output-dir results/phase21_new
```

Completed-stage artifacts refuse replacement. Completed valid and final failed cache entries can be replayed without another physical attempt. An externally interrupted calculation without a saved result needs a separate attempt audit before resuming; no such interruption occurred here. Source/checkpoint versions and original historical hashes are preserved in the experiment artifacts.

## Completed physical results

Original 15 model-specific retries: **9 converged, 6 remained unconverged** (CHGNet 6/8, MatterSim 3/7). No further retry was launched. Large-cell budget: **40/40** attempts, CHGNet 13/20 and MatterSim 14/20 successful. One new 32-atom VC3 reference (`mp-1178822-GGA`) needed the same single retry in EXP-003 MatterSim and converged in 349 steps. This is separate from the original 15.

All included references: B-C-Ti CHGNet **128/137**, MatterSim **127/137**; B-C-V CHGNet **128/137**, MatterSim **127/137**. Two uncomputed structures per system plus remaining unsuccessful calculations leave 11/12 missing required reference results. This is improved coverage, not a complete thermodynamic hull. Shared common-successful B-C-Ti set: **125 IDs**. The two newly evaluated V large structures are V3B100 (103 atoms, `mp-1216517-GGA`) and V2(B24C)3 (154 atoms, `mp-1217011-GGA`); both enter the CHGNet local-hull stable-reference list. An atom cap alone would have omitted them.

The original/remediated-original/expanded/common-successful/model-successful EXP-002 hull-distance comparisons are identical for all four candidates at recorded precision; candidate EOS and relaxations were reused without new candidate physics. Ti2BC remains stability-unresolved and non-novel, with collision ID `msft-2023070301114918348462099103-GGA`; the other three remain conservative near-hull rejections.

| Experiment | Model | Reference successes | Candidate relaxations | Valid EOS | Novel | K>200 GPa | Hits / non-hits / unresolved |
|---|---|---:|---:|---:|---:|---:|---|
| exp002 | chgnet | 111/119 | 4/4 | 4/4 | 3/4 | 2/4 | 0 / 4 / 0 |
| exp002 | mattersim | 112/119 | 4/4 | 4/4 | 3/4 | 1/4 | 0 / 4 / 0 |
| exp002r | chgnet | 128/137 | 4/4 | 4/4 | 3/4 | 2/4 | 0 / 4 / 0 |
| exp002r | mattersim | 127/137 | 4/4 | 4/4 | 3/4 | 1/4 | 0 / 4 / 0 |
| exp003 | chgnet | 128/137 | 4/4 | 4/4 | 4/4 | 4/4 | 0 / 4 / 0 |
| exp003 | mattersim | 127/137 | 4/4 | 4/4 | 4/4 | 4/4 | 0 / 4 / 0 |

EXP-003 generated **16/16** structures; exact B-C-V adherence **15/16**, elemental pass **16/16**, structural validity **16/16**. All 15 compliant structures are unique at prescreening, versus 14 eligible in EXP-002. All 15 CHGNet SPE attempts succeeded; the fixed top four received independent original-CIF relaxations in each model. All **8/8 candidate relaxations, 8/8 EOS fits and 56/56 volume convergence checks** succeeded. No replacement candidates or threshold changes were used.

| Selected candidate | Formula | CHGNet hull lower bound (eV/atom) | MatterSim hull lower bound | CHGNet K (GPa) | MatterSim K |
|---|---|---:|---:|---:|---:|
| exp003_004-8e1cb563ae03 | V6BC3 | 0.103125 | 0.173707 | 293.533 | 257.472 |
| exp003_013-4271360edf29 | V9(B3C2)2 | 0.130944 | 0.283584 | 257.818 | 241.102 |
| exp003_008-93f0cffc4d51 | V6BC5 | 0.135898 | 0.132857 | 281.355 | 304.697 |
| exp003_014-77ce906b1df5 | V2B2C | 0.140683 | 0.266489 | 247.537 | 246.900 |

All eight model-specific rows are element-compliant, valid-EOS, unique and reference-novel, but their hull-distance lower bounds exceed .1 eV/atom. Therefore both models have **0 confirmed hits, 4 conclusive non-hits, 0 unresolved potential hits** under the provisional protocol. CHGNet V6BC3 is only 0.003125 eV/atom above the threshold; this is a model/protocol classification, not proof of real-world thermodynamic instability within model uncertainty. Bulk-modulus ranges are CHGNet 247.537–293.533 GPa and MatterSim 241.102–304.697 GPa. The observed failure bottleneck here is the recorded near-hull criterion, not low K; no microscopic mechanism is inferred.

Candidate decompositions with exact phase IDs, atomic fractions and formula-units-per-cell are in the candidate CSV/JSON; EXP-003 mass balance and stable-reference self-hull checks passed. Full DFT-nested sensitivity and EXP-002 reference-set comparisons are exported as CSV. Unchanged EXP-002 distances do not establish that the remaining missing references are harmless in other compositions.

## Actual costs, cache and regression results

New reference attempts **136**: 116 converged and 20 failed/unconverged attempts (including initial attempts later rescued by a retry). This consists of 15 original retries, 40 large-cell attempts across both systems, 80 new V-specific small-cell initial attempts and one V-specific retry. Candidate work adds 8 equilibrium relaxations, 56 fixed-volume EOS optimizations and 15 SPE evaluations. These are categories of calculations, not counts of individual neural-network force evaluations.

| Instrumented stage | Wall seconds |
|---|---:|
| EXP-002R reference stage | 642.950 |
| EXP-003 reference stage | 74.102 |
| EXP-003 generation | 94.710 |
| EXP-003 candidate evaluation | 32.224 |

Stage-wall sum **843.985 s (14.07 min)**; generation overlapped remediation on the other GPU, so this is not end-to-end elapsed time. EXP-003 SPE screening was 0.620 s within its evaluation stage. GPU kernel time/peak VRAM were not instrumented and remain null. No assets were downloaded and no API calls were made in this phase.

EXP-002R CHGNet/MatterSim reused 119/119 original base reference records respectively (failed ones are final only after the separate controlled retry). EXP-003 reused 103/102 attempt records; its new reference attempts were 42/43. A CPU-only no-calculator replay verified **390 unique cache records** (successful and final failed reference attempts plus candidate equilibria) without any new physics. Scalar and diagnostic feedback regenerated identically from the actual CHGNet records. Their scalar objects are exactly equal.

**127 CPU tests passed, 0 failed, 0 skipped, 30 dependency warnings**, including all previous 117 plus ten Phase 2.1 tests. These cover the shared global priority/budget, deterministic deduplication, one separate-key retry and no repeated failure computation, large-reference no-retry rule, identity/force/model isolation, safe candidate-ID prefixes, scalar/diagnostic consistency, explicit missing values, coverage versus lower-bound rejection, and rejection of MatterSim feedback. The frozen V2 regression passed; **53 existing experiment/source files** passed hash preservation checks.

## Delivered artifacts and stopping point

All new results are under `results/phase21_20261127/`: `reference_plan.json`, initial/completed failure and excluded-reference audits, `exp002r/` updated reference and candidate hull records, `exp003/generation/` all raw ZIP/EXTXYZ/CIFs and rejection records, `exp003/evaluation_validated/` candidate CSV/JSON, and `reports/experiment_summary.json`, `cross_system_comparison.csv`, `execution_costs.json`, sensitivity CSVs, elemental review and preservation/test records. Model-specific retry and large-cell results remain in the resumable V3.1 cache with actual calculation identities.

Actual feedback: `reports/exp002r/scalar_feedback.json`, `reports/exp002r/diagnostic_feedback.json`, `reports/exp003/scalar_feedback.json`, `reports/exp003/diagnostic_feedback.json`. Novelty collisions were replayed against the pinned full corpus using CHGNet-relaxed structures only. MatterSim labels are absent from feedback.

Stop after EXP-003. The pipeline is operational across two chemical systems, but this small sample does not establish statistical generalization or search efficiency. Keep the development action pool at the **two audited systems** initially. Conditional next candidates are Ti-B-N and V-B-N to test replacing C with N while retaining Ti/V; they require independent domain/reference-count audits before any authorized run. Expanding to a four-system pilot pool is a recommendation to validate, not a finalized optimum. No evidence here justifies freezing a larger final action pool.

Freeze only after owner approval of the elemental policy/original proposal fidelity, an explicit accepted reference-selection/failed-reference policy, documented model-domain uncertainty, pinned corpus/novelty/uniqueness and cache protocols, independent-pool repeatability checks, and treatment of cross-model discrepancies/near-threshold uncertainty. Remaining unconverged/omitted phases cannot be silently discarded to produce positive Stable labels. No further retries, new systems, large-scale experiments or GPT closed loop were launched.
