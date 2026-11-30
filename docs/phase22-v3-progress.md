# Phase 2.2 / Phase 3.0 development progress

This phase extends the existing provisional Benchmark V3.1, without changing frozen GPT V2, selection baselines, scientific calculators, EOS thresholds, StructureMatcher parameters or prior experiments. Original working-tree modifications were present and preserved. No model training, asset downloads, formal baseline experiments, commits or pushes are performed.

## Implemented modules

- `evaluation/v3/action_pool_pilot.py`: CPU extraction/audit of new chemical systems, reference-only bounded selection, persistent model-isolated cache reuse and existing single-retry orchestration. At most 150 included structures per system per model. All 19 distinct large structures in the newly admitted N-system union fit within the 20-structure allowance. Reused terminal/B/Ti/V/B-metal cache records are not recalculated. Existing Phase 2.1 remediation is not repeated.
- `evaluation/v3/search_reward.py`: configurable policy-independent dense reward with individual contributions and missing/failed semantics, plus separate operational and conservative S.U.N.P. endpoints. Existing conservative evaluator code is unchanged; the wrapper additionally prevents positive conservative labels for an explicitly absent indexed subsystem.
- `agent/prompts_v3.py`: one shared versioned chemical-system core prompt. Scalar/Diagnostic input JSON snapshots are the versioned variant specifications; the sole substantive addition is candidate-level diagnostic evidence.
- `agent/chemical_system_planner.py`: minimal Responses API policy using the existing official SDK/proxy client. Strict output schema and pool-membership validation, bounded context/output, at most two requests per variant, deterministic explicitly marked fallback, raw responses/config/token/latency/request hashes. A fallback cannot execute as a successful paired GPT experiment.
- `evaluation/v3/paired_search.py`: executable action pool with model-specific elemental/hull validation, isolated EXP-003 CHGNet feedback preparation, paired decisions saved before execution, matched new seed43, equal logical budgets, shared physical execution when action/seed/config coincide. No new N-pilot outcomes or MatterSim values are planner inputs.
- `evaluation/v3/chemical_search_report.py`: CPU-only common-reference and nested sensitivity, per-candidate dual-endpoint CSV, full novelty collision replay, actual CHGNet feedback/reward exports, paired comparison/costs and historical preservation verification.
- `tests/test_chemical_search_v3.py`: synthetic/mocked tests of dual endpoints, rewards, action-pool caps/terminals, invalid/failed/incomplete API responses, retry/fallback limits, budget guards, same-action validity, identical scalar evidence, shared physical/equal logical execution and fallback execution rejection.

The original V3.1 and Phase 2.1 scientific modules are imported directly rather than refactored. The initial new-source CPU suite passed 136 tests before real API calls; later additions strengthen execution/accounting regressions.

## Protocol, policy and scope

See `docs/phase22-v3-evaluation-protocol.md` for the predeclared scientific definitions, inclusion/exclusion/large-cell/retry policies, reward equation and uncertainty semantics. Element policy remains proposed, unchanged and pending owner approval; training-domain caveats and the absent authoritative proposal remain unresolved. Architecture acceptance does not establish per-element checkpoint accuracy.

The executable pool is B-C-Ti / B-C-V / B-N-Ti / B-N-V. The first two retain their Phase 2.1 manifests verbatim. Newly indexed counts are B-N-Ti=124, B-N-V=103, both below150. B-N-V has no ternary reference records; all elemental endpoints exist. Available lower-order phases permit a finite operational local hull, but not complete-reference stability claims. The reference/source manifests and successful model-specific cache keys are frozen **for this paired development replay**, not declared a formally approved benchmark.

Two development pilots use seed42. Paired next-round generation uses seed43 for both policies, explicitly distinct from these pilots and the replayed EXP-003 history. Each policy is charged replay16→4 plus new16→4; only new work is actual expenditure. Within-round uniqueness follows the existing evaluator. This is not a formally independent two-round cumulative search experiment.

## API evidence and reasoning audit

The configured model was retained as `gpt-4.1-mini`; both real calls returned `gpt-4.1-mini-2025-04-14`, temperature0, max output1800, core prompt `chemical-system-v3-dev-1`. Responses has no sampling seed configured; deterministic external replay is not claimed. Both calls succeeded on the first attempt, with no retry/fallback and no additional planning calls.

Scalar selected B-C-Ti; Diagnostic selected B-N-Ti. Both request/decision snapshots were saved before new-round generation. Both acknowledge the observed B-C-V near-hull bottleneck; this difference alone is neither evidence of diagnostic superiority nor proof that diagnostics causally drove the action.

**Unsupported statements remain visible in raw records:** Scalar applies B-C-V candidate hull/K observations to an argument about B-C-Ti without evidence for transfer, and calls B-C-Ti uniquely highest coverage although B-C-V ties its count. Diagnostic asserts prior B-C-Ti stability challenges even though no B-C-Ti candidate feedback was supplied, and claims B-N-Ti has fewer failed reference calculations than B-N-V although the supplied CHGNet counts are equal (11 each). Diagnostic's expectation that N substitution will overcome the bottleneck is a hypothesis, not a supplied result. It does not accurately engage with the candidate decomposition identities in detail. No fabricated decomposition product or novelty collision identity was quoted, but its unused diagnostic detail cannot be counted as demonstrated diagnostic reasoning. These errors are not repaired by the later observed outcomes or silently retried.

Scalar: 1,372 input /352 output tokens, 5.975 s; Diagnostic: 4,048 input /367 output, 6.615 s. Published/configured-rate estimates are $0.001112 and $0.0022064 ($0.0033184 total), including cached-token rates where observed. The actual account invoice/charge is unavailable and remains null; these are **not measured billing charges**. Official pricing source: https://developers.openai.com/api/docs/models/gpt-4.1-mini . Raw usage and returned model identity are retained. No third GPT call is authorized or executed by this phase.

## Reproduction

Run from the repository root in the existing environment. Preserve the completed actual directory `results/phase22_30_20261127`; use a new output root for another authorized experiment. The commands below launch real GPU calculations and two paid planning decisions; inspection/testing does not require rerunning them.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python -m pytest -q tests

export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
export RUN_ROOT=results/phase22_reproduction_new
export CHG_CHECKPOINT=../.venvs/mattergen/lib/python3.10/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar
export MG_CHECKPOINT=/home/user/.cache/huggingface/hub/models--microsoft--mattergen/snapshots/5244495dd9a979ff71abc7548a0b14b9deb0069a/checkpoints/chemical_system_energy_above_hull

CUDA_VISIBLE_DEVICES='' ../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.action_pool_pilot \
  --stage prepare --output-dir "$RUN_ROOT"

for EXP_NAME in exp004 exp005; do
  CUDA_VISIBLE_DEVICES=0 ../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.action_pool_pilot \
    --stage references --experiment "$EXP_NAME" --output-dir "$RUN_ROOT"
  CUDA_VISIBLE_DEVICES=1 ../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.discovery_pilot \
    --stage generate --config "configs/$EXP_NAME-high-k-pilot.json" --output-dir "$RUN_ROOT/$EXP_NAME" \
    --checkpoint-dir "$MG_CHECKPOINT" --chgnet-checkpoint "$CHG_CHECKPOINT"
  CUDA_VISIBLE_DEVICES=0 ../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.discovery_pilot \
    --stage evaluate --config "configs/$EXP_NAME-high-k-pilot.json" --output-dir "$RUN_ROOT/$EXP_NAME" \
    --chgnet-checkpoint "$CHG_CHECKPOINT"
  CUDA_VISIBLE_DEVICES='' ../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.discovery_pilot \
    --stage validate --config "configs/$EXP_NAME-high-k-pilot.json" --output-dir "$RUN_ROOT/$EXP_NAME" \
    --chgnet-checkpoint "$CHG_CHECKPOINT"
done

CUDA_VISIBLE_DEVICES='' ../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.paired_search \
  --stage pool --output-dir "$RUN_ROOT"
# Loads project-root .env without printing credentials. Two variants, <=2 attempts each.
CUDA_VISIBLE_DEVICES='' ../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.paired_search \
  --stage plan --output-dir "$RUN_ROOT"
# Only after both accepted decisions are saved:
../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.paired_search \
  --stage execute --output-dir "$RUN_ROOT"
CUDA_VISIBLE_DEVICES='' ../.venvs/mattergen/bin/python -m materials_agent.evaluation.v3.chemical_search_report \
  --output-dir "$RUN_ROOT"
```

The persistent cache retains all existing scientific identities; failed attempts are final under the bounded rule. Default paths use the existing project environment and local pinned assets. No redownload or reinstall is necessary. Exact API output reproducibility is not guaranteed, and later changes in available valid cache entries require a new explicit operational hull snapshot rather than silently replacing the saved one.

## Completed real results

All requested physical runs completed. No additional systems or GPT calls were launched after the paired replay.

| Run | Seed | Model | High-K /4 | Operational S.U.N.P.@4 | Conservative hits / non-hits / unresolved |
|---|---:|---|---:|---:|---|
| EXP-004 B-N-Ti |42|CHGNet|3|3|0 / 1 / 3|
| EXP-004 B-N-Ti |42|MatterSim|3|2|0 / 2 / 2|
| EXP-005 B-N-V |42|CHGNet|4|4|0 / 0 / 4|
| EXP-005 B-N-V |42|MatterSim|4|2|0 / 2 / 2|
| Paired Scalar B-C-Ti |43|CHGNet|3|1|0 / 3 / 1|
| Paired Scalar B-C-Ti |43|MatterSim|2|0|0 / 4 / 0|
| Paired Diagnostic B-N-Ti |43|CHGNet|2|1|0 / 3 / 1|
| Paired Diagnostic B-N-Ti |43|MatterSim|2|1|0 / 3 / 1|

A conservative aggregate with any unresolved candidate is **null**, not zero. Confirmed conservative hits are zero in every row. Operational counts refer only to the saved approximate reference sets. All four selected candidates in each new run/model are novel and unique relative to the frozen corpus and within-round protocol. Cross-round rediscovery (for example Ti3BN) is not silently credited as proof of globally unique multi-round discovery.

All 64 newly generated structures pass elemental and structural validity. Complete chemical-system adherence: EXP-004 16/16, EXP-005 15/16, paired Scalar 15/16, paired Diagnostic 16/16. Eligible/deduplicated counts are 16,13,12,15 respectively. No replacement generation was launched. All four unique physical runs selected four candidates, and **32/32 model-specific equilibrium relaxations, 32/32 EOS fits and 224/224 fixed-volume convergence checks succeeded**. Full raw generated ZIP/EXTXYZ/CIF files and prescreen rejections remain saved.

Reference results: EXP-004 CHGNet **113/124**, MatterSim **114/124**; EXP-005 **92/103**, **93/103**. The new systems' common-successful structure-ID sets contain 113 and92 records respectively. All eight model/system combinations across the four-system pool have validated finite model-consistent hulls and successful elemental endpoints. Missing reference computations and B-N-V's absent ternary indexed system remain explicit. **208** new reference attempts were executed: **186 converged,22 failed/unconverged attempts**. This includes bounded retries; it is not a count of final missing unique phases. New/cache-reused attempt records by stage/backend: EXP-004 CHGNet88/39, MatterSim86/39; EXP-00517/89,17/87. The 19 large structures are below the20-structure batch cap. No completed Phase2.1 remediation was repeated.

### Actual seed43 candidate values

| Policy | Formula | CHGNet signed distance eV/atom | MatterSim signed distance | CHGNet K GPa | MatterSim K |
|---|---|---:|---:|---:|---:|
|Scalar|Ti3BC|.051358|.100758|219.273|193.437|
|Scalar|Ti3BC2|.050766|.081390|194.944|183.905|
|Scalar|Ti2BC2|.111373|.217226|246.067|249.741|
|Scalar|Ti2B3C|.125630|.196426|245.954|235.393|
|Diagnostic|Ti3BN|.007459|.034930|211.950|210.967|
|Diagnostic|Ti5B2N|.052626|.091229|156.591|169.871|
|Diagnostic|Ti8BN6|.112575|.116912|227.116|240.527|
|Diagnostic|Ti6B3N|.119883|.191176|180.067|168.477|

These signed distances are conservative lower bounds when reference phases are missing. Scalar's CHGNet operational hit Ti3BC fails both stability and K under independent MatterSim. Diagnostic's Ti3BN is an operational hit under both models but remains a conservative unresolved potential hit. It is not a confirmed complete-reference thermodynamic discovery.

CHGNet mean signed distance: Scalar **.084782**, Diagnostic **.073135** eV/atom; mean auxiliary reward **.779433**, **.790736**, respectively. Diagnostic has fewer CHGNet high-K candidates (2 versus3). Both have four novel/unique structures. This one replay has different actions and differing approximate outcomes, not an established diagnostic-feedback performance improvement. Both policies contain unsupported evidence-transfer claims, and the additional decomposition data were not substantively used in the returned reasoning. A future hypothesis test must separately evaluate evidence-grounding accuracy and discovery outcomes, without post-hoc retries or cherry-picking seeds.

### Sensitivity and costs

`reports/reference_sensitivity.csv` records nested DFT-selected (0/.1/.2/all) and common-successful-ID hulls for every historical/new candidate/model, with exact competing-phase IDs, coefficients and missing-reference counts. A finite common-subset hull is not a resolved conservative positive label. Source energies are independent raw totals and unchanged across subsets. Candidate-level source CIf/hash, relaxed CIF, force/energy/EOS records and three-state outcomes are in `reports/candidate_results.csv` and each run's `evaluation_validated/` directory.

Instrumented reference-stage wall sum: **394.037s**. Generation+candidate-stage wall sum for four physical rounds: **487.609s**. Combined stage sum: **881.646s (14.69min)**, not end-to-end elapsed (initial generation and references overlapped). This excludes uninstrumented startup, CPU auditing/tests and reporting. GPU kernel time is **null**. New work totals:208 reference attempts,64 generated structures,56 CHGNet SPE calls,32 candidate equilibrium attempts and224 EOS volume optimizations. Per-policy logical replay/new budgets remain16→4 +16→4; replayed history requires no new physics. The paired actions differ, so two unique new physical rounds were necessary; no additional reference computation was required for them.

Published-rate token estimates total **$0.0033184**; actual invoiced cost remains null. Provider returns1,372/352 input/output tokens for Scalar and4,048/367 for Diagnostic, with zero cached-input tokens; exact returned model ID and raw responses are saved. No retry was used, no third decision was made.

### Tests, preservation and delivered files

Final CPU suite: **140 passed,0 failed,0 skipped,30 dependency warnings**. These comprise the prior127 and13 new regressions. Tests use mocked APIs/synthetic fixtures and no GPU inference. Historical preservation verified **148 existing files**, including all three frozen GPT V2 sources; no hash changed. `git diff --check` passes. Actual resources were the two existing RTX5090 GPUs; both are idle after execution. No commits or pushes.

Primary outputs under `results/phase22_30_20261127/`:

- `action_pool_plan.json`, `action_pool.json`, `elemental_policy_audit.json`, `pool_and_pair_validation.json`, `preserved_hashes.json`.
- `exp004/`, `exp005/`: full reference manifests/ledgers, configs, raw generated structures, screening/rejections, independent model records and validated candidate CSVs.
- `paired_replay/`: shared run config/core prompt, versioned variant inputs, both raw request/response JSONL files, saved decisions and pre-generation decision audit, logical/physical execution manifest.
- `paired_runs/B-C-Ti/`, `paired_runs/B-N-Ti/`: new seed43 raw structures and full independent model evaluations.
- `reports/experiment_summary.json`, `candidate_results.csv`, `comparison.csv`, `reference_sensitivity.csv`, `cost_totals.json`, `eos_validation.json`, `preservation_verification.json`.
- `reports/exp002r/`, `reports/exp003/`, `reports/exp004/`, `reports/exp005/`, `reports/paired_scalar/`, `reports/paired_diagnostic/`: actual CHGNet scalar/diagnostic feedback and component-level auxiliary reward records. Independent MatterSim metrics are not in search feedback.
- `cpu_tests_final.log`: complete140-test result.

New configurations: `configs/exp004-high-k-pilot.json`, `configs/exp005-high-k-pilot.json`, `configs/development-action-pool-v3.json`. New protocol/report docs and modules are listed above; no existing scientific/GPT V2 source was modified.

## Recommendation and stopping point

The four-system operational action pool and one-decision paired mechanism are executable. Do **not** formally freeze the benchmark or claim Diagnostic superiority. Before a full multi-round AgentV3 experiment: obtain elemental-policy approval, predeclare which endpoint is primary, accept/review the bounded reference-coverage policy and missing ternary evidence, freeze pool/reference/model/reward/prompt versions, add evidence-attribution quality gates tested without post-hoc paid retries, enforce true cumulative multi-round uniqueness, and pre-register independent matched-seed repetitions and uncertainty analysis. The dense reward is an optimistic lower-bound-derived auxiliary signal and must remain separate from conservative discovery claims.

No more physics, planning calls, formal multi-seed baselines or closed-loop search are launched. This phase stops after the paired replay, with remaining uncertainties explicitly preserved.

Additional CPU validation: the documented `prepare` CLI was executed successfully in a fresh output directory without model inference; existing pilot configs were preserved. All eight model/system hulls passed an independent finite-energy/terminal/identity check, and paired shared input JSON objects were exactly equal after removing only the diagnostic addition and variant label. Evidence is in `pool_and_pair_validation.json`.

Common-successful-ID sensitivity shifts were **0.0 eV/atom for all eight new run/model combinations**. Maximum shifts across DFT-nested versus all-successful sets were EXP-004 .002880/.010002, EXP-005 .022543/.000000, paired Scalar .006512/.013494, paired Diagnostic .001824/.006334 eV/atom (CHGNet/MatterSim). These are observed sensitivities for these candidates, not proof that missing phases are harmless.

`reports/response_grounding_audit.json` records the retrospective evidence-attribution review. `reports/environment_versions.json` records installed dependency versions, and `reports/regression_tests.json` records the final verification summary.
