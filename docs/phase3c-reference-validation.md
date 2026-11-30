# Phase 3C compatibility and real validation

Phase 3C passed with local assets and two CPU MatterSim relaxations. No upgrades, downloads, GPU or LLM calls, strategy changes, commits or pushes occurred.

## Root causes and scope

Upstream LMDBGZSerializer reads the name with a short-lived environment, then LMDBBackedReferenceDatasetImpl opens self.env. Its index builder calls lmdb_read_metadata for chemical_systems and reduced_formulas; those helpers open the same database again while self.env is live. lmdb 3.0.0 rejects the duplicate environment. The fix uses one read-only environment with normal locking for every metadata, index and entry transaction.

An exhaustive raw-record scan found exactly two historical MSON classes in primitive pickled dictionaries: pymatgen.core.entries.ComputedStructureEntry (845,997 occurrences) and pymatgen.core.entries.EnergyAdjustment (906,817 occurrences). Both map to the same named current classes in pymatgen.entries.computed_entries. The missing module occurs during Monty MSON decoding, not as a pickle global. Only these exact module/class pairs are translated recursively. No global module aliases are installed.

The public reader verifies the official TRI2024 SHA256 before any deserialization:
ab1b4426901ff7b0f8af6ee9c3cc0dd2fbe4b65c758ef2a95683071492d1c51d.
It refuses untrusted archives and all pickle globals. Gzip is streamed from the verified open handle into a fresh temporary directory. Environments close before directory cleanup, including failures and garbage collection. Upstream lazy lookups and ordering are reused. Values and adjustments are not rewritten. Public loading is deliberately restricted to this artifact; arbitrary custom archives and MP2020 paired with this TRI2024 dataset are rejected.

MatterSimBackend now calls the official EnergyMetricsCapability directly with official MetricsStructureSummary and TRI2024 correction. This is the same energy calculation constructed by MetricsEvaluator, without its unrelated structure capabilities scanning the entire reference on every single-structure stability request. The full official evaluator was separately used for parity validation. The runner closes owned backends on success and error.

## Dependencies and tests

lmdb 3.0.0; pymatgen 2024.10.29; monty 2024.7.30; mattergen 1.0.3; mattersim 1.1.2; torch 2.7.1+cu128; ase 3.25.0. MatterGen checkout: 92423660a8bd70e83679086e88f88596d484dc16.

81 CPU tests passed, including the original 69 plus 12 regression cases. Zero failures or skips. Cases cover one locked environment, metadata, chemical-system/formula lookup, historical/current MSON, energy/adjustment/identity/structure/metadata preservation, pinned trust gate, corrupt or missing files/keys, deterministic loading, explicit/GC cleanup, owned-backend cleanup on success and errors, forbidden pickle globals, and official energy-capability parity. Third-party warnings remain visible.

## Real reference audit

The internal name is TRI2024correction, with 845,997 records. Of 432 nonempty chemical subsystems relevant to the 64 candidates, 410 have entries and 22 do not. All 69 elemental endpoints have finite-energy entries. Recomputed corrections for 1,186 sampled records matched stored corrections, with no sampled MP2020 adjustment contamination. Observed names were TRI110PBE and TRI110PBE_U, with GGA/GGA+U parameters accepted by the official correction scheme.

For 410 sampled records, decoded IDs, uncorrected/corrected energy, adjustment names/values, structures, parameters and data matched original serialized fields. Standard nested MSON metadata, such as datetime, is compared after ordinary Monty decoding. These are sampled field/correction checks; the exhaustive class-name scan is not exhaustive physical or numeric verification.

Already corrected reference energies go unchanged into the phase diagrams. Recomputed corrections apply only to audit copies with cleared adjustments.

## Real evaluation results

Artifacts: results/phase3c.KUAJQI/real_validation_2/.

| Structure | MatterSim total eV | Corrected total eV | Hull eV/atom | Stable | Unique | Novel | S.U.N. count |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: |
| Reference LiF | -19.4221115112 | -21.5196995544 | 0.0110410036 | true | true | false | 0 |
| gen_56-8428c1213ba7, ZrNbOsRu | -40.6279754639 | -45.0157968140 | 0.0657243705 | true | true | false | 0 |

Both use the same fixed 1M checkpoint, pinned TRI2024 reference, CPU and unchanged 0.1 eV/atom threshold. ZrNbOsRu starts from its existing CHGNet-relaxed Fixed CIF. No new CHGNet call or selection was made. Source/evaluated candidate hashes and CIFs are retained. The Fixed benchmark error JSONL is empty. Single-structure Unique=true only concerns each validation's scope.

LiF uses 49 phase entries from F, Li and F-Li. ZrNbOsRu uses 208 entries across all 15 nonempty Nb/Os/Ru/Zr subsystems, with finite energies in those selected phase sets. Reference phase entry IDs/counts are recorded in validation.json. Matching reference IDs:
- LiF: mp-1185301-GGA.
- ZrNbOsRu: msft-2023070102252958324914951937-GGA.

Actual candidate TRI110PBE adjustments were -2.0975880432 eV and -4.3878213501 eV, respectively. Novel=false makes the available S.U.N. count zero, not unavailable.

## Official comparison

Each exact final MatterSim structure and total energy was passed to official MetricsEvaluator.from_structures_and_energies with TRI110Compatibility2024, threshold 0.1 and DefaultOrderedStructureMatcher. The comparison reference contains every entry in every chemical subsystem of that candidate, including the complete same-formula novelty corpus. No hull phase or exact-formula ordered novelty candidate is omitted.

Full-reference direct energy capability and official evaluator on this exact subsystem slice agree within 1e-9 eV/atom. Official ordered Novel/Unique agree with the project. Official default disordered matching was additionally checked and also returned Novel=false for both.

The unmodified upstream CLI serializer still has its upstream bugs because no upstream code was patched. Comparison uses its supported object-level metric API with the compatible ReferenceDataset, not a claimed successful unmodified CLI invocation.

## Limits

Stable remains a model-estimated reference-hull criterion, not DFT proof. Finite hull results and present endpoints do not prove exhaustive competing-phase coverage. The 22 absent subsystems and sampled correction scope remain disclosed. Novel is relative to this pinned corpus and matcher, not all known materials. Project ordered matching differs in general from upstream disorder-aware matching, despite agreement here. No matcher parameters changed. This is a single-structure validation, not a full @8 comparison.

The official batch relaxer has no explicit maximum step count; the validation command applies an external timeout. No GPU timing is inferred from wall time.

## Reproduce

From the repository root with existing assets:

~~~bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONPATH=src \
  ../.venvs/mattergen/bin/python -m pytest -q tests

validation_root=$(mktemp -d results/phase3c_replay.XXXXXX)
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=src \
  timeout 600s ../.venvs/mattergen/bin/python -u \
  scripts/validate_mattersim_reference.py \
  --output-dir "$validation_root/validation"
~~~

The second command performs exactly two real CPU MatterSim evaluations: reference LiF and the one existing Fixed candidate. It audits the reference and compares official interfaces. Inspect validation.json and fixed_candidate/{per_candidate_results.csv,summary.json,evaluation_errors.jsonl}. Temporary reference cleanup was confirmed.

The earlier real_validation/ directory is preserved. Its initial metadata comparison stopped before inference because it compared decoded datetime objects to raw MSON dictionaries; the corrected comparison uses standard decoded metadata and passed in real_validation_2/.

## Files changed in this phase

- Added src/materials_agent/evaluation/reference_loader.py.
- Modified src/materials_agent/evaluation/mattersim_backend.py for local loading, official energy capability and cleanup.
- Modified src/materials_agent/evaluation/evaluator.py only for owned-backend cleanup.
- Added tests/test_reference_loader.py.
- Added scripts/validate_mattersim_reference.py.
- Added docs/phase3c-reference-validation.md.

Pre-existing working-tree changes remain intact. Agent and all baseline selection strategies were untouched in this phase.

A final production-reader reload also audited every reference phase used in these two validation systems: all 49 LiF-system entries and all 208 ZrNbOsRu-system entries have run_type=GGA, finite corrected energies, and stored adjustments matching TRI110Compatibility2024 recomputation. The full per-entry uncorrected energy, corrected energy, adjustment names/values and recomputation are saved in real_validation_2/reference_phase_audit.json. Cleanup was confirmed after this independent load. This detailed selected-system audit supplements, rather than expands the claim of, the broader 1,186-entry sample.
