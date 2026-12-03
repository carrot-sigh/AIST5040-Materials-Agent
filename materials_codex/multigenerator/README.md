# Multi-generator materials search

The native MCP server binds one persistent research episode. The model can inspect capabilities, request bounded generation, inspect the buffer, buy a single-point calculation or a full evaluation for an explicit original CIF, and seal. Model-selected full evaluation can precede SPE. Candidate IDs are assigned on receipt and remain usable across generator calls.

## Scientific implementation

| Role | Existing or new entry point |
| --- | --- |
| MatterGen generation | `materials_agent.tools.mattergen_conditioned.generate_conditioned` verifies the pinned chemical-system/energy-above-hull weights and archives the exact number of CIFs. |
| Chemeleon | `contracts.generation_plan` enumerates the reduced composition, multiplication factors and samples **before** reservation. `chemeleon_worker.py` uses the official composition model's `sample(text_input,n_atoms,n_samples)` API in an isolated Python environment. All individual returns retain their original draw indices and validity. Exact mode defaults to a single factor. |
| Candidate buffer | `buffer.Buffer` writes immutable-addressed CIFs, batch seeds, individual provenance and a persistent journal under one host-owned episode. Original byte identity and the frozen pymatgen StructureMatcher identify duplicates across generators. Hard geometry, element and formula requirements precede paid physics. |
| SPE, relaxation, EOS and signed hull | `backend.Provider` calls the legacy `V3PhysicalPipeline._single_point` with the CHGNet phase diagram, and its per-backend evaluation path for an explicitly selected original structure. Cached results retain a logical cost. Full rows and their source/model/reference identity are persisted under `evidence/`. |
| Novelty, uniqueness, scoring | Reference-relative novelty comes from the legacy full evaluation. `ExperimentRunner.annotate`, `StructuralRegistry.register` and `runtime.aggregate` retain backend-specific discovery accounting and the exact fixed-slot nAUC denominator. The raw structural buffer also suppresses duplicate inputs. |
| Isolation | The existing Codex app-server deployment supplies a single-episode MCP service, file read boundaries, no shell or sandbox network and per-call approvals. A new version of the domain Skill is copied only into the Skill condition's public room. |

The generator deliberately registers the composition checkpoint only. The separately trained general-text model and arbitrary joint conditioning are unavailable in this allocation. Navigation enumerates full-system integer ratios up to the explicit stoichiometry cap, reduces equivalent formulas and applies SMACT validity. This explicitly excludes the proper subsystems included in the upstream general navigation script. A declaration whose attempts do not exactly equal the enumerated workload is rejected. Generation conditioning expresses a target. Every candidate must still pass the actual composition and scientific checks.

## Run and evidence

The frozen pilot, setup scripts, tests, GPU launch receipts and measurements are under `results/codex_materials_multigenerator/run_sh8n4MNC/`. Run the following commands from the **repository root**, using the existing science Python environment. Tests use historical measurements and temporary directories only.

```bash
RUN="$PWD/results/codex_materials_multigenerator/run_sh8n4MNC"
export PYTHONPATH="$PWD:$PWD/src"
export MULTI_ASSETS="$RUN" MPLCONFIGDIR="$RUN/tmp" TMPDIR="$RUN/tmp"
../.venvs/mattergen/bin/python -B -m unittest discover -v -s materials_codex/multigenerator/tests
../.venvs/mattergen/bin/python -B "$RUN/summarize.py"
../.venvs/mattergen/bin/python -B "$RUN/summarize_selection.py"
../.venvs/mattergen/bin/python -B "$RUN/verify_integration.py"
```

The single-use launch command is `../.venvs/mattergen/bin/python -B "$RUN/gpu_job.py" M4` (replace M4 with the frozen method label). This is a live GPU command: the launcher verifies frozen hashes, a free GPU, the common ledger and an unused launch directory. Resubmission to an already started account is rejected. Native server transport starts through `service.py <M4|M5>` under the authenticated host adapter; the model receives no file path arguments, seeds or access to other episodes. The comparison has one common two-slot live episode per method, plus a separate engineering smoke. The exact-composition-only task has its own protocol entry and no separate five-method allocation.

For a fresh isolated Chemeleon installation, use the official repository at commit `df4c67449265f5dfad66b1300ba438b35b9fcb7c`, install into a separate venv with compatible Torch/PyG libraries and install the package from that checkout. This run exposed the pre-existing science stack read-only through a venv .pth. The isolated environment contains Transformers 4.45.2, Einops 0.8.1 and PyTorch Lightning 2.1.0. The original physics environment continues to use PyTorch Lightning 2.0.6. Both Figshare IDs and the matching MatTPUSciBERT repository/commit are recorded in the run output. `source-install.log` records the local editable install. `environment.json`, the weights registry and raw generator logs give the executed identities. The initial Figshare web route returned HTTP 202 with zero bytes; the official Figshare download API served the actual files. Raw weights, caches and credentials are outside the model-visible directory.

M1/M2 use the same frozen SPE/force ranking and one full evaluation per batch under this pilot's two-slot cap. M3 uses the same ranking over the retained inventory and a deterministic generator/arm policy. The legacy fixed Top-4 workflow remains available in the original package. M4/M5 are free to spend the common budget differently or seal early. Missing EOS and absent replay coverage remain explicitly unknown. Failure after an external operation starts retains its reservation; an ambiguous in-flight operation blocks additional purchases. Per-candidate event and cost units are successful/attempted pipeline calls, **not** GPU kernel time. No DFT or experimental validation is performed.

