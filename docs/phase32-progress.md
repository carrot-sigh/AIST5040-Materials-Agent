# Phase 3.2 — baseline integration and API recovery preparation

Status: Random System and LinUCB real smoke tests completed. MatterGen Direct
adapter and mocked tests completed, but its real smoke test is blocked by missing
weights. API reliability and EXP-006B are prepared, **not launched**; upstream
proxy connectivity remains unverified. This phase is not a formal comparison or
benchmark freeze. No additional EXP-006 request, paid API call, commit or push.

## Archive and preservation

EXP-006 is archived by a separate status record at
`results/phase32_20261128/exp006_archive_status.json`: physical workflow completed,
execution completed_with_fallback, engineering validation passed, clean GPT
feedback ablation invalid, excluded from primary Scalar–Diagnostic comparison.
All existing EXP-006 files remain byte-identical. All385 prior historical/frozen
hashes passed. No frozen GPT V2/V3, physics, model, reference hull, matcher,
threshold or old result file changed. The existing dirty working tree was retained.

## Integration audit and implementation

Existing policies were placeholders: LinUCB used round index rather than fixed
chemical-system descriptors, One-Shot repeated one decision, and MatterGen Direct
was a fixed-system router. New policies live in `search/baseline_policies.py`;
old policy classes remain untouched to preserve historical source. The original
unified runner had hardcoded16/4 slots and Scalar/Diagnostic names. A narrowly
scoped compatibility adjustment to `search/runtime.py` makes variants and8/2 or
16/4 slots configurable, retaining the old defaults. Those sizes consistently drive
remaining budgets, reservations, slot indices, reward denominators, seals and
metric aggregation. The original159 tests still pass.

`BaselinePipeline` in `search/baseline_experiment.py` subclasses the unchanged
physical adapter, altering only generation size/route and the final two-candidate
selection cap. Original CHGNet SPE ranking, equilibrium, EOS, full-corpus novelty,
fixed hulls and independent MatterSim evaluation are reused. The legacy parent's
top-four screening artifact is intermediate; `bounded_selected_candidates.json`
and the committed trajectory are authoritative for the two actual round slots.
No third/fourth relaxation is launched. The generator count is8 with no replacements.

Random uniformly samples the sorted four-system pool with a seeded RNG. Its
counter-based replay uses only seed and round index; repeated actions are allowed.
No physical observations or rewards influence Random decisions.

LinUCB uses shared ridge statistics with initial A=I,b=0. Its fixed system vector
is [1, equal B/C/N/Ti/V element fractions, mean atomic number/100, mean Pauling
X/4]. These are chemical-system descriptors, not actual crystal stoichiometry.
Normalization is fixed, never learned from evaluation outcomes. For every prior
CHGNet round, A += x*x^T and b += mean_dense_reward*x. Score is
x^T A^-1 b + alpha*sqrt(x^T A^-1 x). alpha=1 for this pilot; seeded tie-breaking
uses seed+history length and1e-12 absolute score tolerance. No oracle labels or
MatterSim results are read. Original reward and missing-value rules are unchanged;
no coefficients were tuned using the smoke outcomes.

GPT One-Shot now requests the entire sequence once, validates pool membership and
length, and durably saves it before physics. Subsequent rounds and new policy
objects read the saved sequence without sending feedback or making another call.
Invalid/incomplete responses fail rather than creating an invalid sequence. Only
mocked API tests were run. It remains a policy interface, not a real API experiment.

## Actual non-LLM compatibility tests

Base seed46 is a new experiment seed; the two generation rounds use46 and47.
Each method receives2x8 generation and2x2 high-cost slots, with shared frozen
four-system pool, target hull0.05, guidance2, stability0.1eV/atom, K>200GPa,
fmax0.03,300 steps and the existing seven-point EOS/matcher settings. Model and
reference identities come from the validated EXP-006 prepared paths and frozen
pool manifests. Each method seals its own trajectory before its MatterSim work;
MatterSim never enters another search policy's inputs.

| Method | Systems in order | Generated | Chemical-system adherence | SPE | CHGNet relax/EOS | MatterSim relax/EOS | Operational hits CHGNet / MatterSim | Conservative confirmed / unresolved |
|---|---|---:|---:|---:|---|---|---|---|
| random | B-C-Ti → B-N-V | 16 | 15/16 | 15 | 4/4 and4/4 | 4/4 and4/4 | 0 / 0 | 0 / 0 (both models) |
| linucb | B-N-V → B-C-Ti | 16 | 14/16 | 14 | 4/4 and4/4 | 4/4 and4/4 | 0 / 0 | 0 / 0 (both models) |
| MatterGen Direct | chemistry-unconditioned | not run | unavailable | 0 | unavailable | unavailable | null / null | unavailable |

All32 generated crystals passed structural and elemental checks. Random rejected1
chemical-system mismatch; LinUCB rejected2. Rejected slots remain charged. Both
methods selected4 candidates with zero unused evaluation slots, zero failed
relaxations and zero failed EOS fits. Each method has2/4 high-K candidates per
model. Random has4/4 reference-novel candidates; LinUCB3/4. All evaluated structures
are unique within their own policy/model registries. There is no cross-method
uniqueness suppression. Both nAUCs are0, and cross-oracle transfer is null because
there are no CHGNet hits. Conservative totals are0, not null: every candidate has
a decisive failing component even though reference coverage remains incomplete.

Actual values (h is signed local reference-hull distance, a conservative lower
bound; energies in eV/atom, K in GPa):

| Method | Candidate (physical ID) | Formula | h CHGNet / MatterSim | K CHGNet / MatterSim | Novel CHGNet / MatterSim |
|---|---|---|---|---|---|
| random | p32_BCTi_46_002-1e68c5e42273 | Ti2B3C | 0.125612 / 0.196414 | 245.680 / 235.071 | True / True |
| random | p32_BCTi_46_000-e6146f6f13aa | Ti6B3C2 | 0.159995 / 0.239045 | 197.737 / 181.504 | True / True |
| random | p32_BNV_47_003-5ed42d3e5573 | V6B2N3 | 0.141816 / 0.248937 | 156.282 / 189.578 | True / True |
| random | p32_BNV_47_001-e78fb49f38fa | V2BN | 0.137328 / 0.295309 | 212.766 / 246.087 | True / True |
| linucb | p32_BNV_46_002-f74dd9aa9c4c | V3BN2 | 0.176107 / 0.300806 | 258.435 / 290.227 | True / True |
| linucb | p32_BNV_46_004-8f118eef59af | V2BN | 0.164697 / 0.324157 | 234.306 / 243.672 | True / True |
| linucb | p32_BCTi_47_002-b2c27872ee9a | Ti2BC | 0.032227 / 0.075033 | 174.639 / 169.752 | True / True |
| linucb | p32_BCTi_47_005-ca48b420bd33 | Ti6BC3 | 0.054322 / 0.087115 | 183.828 / 181.853 | False / False |

Random candidates fail the hull-distance bound. LinUCB's first two high-K
candidates also fail stability; its other two near-hull candidates fail K>200,
and one additionally fails novelty. These are smoke results, not evidence of
relative method quality. Approximate-hull operational positives would not establish
complete-reference thermodynamic stability.

## Costs, cache and resume

| Recorded wall-time component | Random seconds | LinUCB seconds |
|---|---:|---:|
| Generation | 132.757716 | 132.505482 |
| SPE | 1.326516 | 1.326979 |
| Equilibrium, both models | 5.437123 | 4.466424 |
| EOS, both models | 11.545240 | 11.480597 |

LinUCB measured its main runner invocation at162.566943s (after pipeline setup).
Random's first invocation completed physical work but hit an export-wrapper
KeyError; the new exporter was fixed and completion replayed without new physics.
Its single timing file was overwritten by that replay, so original total runner
wall time is **unavailable**, not replaced with a replay time. Per-operation wall
times above remain intact. Future invocations append a timing ledger. Imports,
initialization, novelty/CPU work and process overhead are not all represented in
the table. GPU kernel time is null; these are wall times, not GPU time.

Across both methods:32 generated structures,29 SPE calls,8 CHGNet equilibrium
relaxations,8 MatterSim equilibrium relaxations,16 EOS fits and112 fixed-volume
optimizations. No energy-cache hit was needed for these new structures; no new
reference calculation or paid API call occurred. Completed replay used only
journal/file results:139 Random and137 LinUCB protected files remained identical,
with zero new API calls, physics operations or logical charges. Exact replay
measurements and seal-order checks are in `completed_resume_verification.json`
and `final_audit.json`. Source preservation records distinguish the intentional
slot-generalization in runtime.py from unchanged frozen GPT/physics modules.

## MatterGen Direct — implementation and blocker

The adapter conditions the official `ml_bulk_modulus` model on250GPa only, with
guidance2. It does not add unsupported chemical-system conditioning. It routes
each generated structure to the matching executable system for the exact same
filters and CHGNet SPE/local hull; only the top2 eligible candidates globally
receive evaluation. Outside-pool or invalid crystals are explicitly rejected,
consume generation slots, and never receive replacement generation. Relaxation,
EOS and independent MatterSim evaluation use the same inherited modules. Policy
system labels are routing placeholders, not claimed chemistry choices.

Fairness limitation: chemistry-unconditioned generation restricted afterward to
four complete ternaries may reject most or all candidates; those rejection costs
are a real part of this baseline. It differs in checkpoint and conditioning
capability from the chemistry-conditioned strategies. Do not interpret that cost
as isolated evidence about adaptive feedback. Generated/rejected candidates and
unused high-cost slots must all be reported.

Local `../mattergen/checkpoints/ml_bulk_modulus/checkpoints/last.ckpt` is a134-byte
LFS pointer, expected real size511777406 and SHA256
`67f7f5e28695776ed285a293b30160f8b546063cbac4a763a36f6ca3f6242db6`.
No real Direct generation or budget charge occurred; its results remain null.
Download approval was requested; no download was performed. The exact future
resource acquisition, only after approval, can use the pinned Hugging Face
revision already used by this project:

```python
from pathlib import Path
from hashlib import sha256
from huggingface_hub import hf_hub_download
revision = "5244495dd9a979ff71abc7548a0b14b9deb0069a"
folder = Path("results/phase32_assets")
for name in ["config.yaml", "checkpoints/last.ckpt"]:
    downloaded = hf_hub_download(
        repo_id="microsoft/mattergen", revision=revision,
        filename="checkpoints/ml_bulk_modulus/" + name, local_dir=folder)
    if name.endswith("last.ckpt"):
        path = Path(downloaded)
        assert path.stat().st_size == 511777406
        assert sha256(path.read_bytes()).hexdigest() == (
            "67f7f5e28695776ed285a293b30160f8b546063cbac4a763a36f6ca3f6242db6")
```

Do not substitute a base or chemical-system checkpoint. Use a new run directory
with `--direct-checkpoint-dir results/phase32_assets/checkpoints/ml_bulk_modulus`
after verification; do not overwrite the blocked preparation's configuration.

## API reliability and EXP-006B

See [API diagnosis and guarded commands](phase32-api-reliability.md). The proxy
currently listens but its authenticated read-only upstream check timed out at15s.
The remote tunnel lifecycle is not confirmed and has not been repaired by this
task. The standalone20-call alternating reliability test and clean seed45 paired
run are prepared, not executed. Both have explicit launch guards; the clean run
requires a passing20/20 reliability summary and separate owner approval. It
preserves partial runs as incomplete if a required bounded GPT decision fails,
rather than substituting fallback or selectively restarting the seed.

## Files and tests

Added:

- `src/materials_agent/search/baseline_policies.py`
- `src/materials_agent/search/baseline_experiment.py`
- `src/materials_agent/search/api_reliability.py`
- `src/materials_agent/search/clean_experiment.py`
- `configs/exp006b-clean-paired.json`
- `scripts/audit_phase32.py`
- `scripts/verify_phase32_resume.py`
- `tests/test_phase32_baselines.py`
- `docs/phase32-progress.md` and `docs/phase32-api-reliability.md`
- New `results/phase32_20261128/` artifacts and clean-run preparation at
  `results/exp006b_seed45/prepared.json`.

Only existing source modified: `src/materials_agent/search/runtime.py` for
configurable variants and slot arithmetic. No scientific decision/physics module
changed. No existing EXP-006 artifacts changed. No pyproject dependency changes.

Full CPU regression: **175 passed,0 failed,0 skipped**,30 dependency warnings,
including16 additional test cases. Tests mock all API/model/generator calls.
They cover Random reproducibility/feedback isolation, LinUCB features/reward
updates, One-Shot persistence/invalid sequences, clean no-fallback bounded failure,
Direct missing weights/output parsing/rejections, single-policy budgets, sealing,
resume, real entry-point export shape and approval gates. Both real physics
smokes used the existing GPU environment; no real GPT generation was performed.

## Reproduction

From the project root:

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
../.venvs/mattergen/bin/python -m pytest -q tests
../.venvs/mattergen/bin/python -m materials_agent.search.baseline_experiment \
  --policy random --seed 46 --output-dir results/phase32_20261128/random
../.venvs/mattergen/bin/python -m materials_agent.search.baseline_experiment \
  --policy linucb --alpha 1 --seed 46 --output-dir results/phase32_20261128/linucb
../.venvs/mattergen/bin/python -m materials_agent.search.baseline_experiment \
  --policy direct --seed 46 --output-dir results/phase32_20261128/direct
../.venvs/mattergen/bin/python scripts/audit_phase32.py
../.venvs/mattergen/bin/python scripts/verify_phase32_resume.py
```

Completed Random/LinUCB paths reuse results; a new output directory performs new
real physics and charges a new logical run. Direct currently writes a resource
blocker only. To run it after an approved download, use a separate output path
and the explicit downloaded-checkpoint argument described above. The default
HF_HUB_OFFLINE setting prevents hidden runtime downloads; unset it only in the
separately approved resource acquisition process.

Stop here. Remaining blockers are the missing Direct checkpoint, upstream proxy
health, paid API reliability approval/validation and then separate EXP-006B
approval. Do not count this phase as completing all three real baseline smokes.
