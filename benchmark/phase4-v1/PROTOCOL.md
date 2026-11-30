# Frozen restricted-chemical-space benchmark — Phase 4 v1

**Scientific protocol frozen; formal execution NOT authorized.** Date: 2026-11-29.
`benchmark.json` is the machine-readable authority. `seal.json` pins the artifact
index and source manifest. This is a course-project operational benchmark, not a
complete-reference thermodynamic discovery study.

## 1. Scope, immutability, and hypotheses

The four actions are exactly, in manifest order:
**B-C-Ti, B-C-V, B-N-Ti, B-N-V**. Chemical-system membership means exact equality
of elemental sets, not a subset. The pool is outcome-independent and will not be
expanded, pruned, or re-referenced after seeing any formal seed, including 101.
Findings do not generalize automatically beyond this restricted chemical space.

Phase 3.3R is development evidence only: Direct produced 16 valid out-of-pool
structures; the API gate passed 20/20; the clean pair made seven successful
requests without fallback. Scalar and Diagnostic both chose B-C-Ti for all four
rounds and both had CHGNet operational count 3, MatterSim count 0. This establishes
no diagnostic superiority. No completed development experiment is repeated.

All historical files, GPT V2, pilot prompts, and science implementations remain
unchanged. Additive launch/analysis plumbing enforces the formal constraints.
No training, new references, paid calls, or formal physical work occurs during
preparation. No commit or push. A genuine post-freeze bug requires a new protocol
version, written explanation, and explicit list of affected experiments. Do not
retroactively edit this version or selectively rerun failures.

## 2. Element policy and model support

`elements.json` partitions all 118 elements into 45 allowed and 73 forbidden,
with no overlap. **Re is forbidden**, removed from the previous allowed set;
all other available reviewed-proposal exclusions are unchanged. Retain Z<=83,
noble-gas exclusions, precious/rare-earth/toxic/radioactive designated exclusions.
The pre-repository original proposal is unavailable: fidelity is verified against
the actual available reviewed proposal, not an invented source.

Allowed: Al, B, Ba, Bi, Br, C, Ca, Cl, Co, Cr, Cs, Cu, F, Fe, Ga, Ge, H, Hf, I,
In, K, Li, Mg, Mn, Mo, N, Na, Nb, Ni, O, P, Rb, S, Sb, Se, Si, Sn, Sr, Ta, Te,
Ti, V, W, Zn, Zr. The complete forbidden list is in `elements.json`.
Only B, C, N, Ti, V occur in executable actions.

Actual hash-verified checkpoint tensors were deserialized on CPU only:

| Model | Architectural/sampling evidence for Z=5,6,7,22,23 | Training evidence and limitation |
|---|---|---|
| Conditional MatterGen | atom embedding [101,512], chemical-system input [512,101], all five in pinned local sampling mask | pinned config names Alex-MP-20 train cache; exact per-element/ternary training presence/frequency not independently verified |
| Direct MatterGen | actual bulk-modulus checkpoint embedding and common sampling mask accept all five | input support is not checkpoint-specific training proof |
| CHGNet 0.3.0 | actual embedding [94,64], installed code indexes Z-1 | official MPtrj September 2022 MP GGA/GGA+U source; no audited per-element counts |
| MatterSim v1.0.0-1M | actual first projection [128,95], one-hot Z input; max_z=94 | card: 3M training structures/880K parameters; paper reports first-89-element domain, not a per-element table for this checkpoint |

**Training coverage for each of the five elements is explicitly uncertain at
checkpoint-specific level.** Neither embeddings, model-family domain statements,
nor successful evaluations prove training inclusion, adequate sampling, or
accuracy for arbitrary ternaries. No such undocumented claim is made.
`models.json`, `evidence.json`, and captured documentation distinguish these facts.

## 3. Methods, replication, and logical budgets

Main controlled methods: Random System, LinUCB, GPT One-Shot, GPT Scalar, GPT
Diagnostic. Their action pool, conditional checkpoint, batch/guidance/target,
SPE selection, physics, rewards, matching, and budgets are identical.

- Random: existing uniform seeded system policy, repeats allowed.
- LinUCB: existing eight fixed system descriptors (intercept, equal B/C/N/Ti/V
  fractions, mean Z/100, mean electronegativity/4), A=I, b=0, alpha=1,
  seeded 1e-12 tie-break. No added forced exploration or outcome-fit normalizer.
- One-Shot: existing prompt/schema; commit the entire four-action sequence to
  durable storage before any generation/physical feedback. No replanning.
- Scalar: existing aggregate-only CHGNet feedback and grounded schema.
- Diagnostic: identical objective/prompt/schema plus existing CHGNet candidate
  diagnostics. No changes based on EXP-006B's repeated choices.

External baseline: **MatterGen Direct**, separately reported, uses the official
`ml_bulk_modulus` checkpoint, K target 250 GPa and guidance 2, without chemical
conditioning. Post-filter against the SAME four-system pool and elemental/
structural rules. Every generated sample is charged, including out-of-pool
rejections. No replacement samples or unused evaluation-slot recycling. Persist
per-candidate rejection reasons. Direct's eligible-candidate physical integration
remains unvalidated because the development sample contained none. This limitation
does not authorize a new pool, hull, smoke experiment, or matched-conditioning
superiority claim. A complete Direct run with no eligible candidates has zero
operational discoveries; its absent candidate physical properties are null, not
measured zero stiffness/stability.

Formal seeds: **101,102,103,104,105**. Six methods × five seeds = **30 planned
experiments**, represented by 30 immutable manifests and 25 execution groups
(each Scalar/Diagnostic pair shares only an execution container).

Each method-seed has four rounds, 16 generation slots and four evaluation slots
per round: **64 generated slots and 16 evaluation slots**. Invalid generations,
failed calculations, and unused slots never trigger replacement. Reserve before
dispatch; retain partial reservations on failure.

Policy RNG seed = formal seed. Generation seed at round r (1-based) is
`1000*seed + r-1`: seed101 uses 101000..101003, and likewise through seed105.
This matches compatible action-round generation while avoiding overlapping
generation streams across formal seed blocks. Available local JSON seed-field
audit found no prior exposure; deleted/external history is unknowable.
Generation is seeded, but GPU bitwise determinism and GPT determinism are not
guaranteed. No sampling seed is sent to Responses.

The pair shares ONE initial no-feedback decision per seed. Subsequent requests
use only that policy's own CHGNet history. Histories, rewards, and structural
registries remain independent. Identical paired computations can be replayed from
the existing checksummed journal, but the full logical budget is charged to BOTH
methods. Do not reuse decisions with nonidentical payloads or reuse registries.
A fresh formal-only energy cache permits exact decorated-structure/model/
relaxation/version identity reuse; no historical candidate cache is imported.

## 4. Generation, screening, physics, reward, and structure identity

Conditional checkpoint: `chemical_system_energy_above_hull`, revision
`5244495dd9a979ff71abc7548a0b14b9deb0069a`; target .05 eV/atom, guidance 2,
batch size 16, one batch each round, trajectories off. Model/config hashes are
in `models.json`. Direct's separate bulk-modulus checkpoint remains pinned.

Preserve structural validity: ordered, nonempty crystal, finite lattice and
coordinates, positive volume, pymatgen `is_valid(tol=0.5 Å)`.
Select at most four eligible candidates by ascending **signed CHGNet original-
structure SPE distance above the relaxed CHGNet reference hull**, candidate ID
breaking ties. No MatterSim signal enters selection or policy feedback.

Both models independently begin from the SAME original generated candidate CIF;
MatterSim never starts from CHGNet's relaxed geometry. Full-cell zero-pressure
ASE FIRE/FrechetCellFilter relaxation, fmax .03 eV/Å, 300 steps for candidates.
Use finite raw total eV, not per-atom totals or mixed-model/DFT energies.
Do not reapply DFT compatibility corrections to model predictions.

EOS: seven uniformly spaced volume ratios .94..1.06 of equilibrium V0,
fixed scaled shape/cell at each point, FIRE internal relaxation (.03 eV/Å,
300 steps), third-order Birch-Murnaghan fit. Require all volume optimizations,
positive finite K, finite parameters/residuals, RMSE <=.01 eV/atom, fitted V0
strictly inside sample bracket and within .04 relative volume shift.
Existing conversion is 160.21766208 GPa per eV/Å³.

Thresholds are STRICT: **hull distance <.1 eV/atom**, **valid K>200 GPa**.
Matcher: ltol=.2, stol=.3, angle_tol=5, primitive_cell=true, scale=true,
attempt_supercell=false, allow_subset=false. Novelty uses the full unchanged
TRI2024/Alex-MP corpus, exact system and reduced-formula filtering, no DFT pruning.
Persistent clusters are separate for each policy and model. Award the FIRST
qualifying discovery per cluster, even if an earlier encounter was a non-hit.
No pooling of CHGNet and MatterSim registries.

Reward remains `dense-proximity-1`: .40 stability, .30 high-K, .15 novelty,
.15 uniqueness. Stability component `exp(-max(d,0)/.1)`, K component
`min(K/200,1)`, novelty/uniqueness 0 or 1 when known. Missing components contribute
zero without renormalization. Failed relaxation/invalid/element-rejected
candidates have zero total reward; repeated clusters are suppressed except the
existing first-qualifying endpoint credit. Round reward divides by FOUR allocated
slots, not the number of successful candidates. Incomplete-hull stability reward
is an optimistic auxiliary proxy, not a confirmed discovery signal.

## 5. Frozen model-consistent local references

Accept the existing bounded approximate local-hull protocol operationally.
Dataset: TRI2024correction/Alex-MP, same pinned revision above; compressed corpus
SHA256 `ab1b4426901ff7b0f8af6ee9c3cc0dd2fbe4b65c758ef2a95683071492d1c51d`.
Each original manifest/report is copied byte-for-byte under `references/`.
`references.json` pins originals, relaxed geometry bytes, per-model raw energies,
cache keys, identities, coverage, failed attempts, successful-set hashes, and
common-successful structure hashes.

| System | Full / included references | CHGNet success / failed | MatterSim success / failed |
|---|---:|---:|---:|
| B-C-Ti | 139 / 137 | 128 / 9 | 127 / 10 |
| B-C-V | 139 / 137 | 128 / 9 | 127 / 10 |
| B-N-Ti | 124 / 124 | 113 / 11 | 114 / 10 |
| B-N-V | 103 / 103 | 92 / 11 | 93 / 10 |

All frozen elemental terminals are present. These counts do NOT imply complete
chemical-space reference coverage. Preserve all nonempty subsystem enumeration,
missing indexed systems, exclusions, and staged historical cap differences.
Do not harmonize those differences retroactively.

Existing inclusion rules: exact decorated-structure deduplication, preserve IDs/
aliases/DFT metadata, prioritize reference-only DFT distance then size then ID,
retain elemental terminals, historically bounded <=150 included per system and
the recorded staged >64-atom allowances. Earlier B-C systems retain their exact
manifests; the N-system extension used a union allowance of 20 large structures.
DFT priority never substitutes for ML energetic relevance.

Reference relaxations are model-specific raw-total-energy full-cell FIRE at .03
eV/Å, 300 steps; existing failed <=64-atom references had at most one separately
keyed 900-step original-geometry retry. Large phases had no retry. Failed,
unconverged, and omitted phases remain missing. **No reference recalculation or
expansion during formal trajectories**, including Direct. Missing terminals or
reference integrity drift stop the affected run; they never justify substituting
zeros or silently deleting an action from the frozen comparison.

Preserve existing DFT-priority nested sensitivity sets 0/.1/.2/all and
common-successful-ID comparisons. Their memberships and energies are already
frozen. Candidate records retain the existing per-model sensitivity outputs;
`references.json` records the cross-model common-successful membership.
Do not select a favorable hull after seeing outcomes.

Operational endpoint: element pass AND signed frozen-local-hull distance<.1 AND
valid K>200 AND novel AND first qualifying cluster. It is **Operational S.U.N.P.**,
not confirmed complete-reference thermodynamic stability.

Conservative endpoint retains three-state, false-dominates-unknown conjunction.
With missing references, distance<.1 is only a lower bound and does not confirm
stability; distance>=.1 can reject. Missing terminals/failed energy mean unknown.
Conclusive other failures can reject; otherwise uncertain potential hits remain
unresolved. Report confirmed hits, unresolved clusters, and [confirmed,
confirmed+unresolved] bounds; conservative point count is null when unresolved
potential hits remain. Never treat missing references as evidence of stability.

## 6. GPT identity and failure handling

Successful development requests used alias `gpt-4.1-mini`, returning snapshot
**gpt-4.1-mini-2025-04-14**. Formal requests pin that exact snapshot and require
the returned model to match. Freeze-time authenticated `GET /v1/models` returned
200 and listed both identifiers; no paid generation probe was made. Captured
official documentation supports Responses and structured output; saved successful
pilot requests validate temperature/max-output/strict-schema use. The model is
deprecated but currently listed; future availability is not guaranteed. A launch
availability failure is not permission to substitute a newer model.

Temperature=0, max_output_tokens=2600, no reasoning parameter, no tools.
SDK `max_retries=0`, HTTP/2 off, request timeout 120 s, connect timeout 10 s,
existing local proxy `http://127.0.0.1:17897`. Core grounded prompt and schema,
One-Shot prompt, and payload builders are unchanged and hashed in `prompts.json`.

Grounded decisions allow at most TWO application attempts, and only a received,
completed response failing validation permits the second attempt. One-Shot
retains ONE attempt for its full sequence (within the two-attempt ceiling).
All HTTP/transport exceptions, non-completed responses, interrupts, and snapshot
drift stop the run. In particular, a dispatched request with an indeterminate
outcome MUST NOT be retried. Record durable request intent/body/fingerprint before
dispatch, raw returned responses and usage when available, request state, unknown
costs, and retained budget reservation. Never log secret headers.

The legacy planner catches ordinary exceptions and has an internal deterministic
fallback. The additive formal boundary deliberately bypasses that retry path on
uncertain dispatch and rejects fallback before any downstream scientific action.
No existing pilot planner or prompt was edited. Requests exceeding the bounded
context or owner-approved budget fail closed.

If a required decision fails: preserve partial results; mark affected run/pair
incomplete; keep cause, reservations, and unknown costs. No fallback, silent seed
replacement, selective restart, or dropping failed runs. Other already planned
methods/seeds may proceed; they are not replacement replicates. Interrupted stages
also fail closed rather than automatically restarting uncertain operations.

## 7. Sealed independent evaluation and metrics

Search and MatterSim are separate commands. The existing gate requires all
variants in an execution group to have complete four-round trajectories and
verified hash seals BEFORE MatterSim. The paired gate remains unchanged: one
complete policy does not allow MatterSim for an incomplete pair. All decisions,
CHGNet rewards, and policy registries are fixed first. No MatterSim labels, paths,
or candidate properties enter policy requests. Independent evaluation uses the
same original candidate CIFs and its own structural registry.

Primary endpoint: **MatterSim Operational S.U.N.P.@16**.
Secondary: CHGNet count; operational nAUC; cumulative curves; Conservative
confirmed/unresolved/bounds; candidate-level cross-oracle intersections/transfer;
component pass rates with valid/missing denominators; cross-round duplicates;
action allocation; dense rewards; unsupported factual claim rate; computation
and API costs.

Index slots permanently as `4*(round-1)+selected_position`, 1..16. Do not compact
across failed/unused rounds. Complete-run unused slots carry discovery count but
have no invented candidate labels. nAUC = sum of the 16 cumulative first-qualifying
operational counts /136. Incomplete @16 and nAUC are null; preserve partial curves
and bounds, and use null beyond unobserved slots. Undefined rates are null.

Cross-oracle analysis intersects candidate HIT identities `(fixed slot, original
CIF SHA256)`, not aggregate counts or cross-model cluster IDs. Zero-denominator
transfer is null. Duplicate rate numerator is registered candidates matching a
cluster seen in an earlier round; denominator is registered relaxed candidates.
Direct action allocation is null because its routing placeholder is not a choice.

Unsupported factual claim rate requires a manual claim-level evidence audit:
two assessors review observed factual assertions blinded to method/outcome where
feasible, adjudicate disagreements, divide unsupported observed claims by all
observed factual claims, and exclude explicitly marked unverified hypotheses.
Grounding validation alone is not semantic truth. Retain null until audited;
do not report an invented zero. Schema rejection rates may be reported separately.

Costs distinguish full logical charges, actual physical operations, identical
cache reuse, generation/SPE/equilibrium/EOS/reference/API wall time, request usage,
known estimated costs and unknown costs. Reference new-work cost is zero because
frozen references are reused; historical reference costs remain separate sunk
records. Uninstrumented GPU kernel time and unavailable provider invoice are null.

## 8. Predeclared analysis and launch controls

Report all 30 planned experiment statuses and all five Scalar/Diagnostic pairs.
Primary contrast: paired Diagnostic-minus-Scalar MatterSim count, per-seed
differences, mean difference, and two-sided exact sign-flip test over complete
pairs, ties retained. Explicitly list missing/incomplete pairs. Complete-case
analysis is labelled; no failed-run zero imputation or disguised all-planned
estimate. With only five pairs the minimum two-sided p is .0625; this study cannot
establish p<.05 by that test even if every nonzero difference has the same sign.
Other methods and secondary metrics are descriptive; report individual values,
means, and sample SD only where defined. Direct stays outside controlled inference.

`COMMANDS.md` supplies offline validation, seed101, seed102–105, independent
MatterSim, and final analysis commands. Every scientific stage requires a separate
owner-approved authorization file outside this freeze. The included template is
`approved:false` and cannot authorize execution. Budget ceilings are suggestions,
not approval. Resource estimates and limitations are in `resource-estimates.json`.
Freeze preparation ends here; do not launch until explicitly authorized.
The compatibility `summary.json` emitted by the unchanged development runner has
hard-coded historical development-status flags. Formal execution writes
`formal_summary.json` with the frozen identity; the final analysis uses sealed
candidate records and explicit formal status, not those legacy metadata flags.
