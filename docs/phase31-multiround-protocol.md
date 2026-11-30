# EXP-006 predeclared development protocol

This is a four-round, empty-history development pilot, not a formal benchmark
freeze or a superiority test. Element policy remains proposed and unapproved.
Frozen GPT V2, prior candidate-selection policies and all scientific modules are
unchanged. Only isolated `materials_agent.search` modules orchestrate existing
physical functions. No historical pilot outcomes are passed to either planner.

Both methods receive four rounds of 16 requested generation slots and four
allocated high-cost slots (64/16 total), root seed44 and round seeds44–47.
Checkpoint `chemical_system_energy_above_hull`, target .05eV/atom, guidance2,
CHGNet SPE ascending same-model hull-distance selection, frozen element/validity
checks and matcher are unchanged. Repeated systems are allowed. One no-feedback
GPT decision is shared, with seven normal planning decisions overall and at most
one retry each. Scalar and Diagnostic use the identical grounded schema/core
prompt, model/configuration and scalar evidence; the sole diagnostic addition
is candidate-level CHGNet composition/decomposition/novelty/failure/coverage data.
The entire four-system action pool is executable only under the provisional
operational endpoint. Incomplete coverage, notably absent B-N-V ternary reference
entries, continues to preclude complete-reference stability claims.

The prepared run records exact action-pool, reference report/manifest, checkpoint,
source and configuration hashes. Reference energies and coverage remain fixed:
no reference calculation, cap expansion or retry is performed in EXP-006.
Novelty uses the unchanged full reference corpus and frozen matcher. Each oracle
independently relaxes the original generated CIF, uses raw model total energies,
its own reference hull and its own seven-volume EOS. No CHGNet property/novelty
or hit label is inherited by MatterSim. Both policy trajectories must be complete
and checksum-sealed before the first new MatterSim candidate evaluation.

## Cross-round discoveries and reward

Each method/oracle has a separate persistent registry. Matching uses reduced
composition then the frozen StructureMatcher; representative and first-discovery
order are never sorted by final oracle results. Equivalent structures and
supercells are matched under the existing primitive-cell rule (no matcher
parameter changes). The first sighting of a cluster is recorded separately from
the first qualifying operational/conservative discovery. An earlier non-hit
cannot prevent credit for its first later qualifying discovery. Repeated hits
have no additional discovery credit. Unresolved conservative clusters count once;
a subsequent confirmed discovery resolves that cluster's potential count.

The existing dense .4/.3/.15/.15 component formula is retained. A previously
seen cluster gets zero additional auxiliary reward unless this observation is
its first qualifying endpoint discovery. Both base and credited reward are
recorded. This policy is identical for both feedback variants. Failed/invalid
structures cannot earn a valid-physics reward; missing components contribute
zero without renormalization. Lower-bound stability rewards remain optimistic
auxiliary signals, never thermodynamic confirmation. Per-round mean reward uses
all four allocated slots as denominator, including unused slots as zero reward.

## Budgets and costs

Requested generation slots are charged, including invalid, duplicate and
chemical-system-rejected structures. No free replacement generation is allowed.
Four evaluation slots per round are reserved; failed calculations consume their
slot, while unfilled slots are explicitly marked unused. Fixed slot numbers1–16
are used for discovery curves, without compressing failures or unused slots.
Generation/SPE/equilibrium/EOS/model initialization/API wall times, cache reuse,
logical slots and actual operations are reported separately. Identical actions,
seed, frozen references and configurations share physical results but not
logical budgets, histories or structural registries. Reference computation
cost is zero new work; existing reference costs are provenance, not free new work.
GPU kernel time and actual invoiced API charge remain null when unavailable.

Operational S.U.N.P.@16 counts first qualifying novel clusters under the frozen
approximate hull, d<.1eV/atom and K>200GPa. Conservative three-state conjunction
preserves one-sided instability rejection and unresolved coverage. Report
confirmed hits, non-hits, unresolved clusters and [confirmed,confirmed+unresolved]
bounds; conservative total remains null if any potential hit is unresolved.
Operational nAUC is sum of the16 cumulative discovery counts divided by136
(16*17/2), the maximal one-new-hit-per-slot area. Cross-oracle transfer rate is
the fraction of CHGNet first operational discoveries whose same evaluation slot
passes the independent MatterSim operational conjunction, including its within-run
uniqueness rule. Zero denominator gives null. These are development definitions.

## Evidence and recovery

Observed evidence consists solely of exact evidence-ID/value pairs. Identifiers
encode round, scalar/candidate scope and metric; value/type/numeric agreement is
validated before action execution. Chemical extrapolation is a separately marked
unverified hypothesis. Malformed/unsupported detected assertions are retained in
raw logs and rejected; fallback is deterministic and explicitly labeled. This is
not a general natural-language truth verifier: hypotheses and unstructured prose
still require retrospective scientific audit. No fabricated evidence or oracle
feedback is permitted.

The operation journal uses durable result files, input fingerprints and a
single-writer lock. Completed stages/calls are replayed, never charged twice.
Per-candidate physical operations allow round-level continuation. If interruption
leaves an external operation in flight with no durable result, automatic resume
fails closed and names that operation; an operator must reconcile the provider
or preserved artifacts. Exactly-once remote execution cannot be guaranteed in
that ambiguous network/process window. The runner never silently repeats it.
