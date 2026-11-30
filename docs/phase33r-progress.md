# Phase 3.3R — final resource validation (2026-11-29)

Status: authorized smoke and clean paired development runs completed. This is
not a formal comparison or benchmark freeze. No GPT V2 source, historical
experiment, scientific selection logic, threshold, reference set or matcher was
modified. No commit/push. Existing project source/config/result files matched
the pre-run hash snapshot; all385 frozen/history hashes passed.

## MatterGen Direct

Downloaded the official `microsoft/mattergen` `ml_bulk_modulus` model at pinned
revision `5244495dd9a979ff71abc7548a0b14b9deb0069a`. The weight file is
511,777,406 bytes and SHA256
`67f7f5e28695776ed285a293b30160f8b546063cbac4a763a36f6ca3f6242db6`, matching
the predeclared identity. Pinned `config.yaml`: 7,414 bytes, SHA256
`4313ef58d14b14941434a33e6003e77a3b168e53cececa268384555edeef8e2a`.

Seed48/49 generated all16 requested candidates (8 each), with no replacement.
All16 were structurally valid. 12 passed the elemental rule;4 failed it. **All16
were outside the four-system action pool**, so shared reference coverage did not
support their candidate hull evaluation and zero entered SPE selection or high-
cost evaluation. The four evaluation slots remained unused; CHGNet/MatterSim
candidate relaxations, EOS, S.U.N.P. and physical candidate labels are null/not
computed, not zero-valued science. Thus generation/rejection/budget plumbing was
validated; Direct's eligible-candidate physics evaluation remains unvalidated.

No system restrictions were changed and no replacement generation occurred.
The rejection CSV identifies every generated CIF, its formula, forbidden
elements, pool miss and validity. Original CIFs and logs are preserved.
Generation wall time142.253s; whole first invocation142.601s (includes startup and
the generated candidates' pre-screen route). GPU kernel time is null. No
reference calculations or API calls were part of Direct.

## Network and reliability

Authenticated non-generation `/v1/models` through required local SSH proxy
`127.0.0.1:17897` returned HTTP200 and listed configured `gpt-4.1-mini`.
This followed earlier Phase3.3 observations of local CONNECT resets. The
successful result validates the current route at test time, not durable tunnel
availability.

The alternating Scalar/Diagnostic reliability test passed **20/20**, with no
timeouts, invalid JSON, invalid decisions, retries or fallback. Response model
was `gpt-4.1-mini-2025-04-14`. Token usage:333,294 total (318,620 input;14,674
output). Mean latency11.262s, total summed request latency225.248s. At standard text
rates listed on the [official OpenAI model page](https://developers.openai.com/api/docs/models/gpt-4.1-mini),
estimated usage cost was USD0.1308048 (Scalar10 calls USD0.0234048; Diagnostic10
calls USD0.1074). The page currently marks this model/snapshot deprecated; there
is no shutdown date listed. Account invoice amounts are unavailable, not
substituted with estimates.

Real One-Shot used exactly one accepted call (150 tokens; estimated USD0.0000792)
and durably stored `B-N-Ti → B-C-V` before generation or physics feedback. Its
sequence was read unchanged for both rounds. Seed50/51 generated16 total; all16
were structurally valid,15 matched the selected exact chemical system, and15
entered successful SPE. Four candidates were selected; all4 CHGNet relaxations
and EOS fits succeeded. MatterSim independently evaluated the same original
candidate CIFs after sealing; all4 relaxations and EOS fits succeeded.

Both models: operational S.U.N.P.@4=0; conservative confirmed=0, unresolved=0,
conclusive non-hit=4; high-K3/4, novel4/4, unique4/4, stability pass0/4. CHGNet
local-hull lower bounds were0.13225,0.15237,0.15800,0.16982 eV/atom. MatterSim
values were0.21479,0.26424,0.27021,0.34680 eV/atom. K values were CHGNet
191.19,231.51,254.19,286.38 GPa; MatterSim192.36,230.09,214.30,255.49 GPa.
All are local approximate-hull development measurements, not global hull proofs.
One-Shot runtime: generation156.046s; SPE1.357s; both-model candidate equilibrium
7.234s; EOS12.092s; whole invocation191.339s. Cache hits0; new reference
computations0; GPU kernel seconds null.

## EXP-006B clean pair (seed45)

All seven required decisions succeeded in one API attempt each: shared
initial1, Scalar feedback3, Diagnostic feedback3. No fallback, failure, retry,
unknown request cost or seed restart. The methods selected the **same system
sequence**: B-C-Ti in all four rounds, with matched seeds45–48. Hence all valid
generation/physical artifacts were identical and replayed from the shared
idempotent journal while each policy retained separate feedback, registries,
logical budgets and seals. Identical selections are the observed result, not an
assumption of policy equivalence.

Each method: 64 generation slots,64 structures,64 SPE screenings,16/16
high-cost candidate slots,16 CHGNet relaxations,16 CHGNet EOS fits,16 MatterSim
relaxations and16 MatterSim EOS fits. All32 model-specific relaxations/EOS fits
succeeded. The same four CHGNet candidate rounds and candidate CIFs fed only
each policy's own subsequent decisions. MatterSim started after both seals;
both seal manifests verified. No new reference calculation; energy cache hits0.

| Method/backend | Operational S.U.N.P.@16 | Conservative confirmed | Unresolved potential | Count bounds | Non-hits | nAUC |
|---|---:|---:|---:|---:|---:|---:|
| Scalar / CHGNet | 3 | 0 | 3 | [0,3] | 13 | 0.19853 |
| Diagnostic / CHGNet | 3 | 0 | 3 | [0,3] | 13 | 0.19853 |
| Scalar / MatterSim | 0 | 0 | 0 | [0,0] | 16 | 0 |
| Diagnostic / MatterSim | 0 | 0 | 0 | [0,0] | 16 | 0 |

The three CHGNet operational positives per method remain conservative unresolved
because coverage is incomplete; they are not confirmed thermodynamic discoveries.
MatterSim's independent classifications yield four stability non-hits per
round-combined trajectory and no transfers from the three CHGNet hits (transfer
numerator/denominator0/3; rate0). Scalar and Diagnostic produced identical
per-round rewards:0.73711,0.65967,0.71118,0.51740. Diagnostic cited supplied
candidate-level evidence identifiers in its later decisions; Scalar cited its
aggregate identifiers. All7 outputs passed exact action/evidence/schema checks.
Those checks do not prove semantic truth of chemical hypotheses. For the shared
initial decision, GPT correctly put extrapolation under unverified hypotheses;
references to Ti stiffness and approximate-reference counts are reasoning, not
new experimental evidence. This one development pair shows no measured outcome
difference and cannot establish Diagnostic superiority.

Search costs (the two policy histories each receive logical64→16 accounting):
64 physical generated structures total due to matched computation reuse,59 SPE
calls,32 candidate equilibrium operations (all new),32 EOS operations/224
volume optimizations, API wall67.099s for clean decisions, generation wall
373.879s shared, SPE2.115s, equilibrium21.165s, EOS41.785s. These are wall
times, not GPU kernel timing. MatterSim benchmark work is included as independent
evaluation after seals; final invocation wall-time includes process/model setup
as separately recorded. Reference costs remain zero.

Total Phase3.3R requests:28 (20 reliability,1 One-Shot,7 clean), all successful.
Estimated token-priced usage USD0.163480 total: reliability0.1308048,
One-Shot0.0000792, EXP-006B0.032596. Unknown-cost dispatched requests0;
actual provider invoice cost null. The hard authorization ledger stayed under
USD1, bounded request counts (20/1/14) and output tokens (<=2600). Its HTTP/API
dispatch metadata, exact request fingerprints, request bodies, token usage,
latencies and budget reservations are saved under `results/phase33r_20261129/`.
Secret-bearing request headers were not stored.

## Tests and artifacts

Full CPU suite: **186 passed, 30 warnings, 5.22s**; no skips/failures. No GPU
was used by tests. Real GPU generation/CHGNet/MatterSim smoke experiments did use
the existing two RTX5090 environment. No MatterGen/CHGNet/MatterSim training.
Phase-specific exact model package versions are recorded in
`results/phase33r_20261129/dependency_versions.json`.

Key outputs:

- `results/phase33r_20261129/checkpoint_audit.json`
- `results/phase33r_20261129/direct_validation.json`
- `results/phase33r_20261129/direct/generated_rejections.csv`
- `results/phase33r_20261129/api_reliability/summary.json`
- `results/phase33r_20261129/api_reliability/variant_summary.json`
- `results/phase33r_20261129/oneshot/complete_plan.json`
- `results/phase33r_20261129/oneshot/candidate_results.csv`
- `results/exp006b_seed45/summary.json` and `reports/`
- `results/phase33r_20261129/api_budget.json`
- `results/phase33r_20261129/final_audit.json`
- `results/phase33r_20261129/benchmark_freeze_proposal.json`

## Proposed freeze configuration (not frozen)

Provisional proposed allowed set (46):
Al, B, Ba, Bi, Br, C, Ca, Cl, Co, Cr, Cs, Cu, F, Fe, Ga, Ge, H, Hf, I, In,
K, Li, Mg, Mn, Mo, N, Na, Nb, Ni, O, P, Rb, Re, S, Sb, Se, Si, Sn, Sr,
Ta, Te, Ti, V, W, Zn, Zr.

Proposed forbidden set (72):
Ac, Ag, Am, Ar, As, At, Au, Be, Bh, Bk, Cd, Ce, Cf, Cm, Cn, Db, Ds, Dy, Er,
Es, Eu, Fl, Fm, Fr, Gd, He, Hg, Ho, Hs, Ir, Kr, La, Lr, Lu, Lv, Mc, Md, Mt,
Nd, Ne, Nh, No, Np, Og, Os, Pa, Pb, Pd, Pm, Po, Pr, Pt, Pu, Ra, Rf, Rg, Rh,
Rn, Ru, Sc, Sg, Sm, Tb, Tc, Th, Tl, Tm, Ts, U, Xe, Y, Yb.

This keeps the proposed exclusions and Z<=83 rule, but model input acceptance
and training coverage must not be conflated. MatterGen's element sampling mask,
CHGNet's model architecture and MatterSim's reported first-89-element domain
are not checkpoint-specific per-element training-frequency/accuracy proof. The
original proposal file supporting the designated exclusions is absent. Owner
must validate both facts and policy before formal approval.

Proposed formal action pool: B-C-Ti, B-C-V, B-N-Ti, B-N-V, exact frozen manifest
hashes from the current development pool. All four hulls are approximate local
model-consistent sets; failed/omitted phases are reported, missing elemental
terminals disable an action, incomplete-reference positive stability remains
conservative unresolved. No new references during a formal trajectory.

Proposed endpoints retain local Operational S.U.N.P. and conservative three-
state S.U.N.P. separately. Keep fixed dense reward
`dense-proximity-1`: weights stability0.4, K0.3, novelty0.15, uniqueness0.15;
incomplete-hull reward remains an optimistic auxiliary proxy. Preserve frozen
StructureMatcher settings and persistent within-policy, model-specific clusters;
first qualifying discovery credit only. MatterGen Direct remains chemistry-
unconditioned at K250GPa, followed by exact four-system and shared element/
structure filters; out-of-pool generation consumes a slot and is not replaced.

GPT proposal: model gpt-4.1-mini (deprecated page status, owner must select a
supported model before freeze), temperature0, max output2600, SDK retries0,
request timeout120s, connect10s, max two attempts per required decision,
no fallback in primary clean pair, no retry of ambiguous dispatched operations.
20/20 alternating reliability gate; stop on first failed trial. USD1 API cap is
for this authorized Phase3.3R task only, not a proposed formal-study budget.

Proposed primary metrics: MatterSim Operational S.U.N.P.@16 across fixed slots,
conservative confirmed/non-hit/unresolved counts and bounds. Secondary: CHGNet
operational signal, per-slot discovery curve/nAUC, cross-oracle transfer (null at
zero denominator), component rates, high-K and hull distributions, allocation,
duplicate/novel rates, wall and physical cost, GPU timing only if instrumented,
tokens and estimated API cost with invoice unavailable separately recorded.
Proposed formal seeds101–105, four rounds,64 generation slots and16 evaluation
slots per method, six methods (Random, LinUCB, Direct, One-Shot, Scalar,
Diagnostic). These are a proposal only; seeds require checking against prior
development exposure, budget approval, final GPT model selection and owner
acceptance of provisional local-hull limits. No multi-seed experiment is launched.

Benchmark status remains **not frozen**. EXP-006B successfully exercised the
full paired machinery but both policies chose the same system sequence and
produced identical outcomes; this supplies no evidence of policy superiority.
Direct's constrained chemical pool yielded zero eligible candidates, so its
physical candidate evaluation remains an open baseline compatibility issue.
Owner approval of the elemental policy, formal reference/pool protocol, Direct
baseline fairness treatment, and supported GPT model remains required.
