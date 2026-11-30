# Phase 4.1 amendment — benchmark phase4-v1.1

**Prepared and sealed for explicit owner approval; NO experiment authorized.**
Parent protocol: `benchmark/phase4-v1/PROTOCOL.md`, unchanged in its entirety.
This annex changes validator implementation, prospective cohort accounting, and
the requested statistical reporting plan—not scientific thresholds or prompts.

## Seed101 disposition

The entire six-method seed101 block is **ABORTED**, permanently retained under
phase4-v1. Cause: validator false-positive rejection. GPT API responses returned
successfully; search was partial; MatterSim did not start; primary endpoint is
**null**. No seed restart, extra attempt, fallback substitution, or new evaluation.

The additive authoritative status is
`results/formal_phase4_v1/seed101/ABORTED-status-phase41.json`.
Original statuses, completion manifest, candidates, CIFs, raw GPT responses,
validator traces, costs and failure evidence are byte-preserved. The overlay does
not rewrite them. None of the partial CHGNet results enter completed comparisons
or the new formal cohort. All six methods are treated consistently, including
those with sealed CHGNet searches.

## Exact defect and independent factual audit

Both Scalar round2 responses were rejected solely by the original
`unsupported_or_forbidden_oracle_assertion` rule. Its only regex match in each
response was `confirmed thermodynamic stability` within **“Despite no confirmed
thermodynamic stability”** in an unverified hypothesis. The rule discarded
polarity/scope. All 17 structured evidence citations (10+7) matched supplied IDs
and values. This is a validator defect, not an API connectivity failure.

That finding DOES NOT validate the entire responses. Independent content review
identifies:

- “most promising/highest … among tested/evaluated systems” has only one visited
  system behind it. At most it describes that visited subset; it cannot rank the
  full action pool or establish advantages for unvisited systems.
- Maximum K≈223/222.76, mean206.52, min183.55, K pass75%, and one operational hit
  agree with supplied aggregate values, but remain CHGNet/model-local evidence.
- “No candidates passed” matches zero Conservative near-hull passes among THREE
  valid labels; one additional candidate is unresolved, not a fourth failure.
- “High/favorable reward”, expected discovery advantages, novelty prospects and
  causal links are hypotheses/recommendations, not verified physical facts.
- No response establishes complete-reference stability. The second response
  explicitly says its operational hit is provisional.

This is a documented single offline audit, not the prespecified two-assessor
semantic audit. A whole-response unsupported-claim rate remains null. See
`seed101-failure-analysis.json` for exact citations, recorded/recomputed issues,
scope limitations and source hashes.

## Minimal implementation boundary

The original validator, planner, source manifest and every phase4-v1 artifact
remain untouched. New versioned files:

- `src/materials_agent/search/grounded_planner_v11.py`: retains the exact
  prompts, schema, evidence checks and ENTIRE planning-method implementation;
  replaces the single prose-substring rule with `audit_prose()`. An equivalent
  no-fallback/logging adapter binds the formal launcher to this version.
- `src/materials_agent/search/semantic_polarity_v11.py`: bounded English
  clause-local polarity guard, with explicit traces and blocking abstention.
- `validator.diff`: exact parent→versioned-planner diff plus full helper addition.
  `validator.json` pins all validator source and diff hashes.

Rules:

1. Never propagate negation/modality across punctuation or coordinating clauses.
2. Separate absence of confirmation, unresolved status and explicitly unverified
   prediction from an affirmative claim. Explicit negative risks with modality
   are uncertainty, not confirmed physical instability.
3. Double negation, ambiguous scope and ambiguous “threshold for confirmed
   stability” wording block for review. “Review” means validation failure under
   the existing attempt policy, NOT runtime human/fallback substitution.
4. An unsupported affirmative confirmed/global/thermodynamic-stability assertion
   remains rejected, even inside the hypothesis list or beside a negated clause.
   Approximate-hull/operational citations cannot establish that stronger property.
5. Denying proof does not establish physical instability. Definitive negative
   physical-property claims without adequate scope remain review cases.
6. Exact schema/action/evidence ID/value/type checks remain unchanged.
   A narrow explicit positive model-fact form (“bulk modulus maximum/mean/minimum
   is X GPa”) also requires a valid cited matching statistic and rounded value.
7. MatterSim/ground-truth oracle restrictions remain; negation does not authorize
   leaking or introducing hidden-oracle information.

**Limitations:** this is deliberately not a general English/NLP truth checker.
Only documented forms are recognized; unfamiliar scope can require review.
Numeric/causal/comparative prose is not globally certified. Manual semantic
reporting remains separate. No acceptance rate, policy reward or discovery result
was optimized, and no prompt/model/action preference changed.

During unsealed preparation, replay exposed additional ordinary absence and
uncertainty constructions (e.g. “none are confirmed stable”, “may not be stable”).
They received grammar-level regressions, not prompt changes. The initial draft
replay and test log are retained as `*-draft1.*`; only the final sealed validator
is the v1.1 implementation. No scientific execution occurred in either draft.

## Offline replay and tests

All 35 locally preserved compatible grounded-schema raw responses were replayed
without API calls or physical calculations. Original recorded/recomputed issues,
revised issues, source hashes and clause traces are in `offline-replay.json`.
One-Shot action sequences have no grounded-prose schema and are not misclassified
as replayed grounded responses.

- v1 accepted33; v1.1 accepted33. Counts alone are not equivalence: FOUR outcomes
  differ. The two false-positive Seed101 responses pass the revised bounded
  checks; two earlier Diagnostic development responses require ambiguity review.
- Historical request records and scientific outcomes never change.
- Final full CPU regression: **261 passed, 30 warnings**, no failures/skips.
  This includes54 new cases (48 polarity/evidence/source-preservation cases,
  three statistics cases and three v1.1 manifest/launch-boundary cases).
- CPU testing hides CUDA and blocks real network connections. The one frozen
  preparation-only test that assumes an empty results root runs its unchanged
  assertions against an isolated temporary root, not the real Seed101 history.
  This is a fixture adaptation, not an excluded or rewritten test.
- All30 warnings match the prior non-blocking categories; no new category or
  validator/statistics warning. See `warning-audit.json`.

## Prospective cohort

New formal cohort: **102,103,104,105,106**. Seeds102–105 retain their exact values;
106 is an explicitly predeclared additional seed replacing the aborted101
replicate at the protocol/cohort level. Seed101 is never silently replaced in
overall experiment accounting. Old v1 seeds102–105 are superseded/unexecuted;
their manifests remain immutable. `experiment-accounting.json` records both plans.
No future discretionary replacement or selective restart is permitted.

Thirty v1.1 manifests, six methods ×five seeds, retain five controlled methods
and a separate external Direct baseline. Four rounds,16 generation/four evaluation
slots per round,64→16 per method-seed. Matched generation seed rule remains
`1000*seed+round-1`; paired shared initial decision and independent subsequent
histories/registries remain unchanged. New output/cache namespace prevents any
use of aborted seed101 candidate caches as new cohort results.

## Unchanged scientific protocol

Machine validation asserts byte/value equality with v1 for the complete
`physical`, `api`, `planner_config`, `action_pool`, `elemental_policy`,
`dense_reward`, `reward_missing`, `uniqueness`, `reference_policy`, `budget`,
`endpoints`, `direct`, and required-dependency configurations.
Model/reference/prompt/dependency manifests are byte-identical copies.

This preserves strict hull<.1 eV/atom and K>200 GPa, reward.40/.30/.15/.15,
four-system restricted pool, Re blacklist, EOS, matching, all checkpoints,
reference energies/hulls and sensitivity memberships, conservative missingness,
CHGNet-only feedback, separate registries and MatterSim sealing gate.
GPT remains the same pinned snapshot, temperature0, max output2600, SDK retries0,
Grounded max2 attempts, One-Shot1, no uncertain-dispatch retry and no fallback.

## Statistical reporting amendment

Report per-seed raw values and discovery curves, means/sample SDs, paired raw
differences and paired standardized effect `dz=mean(d)/sample_sd(d)`. Undefined
quantities remain null; no zero imputation or omission of incomplete pairs.
Direct stays outside controlled inference.

Preserve two-sided exact paired sign-flip analysis, listing every planned pair.
**With five pairs its minimum two-sided p is .0625, never below .05.**
No statistical significance or diagnostic superiority is promised.

Uncertainty reporting is explicitly exploratory: 95% paired-mean Student-t
interval under independent approximately normal differences; a paired bootstrap
percentile sensitivity interval enumerates all n^n ordered resamples. Exact
enumeration does NOT imply exact frequentist coverage. At n<2 or zero variance,
both intervals and standardized effect are null rather than invented precision.
Raw mean differences are primary effect sizes; no reliable standardized-effect
interval is asserted at n=5. Intervals are not silently clipped. Report assumptions
and attrition alongside every complete-case estimate.

## Approval and commands

Safe offline validation:

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python scripts/phase41_execute.py validate
```

Regression reproduction:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:tests ../.venvs/mattergen/bin/python -m pytest -q tests -p phase41_isolation
```

Future execution uses the new `scripts/phase41_execute.py` and requires an
owner-approved COPY of `authorization-template.json` OUTSIDE the freeze with the
new config hash. Seed101 approval does not carry forward. Seed101 is rejected by
the new allowed cohort. Do not execute any manifest in this preparation phase.
Offline future analysis: `scripts/phase41_analyze.py --output <new-output.json>`.
No automatic model substitution or post-outcome protocol edit.
