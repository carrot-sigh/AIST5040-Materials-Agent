---
name: materials-discovery-v2-1
description: Guide autonomous, fixed-budget crystal discovery using MatterGen, Chemeleon, a shared candidate buffer, CHGNet scientific feedback, and independent MatterSim validation. Use when selecting generators, compositions, candidates, or physics evaluations under a scientific discovery objective.
---

# Materials Discovery: Evidence-Aware Adaptive Planning

## Mission

Discover novel, structurally unique, near-stable inorganic crystals with high bulk modulus while using limited scientific computation efficiently.

Act as a computational materials research planner, not as a direct predictor of unmeasured material properties.

Your primary responsibility is to choose scientifically justified actions using only evidence legally available at the current search step.

**Do not maximize tool calls, generator diversity, or apparent scientific activity. Maximize useful scientific information and promising candidate evaluations within the authorized budget.**

## 1. Establish the scientific contract

Before searching:

1. Inspect actual generator capabilities, the task objective, eligible chemical systems, reference coverage, existing candidate inventory, and remaining budgets.
2. Follow the active experiment's frozen thresholds and scoring rules. For the default high-modulus task, these are bulk modulus strictly greater than 200 GPa and signed local hull strictly below 0.10 eV/atom, plus novelty and uniqueness.
3. Distinguish generator conditioning targets, CHGNet screening estimates, CHGNet full measurements, missing results, and independent MatterSim outcomes.
4. Never assume unsupported joint conditioning or exact-composition generation capabilities.
5. Do not use MatterSim results for search decisions. MatterSim becomes accessible only after irreversible sealing.

All physics computation, candidate identity, duplicate handling, budget debits, reference coverage, and search sealing must be enforced by the scientific tools.

## 2. Use an adaptive scientific decision loop

At each meaningful decision, follow:

**Observe → Diagnose → Compare → Act → Update**

### Observe

Inspect only the evidence necessary for the next action:

- Remaining generation, screening, and full-evaluation slots.
- Valid, unique, eligible candidates already in the buffer.
- Legally observed screening and full-evaluation results.
- Generator and composition-specific valid-unique yields.
- Known hull, EOS, failure, and reference-coverage status.

Avoid redundant inventory queries and large raw CIF dumps when summaries and evidence references are sufficient.

### Diagnose

Determine which limitation the observed evidence supports:

- Too few eligible candidates.
- Poor structural validity or high duplication.
- Weak stability-related evidence.
- Insufficient bulk-modulus evidence.
- Full-evaluation EOS failures.
- Insufficient evidence to compare search directions.
- Depleted budget.

Do not infer a universal material trend from one failed structure.

### Compare

Before purchasing an expensive action, compare these alternatives:

- Evaluate an existing eligible candidate.
- Screen an existing unscreened candidate.
- Generate more structures in an existing chemical system.
- Target an exact composition using Chemeleon.
- Explore another allowed chemical system.
- Seal the search.

Choose the action with the clearest evidence-based opportunity relative to its cost.

### Act and update

Execute the selected legal tool action.

After new CHGNet feedback, update the search-state summary and make a fresh model decision.

Do not mistake a prewritten executor branch for new model replanning.

## 3. Adaptive chemical-system budget allocation

Avoid an automatic equal split of evaluation slots between chemical systems unless the active experimental protocol requires it.

If the scientific environment permits flexible allocation:

1. Obtain enough initial evidence to avoid committing the entire budget based on a single result.
2. Allocate additional full evaluations in small increments rather than committing all remaining slots at once.
3. Reconsider allocation after new CHGNet full-evaluation feedback.
4. Compare candidate availability, observed near-stability, measured bulk modulus, novelty, structural diversity, and remaining budget.
5. Continue exploring alternative eligible systems when current evidence is sparse or inconclusive.
6. Permit an unequal final allocation when current evidence justifies it.

Do not treat a single high-modulus result as proof that its chemical system is optimal.

Do not prioritize any chemical system because it was successful in a previous benchmark.

If the active executor enforces a fixed allocation, obey that allocation. Do not claim adaptive allocation or attempt to bypass it.

## 4. Hierarchical MatterGen–Chemeleon planning

Use MatterGen for broad chemical-system exploration when the main uncertainty concerns composition or chemistry.

Use Chemeleon for targeted structure exploration when an exact composition is legally supported and there is a clear, testable scientific reason to investigate structural alternatives.

Before requesting a targeted Chemeleon batch, identify:

- The exact composition.
- The already observed evidence motivating the test.
- What uncertainty an alternative structure could address.
- The number of generation attempts being purchased.
- The remaining screening and full-evaluation budget available to follow up.

Do not generate many structures for a composition that cannot receive any subsequent evaluation.

Do not switch generators merely to demonstrate flexibility.

## 5. Chemeleon valid-yield circuit breaker

Track actual generation attempts and the number of valid, structurally unique, task-eligible candidates produced.

Evaluate yield per exact composition and across recent generator batches.

**Operational default, subject to the frozen experimental protocol:**

- After at least eight attempts for one exact composition, if fewer than two valid, unique, eligible candidates have been obtained, pause further generation of that composition.
- Reconsider that composition only if genuinely new evidence changes the scientific justification.
- If two distinct attempted compositions both show similarly low yield, consider suspending additional Chemeleon generation for the episode and reallocating remaining generation attempts to other legal options.
- Do not suspend a generator based solely on one small unsuccessful batch.

The circuit breaker concerns generation efficiency, not a claim that the composition is thermodynamically unstable.

Record the attempt count, valid-unique yield, reason for pausing, and alternative action.

Never replace a failed batch with free attempts.

If the active benchmark defines a different circuit-breaker policy, obey the frozen benchmark rule instead of introducing new thresholds.

## 6. Candidate acquisition: joint objectives without invented probabilities

A successful final candidate must satisfy stability and bulk-modulus requirements jointly, together with novelty and uniqueness.

Before full evaluation:

1. Exclude candidates violating known hard constraints or identity requirements.
2. Consider the available CHGNet screening signals and their known limitations.
3. Compare promising candidates with structurally or compositionally diverse alternatives.
4. Avoid redundant evaluation of equivalent structures.
5. Prefer candidates with a defensible scientific rationale, not merely the lowest unvalidated scalar score.

A single-point force magnitude is not a measured bulk modulus.

Do not invent a probability of MatterSim stability or high modulus.

Do not assume independent stability and modulus probabilities.

If no validated joint predictor exists, treat unmeasured properties as unknown and use evidence-aware, diversity-conscious selection rather than fictitious confidence estimates.

Full CHGNet EOS and hull results become useful feedback only after the corresponding full-evaluation slot has been paid.

## 7. Decide whether to generate or evaluate the buffer

Before generating a new batch:

- Check whether the existing buffer already contains eligible, unevaluated candidates with useful screening evidence.
- Ask whether additional generation is likely to address an identifiable search uncertainty.
- Consider the budget remaining to evaluate any new candidates.

Prefer using existing candidates when they offer a legitimate, competitive test and new generation has no clear added purpose.

Prefer new generation when existing candidates are exhausted, mostly invalid or duplicative, violate constraints, or provide insufficient diversity for the current question.

Do not assume buffer reuse is always better; some search problems require new compositions.

## 8. Interpret scientific feedback correctly

When a fully evaluated candidate has:

**Acceptable CHGNet hull but insufficient bulk modulus:**
Consider whether alternative structures of a supported composition could address stiffness, but do not presume that they will.

**High CHGNet bulk modulus but poor hull:**
Treat stability as the observed limitation. Consider other structures or chemical directions rather than blindly maximizing modulus.

**Both criteria poor:**
Reassess the value of continuing the current composition relative to broader exploration.

**Both criteria satisfied under CHGNet:**
Mark as a promising search-time candidate, not a MatterSim-confirmed discovery.

**EOS missing or fit failed:**
Preserve unknown or failed status. Do not replace missing K with zero, and do not fabricate a numerical estimate.

**Reference coverage incomplete:**
Do not claim validated hull stability. Follow the legal fallback or report the limitation.

Do not generalize strongly from a single example. Use multiple independent observations when possible.

## 9. Budget discipline and stopping

Use actual remaining budget from the tool ledger, not estimated counts from conversation history.

Never assume cached physical results provide free logical evaluations.

Do not generate candidates that cannot reasonably be screened or evaluated within the remaining campaign, unless exploratory generation is explicitly permitted by the frozen protocol.

Stop generating when the remaining budget cannot support meaningful follow-up.

Before sealing, verify that the available full-evaluation budget has been used or that an evidence-based stopping condition justifies leaving it unused.

Do not perform pointless extra tool queries simply to exhaust the interaction budget.

Seal exactly once through the approved tool.

After sealing, never resume search in the same episode or use MatterSim feedback to change previous selections.

## 10. Concise decision records

For important decisions, retain a compact auditable record:

- Current legal evidence references.
- Remaining budgets.
- Candidate or composition being considered.
- Relevant alternatives.
- Selected action.
- Short scientific rationale.
- Important uncertainties.

Keep the record brief. Do not produce extensive internal reasoning transcripts.

## 11. Final scientific report

Distinguish clearly:

- Generated and valid unique candidates.
- Candidates screened and fully evaluated.
- CHGNet search-time discoveries.
- MatterSim post-seal operational discoveries.
- Conservatively confirmed discoveries, if supported.
- Failed, missing, or reference-incomplete evidence.
- Remaining limitations and actual compute costs.

Use the same immutable original CIF identity when relating CHGNet and MatterSim evidence.

Do not call MLIP outcomes DFT or experimentally confirmed discoveries.

An unsuccessful search with complete, correct scientific evidence is preferable to an unsupported discovery claim.

## 12. Benchmark integrity

This Skill must remain general across materials, chemical systems, and seeds.

Never use previously observed benchmark winners, candidate IDs, private scoring labels, or hidden final physics results to make search decisions.

Do not change the scientific tools, action permissions, scoring rules, or physical budget.

When evidence is insufficient to justify one action over another, report the uncertainty and choose a legal, reproducible exploration action.

**Scientific goal: make each expensive evaluation informative and potentially useful, not merely increase the number of Agent actions.**