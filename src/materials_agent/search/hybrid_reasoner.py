"""Constrained scientific priors and same-oracle, next-visit hypothesis checks."""
from collections import Counter
import json

from .correction_v2 import correct
from .evidence_v2 import (LIMITATIONS, Outcome, Validation, array, enum, issue, obj, schema_errors,
                          validate_references)
from .journal import digest, save


METRICS = ("operational_hits", "near_hull_local", "bulk_modulus", "novel", "duplicate_count")
RATIONALES = ("explore_unobserved_system", "exploit_observed_signal", "probe_observed_failure", "insufficient_evidence")
ADVANTAGES = ("high_k_potential", "near_hull_potential", "novelty_potential", "exploration_value")
RISKS = ("weak_near_hull_performance", "low_bulk_modulus", "low_novelty", "duplicate_structures",
         "reference_incompleteness", "insufficient_observations")
INSTRUCTIONS = """Assess every allowed chemical system, exactly once. Do not select an action.
Provide relative prior scores from zero to one, NOT probabilities or calibrated uncertainty.
Use only the supplied evidence; cite only evidence scoped to that system. Counts and compositions
are records; calculated properties, hull distances, competing phases and rewards are CHGNet model
predictions, not physical measurements. Do not claim confirmed thermodynamic stability.
Use controlled rationale, advantage, risk and limitation terms, not free prose.
Diagnostic mode may propose at most one unverified next-visit hypothesis per action; 'minimum_count'
predicts at least count passes (or duplicate records) and 'maximum_count' predicts at most count.
Only revise old hypotheses via the observed outcomes provided; do not claim more than a single test.
Scalar mode must return null for all hypotheses. Validate against the original evidence and use
the original input with diagnostics if asked to correct."""


def prior_schema(actions):
    return obj({"action_priors": array(obj({
        "chemical_system": enum(*actions), "prior_score": {"type": "number"},
        "evidence_ids": array({"type": "string"}), "rationale": enum(*RATIONALES),
        "expected_advantages": array(enum(*ADVANTAGES)), "potential_failures": array(enum(*RISKS)),
        "uncertainty": enum("no_action_observations", "limited_observations"), "limitations": array(enum(*LIMITATIONS)),
        "hypothesis": {"anyOf": [obj({"metric": enum(*METRICS),
                                     "direction": enum("minimum_count", "maximum_count"),
                                     "count": {"type": "integer"}}), {"type": "null"}]},
    }))})


def validate_prior(value, context, catalog):
    actions = context["allowed_action_pool"]
    schema = prior_schema(actions)
    # The inherited local schema checker does not use anyOf. Validate the
    # discriminated nullable object independently after checking its container.
    prop = schema["properties"]["action_priors"]["items"]["properties"]
    h = prop["hypothesis"]["anyOf"][0]
    prop["hypothesis"] = {"type": ["object", "null"]}
    # schema_errors descends only into single-type objects.
    ds = list(schema_errors(value, schema))
    if ds:
        return Validation(Outcome.REJECT, tuple(ds))
    rows = value["action_priors"]
    if sorted(r["chemical_system"] for r in rows) != sorted(actions):
        return Validation(Outcome.REJECT, (issue("action_coverage", "/action_priors", "Return each allowed system exactly once."),))
    history = context["previous_selected_chemical_systems"]
    for i, row in enumerate(rows):
        path = f"/action_priors/{i}"
        a = row["chemical_system"]
        if not 0 <= row["prior_score"] <= 1:
            ds.append(issue("prior_range", path + "/prior_score", "Score must be in [0,1]."))
        if row["uncertainty"] != ("limited_observations" if a in history else "no_action_observations"):
            ds.append(issue("uncertainty_scope", path + "/uncertainty", "Base uncertainty on visits to this system."))
        if not row["expected_advantages"] or not row["potential_failures"]:
            ds.append(issue("missing_tradeoff", path, "Report an advantage and a possible failure."))
        if len(row["evidence_ids"]) > 4:
            ds.append(issue("too_many_citations", path + "/evidence_ids", "Cite at most four relevant rows."))
        scoped = {k: v for k, v in catalog.items() if v["scope"]["chemical_system"] == a}
        old = validate_references({"selected_chemical_system": a, "evidence_ids": row["evidence_ids"],
                                   "unverified_hypotheses": [], "limitations": row["limitations"]}, context, scoped)
        for d in old.diagnostics:
            ds.append(issue(d.error_code, path + d.offending_span, d.suggested_fix_direction,
                            d.required_evidence, d.claimed_scope))
        hyp = row["hypothesis"]
        if hyp is not None:
            errors = list(schema_errors(hyp, h, path + "/hypothesis"))
            ds.extend(errors)
            if not errors and (context["feedback_mode"] != "diagnostic" or not
                               0 <= hyp["count"] <= context["evaluation_slots_per_round"] or
                               (hyp["direction"], hyp["count"]) in
                               (("minimum_count", 0), ("maximum_count", context["evaluation_slots_per_round"]))):
                ds.append(issue("invalid_hypothesis_test", path + "/hypothesis",
                                "Use null or a nontrivial next-visit count in diagnostic mode only."))
    return Validation(Outcome.REJECT if ds else Outcome.PASS, tuple(ds))


def publish_evidence(rows):
    """Generate stable aliases from method-local CHGNet records only."""
    evidence = {}
    for metric, a, rnd, kind, value in rows:
        scope = dict(chemical_system=a, round=rnd, candidate_id=None)
        identity = "e" + digest([metric, scope])[:12]
        if identity in evidence:
            raise ValueError("duplicate prior evidence")
        evidence[identity] = dict(evidence_id=identity, metric=metric, scope=scope, kind=kind,
                                  value=json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else value)
    return evidence


def hypothesis_history(rounds):
    hypotheses = []
    for record in rounds:
        action = record["chemical_system"]
        for row in record["decision"].get("scientific_assessments", []):
            if row["hypothesis"] is not None:
                hypotheses.append(dict(hypothesis_id=f"h{record['round']}-{row['chemical_system']}",
                                       proposed_action=row["chemical_system"], supporting_evidence=row["claims"],
                                       expected=row["hypothesis"], observed_outcome=None, status="untested"))
        for h in hypotheses:
            if h["status"] != "untested" or h["proposed_action"] != action:
                continue
            rows = record["candidates"]
            name = h["expected"]["metric"]
            if name == "operational_hits":
                observed = [bool((r.get("registry") or {}).get("discovery_credit", {}).get("operational"))
                            for r in rows]
            elif name == "duplicate_count":
                observed = [not r["registry"]["structurally_first"] if r.get("registry") else None for r in rows]
            else:
                observed = [r["endpoints"]["operational"]["components"][name] for r in rows]
            count = observed.count(True)
            threshold = h["expected"]["count"]
            enough = len(rows) == record["logical_budget"]["evaluation_slots"] and None not in observed
            passed = count >= threshold if h["expected"]["direction"] == "minimum_count" else count <= threshold
            h.update(observed_outcome={"round": record["round"], "count": count,
                                       "valid_slots": len(observed) - observed.count(None)},
                     status=("supported" if passed else "contradicted") if enough else "inconclusive")
    return hypotheses


def context_for(payload, rounds, mode):
    if payload["source_backend"] != "chgnet" or mode not in ("scalar", "diagnostic"):
        raise ValueError("hybrid feedback must be scoped CHGNet history")
    diagnostic = mode == "diagnostic"
    actions = sorted(payload["allowed_action_pool"])
    width = 4
    evidence = []
    coverage = {r["chemical_system"]: r for r in payload["action_reference_coverage"]}
    tracker = hypothesis_history(rounds) if diagnostic else []
    for a in actions:
        past = [rd for rd in rounds if rd["chemical_system"] == a]
        counts = [len(rd["candidates"]) for rd in past]
        rewards = [rd["mean_reward"] for rd in past]
        # Unvisited actions have admissible evidence of limited coverage/budget,
        # but no invented reward or measured failure pattern.
        metrics = {"visits": len(past), "evaluation_slots_consumed": len(past) * width,
                   "evaluated_candidates": sum(counts), "reward_distribution": rewards,
                   "reference_coverage": {k: v for k, v in coverage[a].items() if k != "chemical_system"}}
        observed = set(metrics) - {"reward_distribution"}
        if diagnostic:
            candidates = [c for rd in past for c in rd["candidates"]]
            if any(c["backend"] != "chgnet" for c in candidates):
                raise ValueError("non-CHGNet diagnostic source")
            for k in ("near_hull_local", "bulk_modulus", "novel"):
                vals = [c["endpoints"]["operational"]["components"][k] for c in candidates]
                n = len(vals) - vals.count(None)
                metrics[k] = {"pass": vals.count(True), "observed": n, "rate": vals.count(True) / n if n else None}
            registry = [c["registry"] for c in candidates if c.get("registry")]
            duplicates = sum(not r["structurally_first"] for r in registry)
            metrics.update(operational_hits=sum(bool(r["discovery_credit"]["operational"]) for r in registry),
                           duplicates={"count": duplicates, "observed": len(registry),
                                       "rate": duplicates / len(registry) if registry else None},
                           compositions=dict(Counter(c["formula"] for c in candidates)),
                           competing_phases=dict(Counter(
                               (p["formula"] + ":" + p["reference_id"]) for c in candidates
                               for p in (c["hull_sensitivity"]["expanded_all"].get("decomposition") or []))),
                           hypotheses=[{k: v for k, v in h.items() if k != "supporting_evidence"}
                                       for h in tracker if h["proposed_action"] == a])
            observed.add("compositions")
        for k, v in metrics.items():
            evidence.append((k, a, len(rounds), "observed_fact" if k in observed else "model_prediction", v))
    return dict(source_backend="chgnet", allowed_action_pool=actions, feedback_mode=mode,
                previous_selected_chemical_systems=payload["previous_selected_chemical_systems"],
                evaluation_slots_per_round=width, remaining_generation_budget=payload["remaining_generation_budget"],
                remaining_evaluation_budget=payload["remaining_evaluation_budget"],
                evidence_catalog=list(publish_evidence(evidence).values()))


class PriorReasoner:
    def __init__(self, client, config, root):
        self.client, self.config, self.root = client, config, root

    def assess(self, context, key):
        catalog = {r["evidence_id"]: r for r in context["evidence_catalog"]}
        params = dict(model=self.config.model, temperature=self.config.temperature,
                      max_output_tokens=self.config.max_output_tokens, instructions=INSTRUCTIONS,
                      text={"format": {"type": "json_schema", "name": "phase7_action_priors", "strict": True,
                                       "schema": prior_schema(context["allowed_action_pool"])}})
        def record(row):
            save(self.root / "validation" / key / f"{row['attempt']}.json", row)
        result = correct(self.client.responses.create, params, context,
                         lambda value: validate_prior(value, context, catalog), record,
                         attempts=self.config.max_attempts)
        assessments = [{**r, "claims": [catalog[k] for k in r["evidence_ids"]]} for r in result["action_priors"]]
        return sorted(assessments, key=lambda r: r["chemical_system"])
