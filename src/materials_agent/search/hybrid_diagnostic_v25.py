"""Falsification wire: cite a CHGNet failure, then predict transfer to another arm."""
from .correction_v2 import correct
from .evidence_v2 import Outcome, Validation, enum, issue, obj, schema_errors
from .hybrid_reasoner import publish_evidence, validate_prior
from .hybrid_wire_v2 import WIRE_RULES, RepairedPriorReasoner, schema_v2
from .journal import save


VERSION = "falsification_v1"
MECHANISMS = ("competing_phase", "decomposition_instability", "insufficient_bulk_modulus")
SUSCEPTIBILITY = ("less_vulnerable", "similarly_vulnerable", "more_vulnerable", "unknown")
INSTRUCTIONS_V25 = """Assess each allowed chemical system exactly once. Never
select an action. Use relative scores in [0,1], not probabilities. Use only
the supplied evidence and the schema vocabulary. Counts and compositions are
records; hull distances, competing phases and computed properties are CHGNet
predictions, not physical measurements or confirmed thermodynamic stability.
""" + WIRE_RULES + """
Use falsification and cross-system transfer, not a rationale for retrying a failed
system with minor stoichiometry tweaks. Return hypothesis=null for every arm.
The latest_failure_* records describe CHGNet predictions from the latest tested
system, not confirmed mechanisms. For each UNVISITED arm, when a latest failure
record exists, use transfer to cite one such record in source_evidence_id and
name its mechanism: competing_phase, decomposition_instability, or
insufficient_bulk_modulus. Compare the target arm's susceptibility to that of
the tested system. This is an unverified prediction: use unknown if evidence is
insufficient. Give relatively higher scores to unvisited systems predicted to
be less vulnerable; do not present absence of observations as evidence of
success. Use transfer=null for visited arms, or if no latest_failure_* records
exist. Keep evidence_ids local to the arm being scored; only transfer may cite
the tested system. On correction use the original evidence and diagnostics only.
"""


def add_latest_failure(context, rounds):
    # No scalar reward or retry hypotheses on this diagnostic wire.
    evidence = [r for r in context["evidence_catalog"] if r["metric"] not in ("reward_distribution", "hypotheses")]
    if rounds:
        latest = rounds[-1]
        rows = latest["candidates"]
        unstable = [r for r in rows if r["endpoints"]["operational"]["components"]["near_hull_local"] is False]
        phrases = sorted({p["formula"] for r in unstable
                          for p in (r["hull_sensitivity"]["expanded_all"].get("decomposition") or [])})
        low_k = sum(r["endpoints"]["operational"]["components"]["bulk_modulus"] is False for r in rows)
        for mechanism, count, phases in (
                ("decomposition_instability", len(unstable), []),
                ("competing_phase", sum(bool(r["hull_sensitivity"]["expanded_all"].get("decomposition"))
                                        for r in unstable), phrases),
                ("insufficient_bulk_modulus", low_k, [])):
            if count:
                evidence.extend(publish_evidence([(
                    f"latest_failure_{mechanism}", latest["chemical_system"], latest["round"], "model_prediction",
                    {"mechanism": mechanism, "failing_slots": count, "competing_phase_formulas": phases},
                )]).values())
    return {**context, "evidence_catalog": evidence, "diagnostic_prompt_version": VERSION}


def diagnostic_schema(context):
    schema = schema_v2(context)
    row = schema["properties"]["action_priors"]["items"]
    row["properties"]["hypothesis"] = {"type": "null"}
    row["properties"]["transfer"] = {"anyOf": [obj({
        "source_evidence_id": {"type": "string"}, "mechanism": enum(*MECHANISMS),
        "relative_susceptibility": enum(*SUSCEPTIBILITY),
    }), {"type": "null"}]}
    row["required"].append("transfer")
    return schema


def validate_diagnostic(value, context, catalog):
    schema = diagnostic_schema(context)
    props = schema["properties"]["action_priors"]["items"]["properties"]
    transfer = props["transfer"]["anyOf"][0]
    props["transfer"] = {"type": ["object", "null"]}
    errors = list(schema_errors(value, schema))
    if errors:
        return Validation(Outcome.REJECT, tuple(errors))
    rows = value["action_priors"]
    legacy = validate_prior({"action_priors": [{k: v for k, v in r.items() if k != "transfer"} for r in rows]},
                            context, catalog)
    errors.extend(legacy.diagnostics)
    history = context["previous_selected_chemical_systems"]
    latest = {k: r for k, r in catalog.items() if history and r["scope"]["chemical_system"] == history[-1]
              and r["scope"]["round"] == len(history) and r["kind"] == "model_prediction"
              and r["metric"] in {"latest_failure_" + m for m in MECHANISMS}}
    for i, row in enumerate(rows):
        path = f"/action_priors/{i}/transfer"
        link = row["transfer"]
        required = bool(latest) and row["chemical_system"] not in history
        if not required:
            if link is not None:
                errors.append(issue("transfer_not_applicable", path, "Return null: no cross-system transfer applies."))
        elif link is None:
            errors.append(issue("missing_transfer", path, "Compare this unvisited arm using a latest failure record.",
                                tuple(latest)))
        else:
            structural = list(schema_errors(link, transfer, path))
            errors.extend(structural)
            if not structural:
                source = latest.get(link["source_evidence_id"])
                if source is None or source["metric"] != "latest_failure_" + link["mechanism"]:
                    errors.append(issue("transfer_evidence_mismatch", path,
                                        "Use a latest failure evidence ID and its corresponding mechanism.", tuple(latest)))
    return Validation(Outcome.REJECT if errors else Outcome.PASS, tuple(errors))


class FalsificationReasoner(RepairedPriorReasoner):
    def assess(self, context, key):
        if context.get("diagnostic_prompt_version") != VERSION or context["feedback_mode"] != "diagnostic":
            raise ValueError("missing falsification diagnostic context")
        catalog = {r["evidence_id"]: r for r in context["evidence_catalog"]}
        params = dict(model=self.config.model, temperature=self.config.temperature,
                      max_output_tokens=self.config.max_output_tokens, instructions=INSTRUCTIONS_V25,
                      text={"format": {"type": "json_schema", "name": "phase7_falsification_v1",
                                       "strict": True, "schema": diagnostic_schema(context)}})

        def record(row):
            save(self.root / "validation" / key / f"{row['attempt']}.json", row)

        result = correct(self.client.responses.create, params, context,
                         lambda value: validate_diagnostic(value, context, catalog), record,
                         attempts=self.config.max_attempts)
        return sorted(({**r, "claims": [catalog[k] for k in r["evidence_ids"]]} for r in result["action_priors"]),
                      key=lambda r: r["chemical_system"])
