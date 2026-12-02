"""Opt-in anti-flat validation for both V2 wire formats."""
from .correction_v2 import correct
from .evidence_v2 import Outcome, Validation, issue
from .hybrid_diagnostic_v26 import INSTRUCTIONS as DIAGNOSTIC, schema_v2 as diagnostic_schema, validate_v2
from .hybrid_reasoner import INSTRUCTIONS as SCALAR, validate_prior
from .hybrid_wire_v2 import WIRE_RULES, schema_v2 as scalar_schema
from .journal import save


RULE = """
Rank the active_arms relative to one another. With two or more active arms
do not assign effectively identical prior scores to all of them. When
evidence is sparse use modest differences based on chemical bonding, phase
stability or susceptibility to competing phases, as uncertain scientific
judgment, not measured results. Never invent evidence IDs or failures.
This score rule does not change transfer eligibility or null requirements.
"""


def active_arms(context, scope):
    arms = context["allowed_action_pool"]
    if scope == "all_arms":
        return list(arms)
    if scope == "unvisited_only":
        visited = set(context["previous_selected_chemical_systems"])
        return [a for a in arms if a not in visited]
    raise ValueError("unknown prior scope")


def check_spread(value, result, active):
    if result.outcome is not Outcome.PASS or len(active) < 2:
        return result
    scores = [r["prior_score"] for r in value["action_priors"] if r["chemical_system"] in active]
    if max(scores) - min(scores) <= 1e-9:
        return Validation(Outcome.REJECT, (issue(
            "flat_prior_scores", "/action_priors",
            "Differentiate relative prior scores across the listed active arms. Use uncertain chemical reasoning "
            "without inventing evidence or changing which transfers must be null.",
        ),))
    return result


class DifferentiatedReasoner:
    """Legacy reasoners are not modified; this is selected only by the new flag."""
    def __init__(self, dispatch, config, folder, scope):
        self.dispatch, self.config, self.folder, self.scope = dispatch, config, folder, scope

    def assess(self, context, key):
        active = active_arms(context, self.scope)
        context = {**context, "active_arms": active}
        diagnostic = context["feedback_mode"] == "diagnostic"
        if diagnostic and context.get("diagnostic_prompt_version") != "falsification_v2":
            raise ValueError("differentiated diagnostic requires falsification_v2")
        catalog = {r["evidence_id"]: r for r in context["evidence_catalog"]}
        pc = self.config
        # Replace the v2 instruction specific to unvisited-only ranking; retain
        # all other scientific limitations, especially transfer eligibility.
        instructions = (DIAGNOSTIC.replace(
            "Never invent rank differences to break a tie.\nCompare scores within the unvisited arms when evidence supports a distinction;\n"
            "scores on visited arms cannot break a tie among unvisited arms.",
            "Do not invent observations to justify a rank difference.",
        ) if diagnostic else SCALAR + WIRE_RULES)
        params = dict(model=pc.model, temperature=pc.temperature, max_output_tokens=pc.max_output_tokens,
                      instructions=instructions + RULE, text={"format": {
                          "type": "json_schema", "name": "crn_diagnostic_v2" if diagnostic else "crn_scalar_v2",
                          "strict": True, "schema": (diagnostic_schema if diagnostic else scalar_schema)(context),
                      }})

        def validate(value):
            if diagnostic:
                normalized, result = validate_v2(value, context, catalog)
            else:
                normalized, result = value, validate_prior(value, context, catalog)
            return check_spread(normalized, result, active)

        def record(row):
            save(self.folder / "validation" / key / f"{row['attempt']}.json", row)

        client = self.dispatch.for_round(key)
        value = correct(client.responses.create, params, context, validate, record, attempts=pc.max_attempts)
        if diagnostic:
            value, _ = validate_v2(value, context, catalog)
        return sorted(({**r, "claims": [catalog[k] for k in r["evidence_ids"]]}
                       for r in value["action_priors"]), key=lambda r: r["chemical_system"])
