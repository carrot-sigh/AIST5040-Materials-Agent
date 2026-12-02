"""CHGNet-scoped V3 scalar, diagnostic, and direct action reasoning."""
from .correction_v2 import correct
from .diagnostic_short_ids import ScopedEvidence, SCOPE_RULE
from .evidence_v2 import Outcome, Validation, array, enum, issue, obj, schema_errors
from .hybrid_diagnostic_v26 import INSTRUCTIONS as DIAGNOSTIC
from .hybrid_reasoner import INSTRUCTIONS as SCALAR, validate_prior
from .hybrid_wire_v2 import WIRE_RULES, schema_v2 as scalar_schema
from .journal import save
from .prior_differentiation import RULE
from .v3_acquisition import standardize_prior


def enforce_spread(result, rows, arms):
    if result.outcome is not Outcome.PASS:
        return result
    scores = {row["chemical_system"]: row["prior_score"] for row in rows}
    if not any(standardize_prior(scores, arms).values()):
        return Validation(Outcome.REJECT, (issue("flat_prior_scores", "/action_priors",
                                               "Differentiate relative scores without inventing observations."),))
    return result


class V3Reasoner:
    def __init__(self, dispatch, config, folder, *, require_non_flat=True):
        self.dispatch, self.config, self.folder = dispatch, config, folder
        self.require_non_flat = require_non_flat

    def _correct(self, key, name, instructions, wire, schema, check):
        pc = self.config
        params = dict(model=pc.model, temperature=pc.temperature, max_output_tokens=pc.max_output_tokens,
                      instructions=instructions, text={"format": {"type": "json_schema", "name": name,
                                                                   "strict": True, "schema": schema}})
        directory = self.folder / "validation" / key
        return correct(self.dispatch.for_round(key).responses.create, params, wire, check,
                       lambda row: save(directory / f"{row['attempt']}.json", row), attempts=pc.max_attempts)

    def assess(self, context, key):
        if context["source_backend"] != "chgnet":
            raise ValueError("V3 reasoning requires CHGNet context")
        arms = context["allowed_action_pool"]
        diagnostic = context["feedback_mode"] == "diagnostic"
        if diagnostic:
            scoped = ScopedEvidence(context)
            wire, schema, catalog = scoped.wire, scoped.schema(), scoped.catalog
            instructions = DIAGNOSTIC.replace(
                "Compare scores within the unvisited arms when evidence supports a distinction;\n"
                "scores on visited arms cannot break a tie among unvisited arms.", "") + SCOPE_RULE
        else:
            wire, schema = context, scalar_schema(context)
            catalog = {row["evidence_id"]: row for row in context["evidence_catalog"]}
            instructions = SCALAR + WIRE_RULES

        def validate(value):
            if diagnostic:
                canonical, result = scoped.validate(value)
            else:
                canonical, result = value, validate_prior(value, context, catalog)
            return enforce_spread(result, canonical["action_priors"], arms) if (
                self.require_non_flat and result.outcome is Outcome.PASS) else result

        parsed = self._correct(key, "v3_action_priors", instructions + (RULE if self.require_non_flat else ""),
                               {**wire, "active_arms": arms}, schema, validate)
        if diagnostic:
            parsed, _ = scoped.validate(parsed)
        return [{**row, "claims": [catalog[token] for token in row["evidence_ids"]]}
                for row in parsed["action_priors"]]

    def select(self, context, key):
        scoped = ScopedEvidence(context)
        arms = scoped.wire["allowed_action_pool"]
        tokens = [token for token in scoped.aliases if any(token in scoped.local[arm] for arm in arms)]
        schema = obj({"chemical_system": enum(*arms), "evidence_ids": {
            **array(enum(*tokens)), "minItems": 1, "maxItems": 4,
        }})

        def validate(value):
            issues = tuple(schema_errors(value, schema))
            if not issues:
                ids = value["evidence_ids"]
                if len(set(ids)) != len(ids) or set(ids) - set(scoped.local[value["chemical_system"]]):
                    issues = (issue("invalid_local_evidence_token", "/evidence_ids",
                                    "Cite distinct local evidence IDs for the selected system."),)
            return Validation(Outcome.REJECT if issues else Outcome.PASS, issues)

        parsed = self._correct(key, "v3_direct_diagnostic", """
Select one system for this round based on the supplied CHGNet observations and coverage.
Balance exploration with exploitation. Optimize novel, unique, high-modulus near-hull discovery.
Cite only local evidence for the selected system. Return the selected system directly.
""" + SCOPE_RULE, scoped.wire, schema, validate)
        return dict(selected_chemical_system=parsed["chemical_system"], decision_source="direct_llm_diagnostic",
                    evidence_ids=parsed["evidence_ids"])
