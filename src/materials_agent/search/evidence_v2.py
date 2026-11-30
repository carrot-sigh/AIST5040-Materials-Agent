"""Offline validation for the closed Phase 4.2 scientific claim vocabulary."""
from dataclasses import dataclass
from enum import Enum
import math
import re


class Outcome(str, Enum):
    PASS = "PASS"
    REVIEW = "REVIEW"
    REJECT = "REJECT"


@dataclass(frozen=True)
class Diagnostic:
    error_code: str
    offending_span: str  # JSON pointer, not untrusted response text
    claimed_scope: dict | None
    required_evidence: tuple[str, ...]
    suggested_fix_direction: str


@dataclass(frozen=True)
class Validation:
    outcome: Outcome
    diagnostics: tuple[Diagnostic, ...] = ()


def issue(code, path, fix, evidence=(), scope=None):
    return Diagnostic(code, path, scope, tuple(evidence), fix)


def obj(properties):
    return dict(type="object", properties=properties, required=list(properties),
                additionalProperties=False)


def enum(*values):
    return dict(type="string", enum=list(values))


def array(items):
    return dict(type="array", items=items)


HYPOTHESES = (
    "selected_system_may_contain_high_k_candidates",
    "selected_system_may_contain_novel_candidates",
    "selected_system_may_contain_near_hull_candidates",
)
LIMITATIONS = (
    "no_experimental_confirmation",
    "no_confirmed_thermodynamic_stability",
    "approximate_reference_hull",
    "model_predictions_not_measurements",
    "limited_sample",
    "no_prior_search_observations",
)
STRING = dict(type="string")
SCHEMA = obj({
    "selected_chemical_system": STRING,
    "claims": array(obj({
        "kind": enum("observed_fact", "model_prediction"),
        "evidence_id": STRING,
        "value": {"type": ["number", "string", "boolean", "null"]},
        "scope": obj({"round": {"type": "integer"}, "chemical_system": STRING,
                      "candidate_id": {"type": ["string", "null"]}}),
    })),
    "unverified_hypotheses": array(enum(*HYPOTHESES)),
    "limitations": array(enum(*LIMITATIONS)),
})
REFERENCE_SCHEMA = obj({
    "selected_chemical_system": STRING,
    "evidence_ids": array(STRING),
    "unverified_hypotheses": array(enum(*HYPOTHESES)),
    "limitations": array(enum(*LIMITATIONS)),
})


def schema_errors(value, schema, path=""):
    expected = schema["type"]
    types = {"object": (dict,), "array": (list,), "integer": (int,),
             "number": (int, float), "string": (str,), "null": (type(None),),
             "boolean": (bool,)}
    options = [expected] if isinstance(expected, str) else expected
    if not any(type(value) in types[t] for t in options) or (
            type(value) is float and not math.isfinite(value)):
        yield issue("invalid_type", path, "Use the exact schema type.")
        return
    if "enum" in schema and value not in schema["enum"]:
        yield issue("outside_vocabulary", path, "Use an allowed term; do not add prose.")
    if expected == "object":
        if set(value) != set(schema["properties"]):
            yield issue("missing_or_extra_fields", path, "Use exactly the schema fields.")
        for key, child in schema["properties"].items():
            if key in value:
                yield from schema_errors(value[key], child, f"{path}/{key}")
    if expected == "array":
        for i, item in enumerate(value):
            yield from schema_errors(item, schema["items"], f"{path}/{i}")


def typed_catalog(payload):
    """Bind each legacy ID to its acquisition scope, not the selected action.

    Copy only numerical/boolean feedback and enumerated classification/status
    leaves. Free-form reasons and backend paths are not scientific claims.
    """
    catalog = {}
    for identity, value in payload["evidence_catalog"].items():
        match = re.fullmatch(r"history\.(\d+)\.(scalar|diagnostic_candidates)\.(.+)", identity)
        if not match:
            continue
        index, channel, metric = match.groups()
        index = int(index)
        candidate = None
        if channel == "diagnostic_candidates":
            slot, metric = metric.split(".", 1)
            candidate = payload["feedback_history"][index][channel][int(slot)]["candidate_id"]
        if isinstance(value, str) and (not metric == "classification"
                                      or value not in {"unresolved", "hit", "non_hit"}):
            continue
        # Metrics of a fitted property, hull, proxy, and all derived
        # classifications are model outputs, even when accurately reported.
        observed = metric in {"allocated_slots", "unused_slots", "candidate_count",
                              "attempted_candidates", "relaxation_successes"}
        catalog[identity] = {
            "kind": "observed_fact" if observed else "model_prediction",
            "scope": {"round": index + 1,
                      "chemical_system": payload["previous_selected_chemical_systems"][index],
                      "candidate_id": candidate},
            "value": value,
        }
    return catalog


def evidence_errors(decision, catalog, pool):
    if decision["selected_chemical_system"] not in pool:
        yield issue("outside_action_pool", "/selected_chemical_system",
                    "Select from the original action pool.")
    seen = set()
    for i, claim in enumerate(decision["claims"]):
        path = f"/claims/{i}"
        identity = claim["evidence_id"]
        expected = catalog.get(identity)
        if expected is None:
            # Do not echo unknown IDs/scope strings in a correction request.
            yield issue("unknown_evidence_identifier", path + "/evidence_id",
                        "Use an exact ID from the supplied catalog.")
            continue
        scope = claim["scope"]
        if scope != expected["scope"]:
            yield issue("scope_mismatch", path + "/scope", "Copy the scope bound to the ID.",
                        (identity,), scope)
        if identity in seen:
            yield issue("duplicate_evidence", path, "Keep only one occurrence of this evidence ID.", (identity,), scope)
        seen.add(identity)
        a, b = claim["value"], expected["value"]
        numeric = type(a) in (int, float) and type(b) in (int, float)
        if (not numeric and type(a) is not type(b)) or a != b:
            yield issue("numerical_inconsistency" if numeric else "evidence_value_mismatch",
                        path + "/value", "Copy the recorded value exactly.", (identity,), scope)


def semantic_errors(decision, catalog, history):
    for i, claim in enumerate(decision["claims"]):
        identity = claim["evidence_id"]
        if identity in catalog and claim["kind"] != catalog[identity]["kind"]:
            yield issue("claim_kind_mismatch", f"/claims/{i}/kind",
                        "Preserve the source kind; a model prediction is not an observation.",
                        (identity,), catalog[identity]["scope"])
    for i, limitation in enumerate(decision["limitations"]):
        if limitation == "no_prior_search_observations" and history:
            yield issue("limitation_contradicted", f"/limitations/{i}",
                        "Search history exists; use a different applicable limitation.")


def validate(decision, payload, catalog=None):
    structural = tuple(schema_errors(decision, SCHEMA))
    if structural:
        return Validation(Outcome.REJECT, structural)
    catalog = typed_catalog(payload) if catalog is None else catalog
    grounding = tuple(evidence_errors(decision, catalog, payload["allowed_action_pool"]))
    semantic = tuple(semantic_errors(decision, catalog, payload["previous_selected_chemical_systems"]))
    if grounding or semantic:
        return Validation(Outcome.REJECT, grounding + semantic)
    if not decision["limitations"]:
        return Validation(Outcome.REVIEW, (issue("missing_limitation", "/limitations",
                                                "State an applicable benchmark limitation."),))
    selected = decision["selected_chemical_system"]
    if selected in payload["previous_selected_chemical_systems"] and not any(
            c["scope"]["chemical_system"] == selected for c in decision["claims"]):
        relevant = tuple(k for k, row in catalog.items()
                         if row["scope"]["chemical_system"] == selected)[:3]
        return Validation(Outcome.REVIEW, (issue("missing_revisit_evidence", "/claims",
                                                "Cite existing evidence for the system being revisited.",
                                                relevant, {"chemical_system": selected}),))
    return Validation(Outcome.PASS)


def expand_references(decision, catalog):
    return {**{k: v for k, v in decision.items() if k != "evidence_ids"},
            "claims": [{"evidence_id": key, **{k: catalog[key][k] for k in ("value", "scope", "kind")}}
                       for key in decision["evidence_ids"]]}


def validate_references(decision, payload, catalog):
    """Wire protocol asserts a row by reference; the model cannot retype its value/scope."""
    errors = tuple(schema_errors(decision, REFERENCE_SCHEMA))
    if errors:
        return Validation(Outcome.REJECT, errors)
    unknown = tuple(issue("unknown_evidence_identifier", f"/evidence_ids/{i}",
                          "Use an exact ID from the supplied catalog.")
                    for i, key in enumerate(decision["evidence_ids"]) if key not in catalog)
    if unknown:
        return Validation(Outcome.REJECT, unknown)
    result = validate(expand_references(decision, catalog), payload, catalog)
    diagnostics = tuple(Diagnostic(d.error_code,
                                   re.sub(r"^/claims(?:/(\d+))?.*$",
                                          lambda m: "/evidence_ids" + ("/" + m.group(1) if m.group(1) else ""),
                                          d.offending_span),
                                   d.claimed_scope, d.required_evidence, d.suggested_fix_direction)
                        for d in result.diagnostics)
    return Validation(result.outcome, diagnostics)
