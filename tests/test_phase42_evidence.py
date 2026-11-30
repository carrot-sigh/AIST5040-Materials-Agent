from copy import deepcopy
import pytest

from materials_agent.search.evidence_v2 import Outcome, typed_catalog, validate, validate_references
from materials_agent.search.grounded_planner import evidence_catalog


def history():
    payload = {"allowed_action_pool": ["B-C-Ti", "B-C-V"],
               "previous_selected_chemical_systems": ["B-C-Ti", "B-C-V"],
               "feedback_history": [
                   {"scalar": {"bulk_modulus_gpa": {"maximum": 220.0}, "operational_hits": 1},
                    "diagnostic_candidates": [{"candidate_id": "candidate-A", "bulk_modulus_gpa": 215,
                                               "classification": "unresolved", "private_reason": "ignore"}]},
                   {"scalar": {"bulk_modulus_gpa": {"maximum": 240.0}}}]}
    payload["evidence_catalog"] = evidence_catalog(payload)
    return payload


def decision(payload):
    key = "history.0.scalar.bulk_modulus_gpa.maximum"
    return {"selected_chemical_system": "B-C-Ti", "claims": [
        {"evidence_id": key, **deepcopy(typed_catalog(payload)[key])}],
        "limitations": ["no_confirmed_thermodynamic_stability"],
        "unverified_hypotheses": ["selected_system_may_contain_high_k_candidates"]}


def test_valid_scoped_model_prediction_with_limitation_and_hypothesis():
    p = history()
    assert validate(decision(p), p).outcome is Outcome.PASS
    assert not any(key.endswith("private_reason") for key in typed_catalog(p))


@pytest.mark.parametrize(("field", "value", "code"), [
    ("evidence_id", "not an evidence ID", "unknown_evidence_identifier"),
    ("kind", "observed_fact", "claim_kind_mismatch"),
    ("value", 240, "numerical_inconsistency"),  # exists elsewhere, still wrong scoped number
    ("value", True, "evidence_value_mismatch"),
    ("scope", {"round": 2, "chemical_system": "B-C-V", "candidate_id": None}, "scope_mismatch"),
    ("scope", {"round": 1, "chemical_system": "B-C-Ti", "candidate_id": "candidate-A"}, "scope_mismatch"),
])
def test_valid_limitation_cannot_mask_claim_error(field, value, code):
    p = history()
    d = decision(p)
    d["claims"][0][field] = value
    result = validate(d, p)
    assert result.outcome is Outcome.REJECT
    error, = result.diagnostics
    assert error.error_code == code
    assert error.offending_span.startswith("/claims/0")


@pytest.mark.parametrize("text", [
    "No candidates are confirmed stable, but the others are proven stable.",
    "Not all candidates lack confirmed stability.",
    "The candidate is not without confirmed thermodynamic stability.",
    "We cannot rule out that the sample is not stable.",
    "The candidate may be stable because its bulk modulus is 240 GPa.",
])
def test_ambiguous_or_mixed_prose_cannot_be_smuggled_into_limitation(text):
    p = history()
    d = decision(p)
    d["limitations"].append(text)
    assert validate(d, p).diagnostics[0].error_code == "outside_vocabulary"


def test_review_requires_correction_not_automatic_acceptance():
    p = history()
    d = decision(p)
    d["claims"] = []
    assert validate(d, p).outcome is Outcome.REVIEW


def test_candidate_identity_and_unresolved_classification_require_matching_scope():
    p = history()
    d = decision(p)
    key = "history.0.diagnostic_candidates.0.classification"
    d["claims"].append({"evidence_id": key, **deepcopy(typed_catalog(p)[key])})
    assert validate(d, p).outcome is Outcome.PASS
    d["claims"][-1]["scope"]["candidate_id"] = "some-other-candidate"
    assert validate(d, p).diagnostics[0].error_code == "scope_mismatch"


def test_reference_only_schema_asserts_immutable_claim_and_points_to_bad_reference():
    p = history()
    catalog = typed_catalog(p)
    key = "history.0.scalar.bulk_modulus_gpa.maximum"
    d = {"selected_chemical_system": "B-C-Ti", "evidence_ids": [key],
         "unverified_hypotheses": [], "limitations": ["no_confirmed_thermodynamic_stability"]}
    assert validate_references(d, p, catalog).outcome is Outcome.PASS
    d["evidence_ids"].append(key)
    diagnostic, = validate_references(d, p, catalog).diagnostics
    assert diagnostic.error_code == "duplicate_evidence" and diagnostic.offending_span == "/evidence_ids/1"
    d["evidence_ids"] = ["nonexistent"]
    assert validate_references(d, p, catalog).diagnostics[0].error_code == "unknown_evidence_identifier"
    d["value"] = 99
    assert validate_references(d, p, catalog).diagnostics[0].error_code == "missing_or_extra_fields"
