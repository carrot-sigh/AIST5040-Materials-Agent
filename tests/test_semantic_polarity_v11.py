"""Offline polarity/evidence regressions. No SDK, calculator, or physical calls."""
import ast
from copy import deepcopy
import inspect
import json
from pathlib import Path

import pytest
from materials_agent.search import grounded_planner as old
from materials_agent.search import grounded_planner_v11 as new
from materials_agent.search.semantic_polarity_v11 import audit_prose


def payload():
    p = {"allowed_action_pool": ["B-C-Ti"], "feedback_history": [
        {"scalar": {"bulk_modulus_gpa": {"maximum": 220.0}, "operational_hits": 1}}]}
    p["evidence_catalog"] = new.evidence_catalog(p)
    return p


def decision(text, field="decision_rationale"):
    d = {"selected_chemical_system": "B-C-Ti", "observed_physical_evidence": [],
         "unverified_hypotheses": [], "decision_rationale": "Proceed cautiously.",
         "identified_risks": ["Incomplete references."]}
    d[field] = text if field == "decision_rationale" else [text]
    return d


@pytest.mark.parametrize("text", [
    "The candidate has confirmed thermodynamic stability.",
    "The candidate is thermodynamically stable.",
    "The candidate is stable.",
    "The candidate has proven stability.",
    "The material is experimentally proven.",
])
def test_positive_stability_without_proof_is_rejected(text):
    assert "unsupported_positive_stability_assertion" in new.validate_grounded(decision(text), payload())


@pytest.mark.parametrize("text", [
    "No confirmed thermodynamic stability.",
    "There is no confirmed thermodynamic stability.",
    "The candidate does not have confirmed thermodynamic stability.",
    "Absence of confirmed thermodynamic stability limits confidence.",
    "Lack of confirmed thermodynamic stability remains.",
    "Without confirmed thermodynamic stability we remain cautious.",
    "There is no evidence for confirmed thermodynamic stability.",
    "Thermodynamic stability has not been confirmed.",
    "Thermodynamic stability is not confirmed.",
    "Thermodynamic stability remains unconfirmed.",
    "Thermodynamic stability remains unknown.",
    "There is uncertainty in thermodynamic stability.",
    "Stability is not yet confirmed thermodynamic stability.",
])
def test_absence_of_confirmation_is_not_positive_assertion(text):
    assert new.validate_grounded(decision(text), payload()) == []


def test_original_negated_example_in_hypothesis():
    d = decision("Despite no confirmed thermodynamic stability (near_hull_local pass rate 0.0), "
                 "the system has one operational hit.", "unverified_hypotheses")
    assert old.validate_grounded(d, payload()) == ["unsupported_or_forbidden_oracle_assertion"]
    assert new.validate_grounded(d, payload()) == []


def test_unverified_prediction_requires_hypothesis_field():
    text = "The candidate might be thermodynamically stable."
    assert new.validate_grounded(decision(text, "unverified_hypotheses"), payload()) == []
    assert "prediction_must_remain_unverified" in new.validate_grounded(decision(text), payload())


@pytest.mark.parametrize("text", [
    "No confirmed thermodynamic stability, but this candidate is thermodynamically stable.",
    "No confirmed thermodynamic stability and the second candidate is stable.",
    "No confirmed thermodynamic stability; the sample has confirmed thermodynamic stability.",
    "Thermodynamic stability is not confirmed. The sample is stable.",
    "No confirmed thermodynamic stability but there is no confirmed stability.",
])
def test_mixed_clauses_do_not_inherit_negation(text):
    issues = new.validate_grounded(decision(text), payload())
    if "but there is no" in text:
        assert issues == []
    else:
        assert "unsupported_positive_stability_assertion" in issues


@pytest.mark.parametrize("text", [
    "It is not not confirmed thermodynamic stability.",
    "It is not unconfirmed thermodynamic stability.",
    "The candidate is not without confirmed thermodynamic stability.",
    "We cannot rule out confirmed thermodynamic stability.",
    "This is not necessarily confirmed thermodynamic stability.",
    "Not only confirmed thermodynamic stability is established.",
])
def test_double_negation_or_ambiguous_scope_fails_closed(text):
    assert "scientific_claim_requires_review" in new.validate_grounded(decision(text), payload())


def test_negative_property_is_not_proved_by_absence_of_confirmation():
    assert "negative_property_claim_requires_review" in new.validate_grounded(
        decision("The candidate is not thermodynamically stable."), payload())


@pytest.mark.parametrize("text", [
    "None are confirmed stable due to incomplete references.",
    "None are confirmed stable discoveries.",
    "Thermodynamic stability is not fully confirmed.",
    "High bulk modulus does not guarantee thermodynamic stability.",
    "Missing references introduce uncertainty in confirming thermodynamic stability.",
])
def test_general_absence_and_uncertainty_forms(text):
    assert new.validate_grounded(decision(text), payload()) == []


@pytest.mark.parametrize("text", [
    "Materials may not be thermodynamically stable.",
    "Missing references may reveal it is not stable.",
    "Operational hits may not translate to confirmed stable materials.",
])
def test_explicit_unverified_negative_risks_are_not_certainties(text):
    assert new.validate_grounded(decision(text, "identified_risks"), payload()) == []


def test_ambiguous_stability_criterion_is_review_not_automatic_acceptance():
    assert "scientific_claim_requires_review" in new.validate_grounded(
        decision("All candidates exceed the threshold for confirmed stability."), payload())


def test_positive_model_fact_needs_specific_valid_citation():
    d = decision("The bulk modulus maximum is 220 GPa.")
    assert "unsupported_positive_model_fact" in new.validate_grounded(d, payload())
    d["observed_physical_evidence"] = [
        {"evidence_id": "history.0.scalar.bulk_modulus_gpa.maximum", "value": 220.0}]
    assert new.validate_grounded(d, payload()) == []
    d["observed_physical_evidence"][0]["value"] = 250
    assert any("numerical_inconsistency" in i for i in new.validate_grounded(d, payload()))


def test_approximate_hit_citation_does_not_confirm_global_stability():
    d = decision("The candidate has confirmed thermodynamic stability.")
    d["observed_physical_evidence"] = [{"evidence_id": "history.0.scalar.operational_hits", "value": 1}]
    assert "unsupported_positive_stability_assertion" in new.validate_grounded(d, payload())


@pytest.mark.parametrize("text", ["MatterSim predicts stability.", "No ground-truth labels are available."])
def test_oracle_restriction_is_not_disabled_by_negation(text):
    assert "unsupported_or_forbidden_oracle_assertion" in new.validate_grounded(decision(text), payload())


def test_uncited_or_mismatched_observed_claim_remains_rejected():
    d = decision("No confirmed thermodynamic stability.")
    d["observed_physical_evidence"] = [{"evidence_id": "invented", "value": True}]
    assert "unknown_evidence_identifier" in new.validate_grounded(d, payload())


def test_schema_prompts_and_entire_planning_method_are_unchanged():
    assert new.SYSTEM_PROMPT == old.SYSTEM_PROMPT and new.SCHEMA == old.SCHEMA
    assert new.PROMPT_VERSION == old.PROMPT_VERSION
    def syntax(function):
        return ast.dump(ast.parse(inspect.getsource(function).lstrip()), include_attributes=False)
    # Class methods have indentation, so compare normalized source.
    import textwrap
    assert ast.dump(ast.parse(textwrap.dedent(inspect.getsource(new.GroundedPlanner.select_system)))) == \
           ast.dump(ast.parse(textwrap.dedent(inspect.getsource(old.GroundedPlanner.select_system))))
    assert syntax(new.evidence_catalog) == syntax(old.evidence_catalog)


def test_two_original_responses_keep_original_rejections_but_fix_polarity():
    root = Path(__file__).resolve().parents[1]
    path = root / "results/formal_phase4_v1/seed101/paired/api_requests.jsonl"
    records = [json.loads(s) for s in path.read_text().splitlines()]
    records = [r for r in records if r["decision_key"] == "scalar_2"]
    assert len(records) == 2
    for record in records:
        p = json.loads(record["request"]["input"])
        assert record["grounding_issues"] == ["unsupported_or_forbidden_oracle_assertion"]
        assert old.validate_grounded(record["decision"], p) == record["grounding_issues"]
        assert new.validate_grounded(record["decision"], p) == []
        assert any(t["polarity"] == "absence_of_confirmation"
                   for t in audit_prose(record["decision"], p)["traces"])
