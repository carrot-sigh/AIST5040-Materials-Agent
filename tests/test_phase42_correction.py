import json
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, APITimeoutError, RateLimitError
from materials_agent.agent.openai_planner import PlannerConfig
from materials_agent.search.correction_v2 import correct, CorrectedPlanner, LocalFailure
from materials_agent.search.dispatch_v2 import DurableDispatch
from materials_agent.search.evidence_v2 import validate, typed_catalog
from test_phase42_evidence import history, decision


def config():
    return PlannerConfig(model="gpt-test", max_attempts=5, temperature=0, max_output_tokens=2600)


def test_correction_contains_specific_errors_and_original_evidence_only():
    p = history()
    good = decision(p)
    bad = decision(p)
    bad["claims"][0]["value"] = 999
    outputs = iter([bad, good])
    requests, records = [], []
    context = {"allowed_action_pool": p["allowed_action_pool"], "evidence_catalog": typed_catalog(p)}
    def send(**params):
        requests.append(json.loads(params["input"]))
        return SimpleNamespace(status="completed", id="test", output_text=json.dumps(next(outputs)))
    assert correct(send, {}, context, lambda d: validate(d, p), records.append) == good
    second = requests[1]
    feedback = second.pop("validation_feedback")
    assert second == requests[0] == context
    assert feedback["diagnostics"][0]["error_code"] == "numerical_inconsistency"
    assert feedback["existing_evidence"] == {good["claims"][0]["evidence_id"]:
                                             typed_catalog(p)[good["claims"][0]["evidence_id"]]}
    assert "999" not in str(feedback)


@pytest.mark.parametrize("variant", ["scalar", "diagnostic", "oneshot"])
def test_identical_five_attempt_exhaustion_no_fallback(tmp_path, variant):
    p = history()
    if variant == "oneshot":
        p.update(previous_selected_chemical_systems=[], feedback_history=[], evidence_catalog={})
    p.update(source_backend="chgnet", objective="test", remaining_generation_budget=16,
             remaining_evaluation_budget=4, action_reference_coverage=[], feedback_variant=variant)
    calls = []
    def send(**kw):
        calls.append(json.loads(kw["input"]))
        return SimpleNamespace(status="completed", id="test", output_text="{}")
    planner = CorrectedPlanner(SimpleNamespace(responses=SimpleNamespace(create=send)), config(), tmp_path,
                               oneshot_rounds=2 if variant == "oneshot" else None)
    with pytest.raises(LocalFailure, match="validation_exhausted"):
        planner.select_system(p)
    assert len(calls) == 5
    assert "validation_feedback" not in calls[0]
    assert all("validation_feedback" in call for call in calls[1:])
    if variant == "oneshot":
        assert all("evidence_catalog" not in call for call in calls)


@pytest.mark.parametrize("kind", ["timeout", "rate", "connection", "bug"])
def test_transport_not_semantically_retried(tmp_path, kind):
    calls = []
    request = httpx.Request("POST", "https://example.invalid")
    def send(**_):
        calls.append(True)
        if kind == "timeout":
            raise APITimeoutError(request)
        if kind == "rate":
            raise RateLimitError("rate limit", response=httpx.Response(429, request=request), body=None)
        if kind == "connection":
            raise APIConnectionError(request=request)
        raise AttributeError("unexpected bug")
    path = tmp_path / "api_ledger.json"
    client = DurableDispatch(SimpleNamespace(responses=SimpleNamespace(create=send)), path, config(), .30, 5)
    with pytest.raises(AttributeError if kind == "bug" else LocalFailure):
        correct(client.create, dict(model="gpt-test", temperature=0, max_output_tokens=2600), {}, None, None)
    assert len(calls) == 1
    row, = json.loads(path.read_text())["requests"]
    assert row["state"] == ("http_rejected_no_retry" if kind == "rate" else "dispatch_pending_or_indeterminate")
    assert row["estimated_usd"] is None and row["reserved_usd"] > 0
    if kind != "rate":
        with pytest.raises(LocalFailure, match="api_uncertain_dispatch"):
            correct(client.create, dict(model="gpt-test", temperature=0, max_output_tokens=2600), {}, None, None)
        assert len(calls) == 1


def test_transport_caps_fail_globally_before_dispatch(tmp_path):
    client = DurableDispatch(None, tmp_path / "ledger.json", config(), .0001, 1)
    with pytest.raises(ValueError, match="resource limit"):
        client.create(model="gpt-test", temperature=0, max_output_tokens=2600)
    assert not client.path.exists()


def test_controller_hard_ceiling():
    with pytest.raises(ValueError, match="ceiling"):
        correct(None, {}, {}, None, None, attempts=6)
