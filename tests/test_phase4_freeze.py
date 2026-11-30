"""New freeze-boundary regressions only. All API/physics responses are local mocks."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase4_execute as execute
import phase4_analyze as analysis
from materials_agent.agent.openai_planner import PlannerConfig
from materials_agent.search.api_reliability import NoFallbackPlanner, CleanDecisionUnavailable
from materials_agent.search.baseline_policies import GPTOneShot
from materials_agent.search.journal import save

MODEL = "gpt-4.1-mini-2025-04-14"


def payload():
    return {"source_backend": "chgnet", "allowed_action_pool": ["B-C-Ti", "B-N-V"],
            "remaining_generation_budget": 64, "remaining_evaluation_budget": 16,
            "previous_selected_chemical_systems": [], "feedback_history": [], "evidence_catalog": {},
            "objective": "frozen local-hull objective"}


def decision():
    return {"selected_chemical_system": "B-C-Ti", "observed_physical_evidence": [],
            "unverified_hypotheses": ["Uncertain extrapolation."], "decision_rationale": "Uncertain choice.",
            "identified_risks": ["Incomplete reference coverage."]}


class Response:
    def __init__(self, output, status="completed", model=MODEL):
        self.output_text = json.dumps(output)
        self.status, self.model, self.id = status, model, "mock"
        self.usage = SimpleNamespace(input_tokens=20, output_tokens=10, total_tokens=30,
                                    input_tokens_details=SimpleNamespace(cached_tokens=0))

    def model_dump(self, **_):
        return {"output_text": self.output_text, "status": self.status, "model": self.model, "id": self.id}


def setup_planner(tmp_path, call, cap=1.3):
    raw = SimpleNamespace(responses=SimpleNamespace(create=call))
    client = execute.DurableClient(raw, tmp_path / "ledger.json", cap, MODEL, 14)
    planner = NoFallbackPlanner(PlannerConfig(model=MODEL, max_attempts=2, temperature=0,
                                              max_output_tokens=2600), client=client)
    planner.log_key = "mock_decision"
    return client, planner


def test_indeterminate_dispatch_never_reaches_legacy_retry(tmp_path):
    calls = []
    def timeout(**params):
        calls.append(params)
        raise TimeoutError("fixture")
    client, planner = setup_planner(tmp_path, timeout)
    with pytest.raises(execute.RequestStopped):
        planner.select_system(payload())
    with pytest.raises(execute.RequestStopped):
        planner.select_system(payload())
    ledger = execute.load(tmp_path / "ledger.json")
    assert len(calls) == len(ledger["requests"]) == 1
    assert ledger["requests"][0]["state"] == "dispatch_pending_or_indeterminate"
    assert ledger["requests"][0]["estimated_usd"] is None
    assert ledger["requests"][0]["reserved_usd"] > 0


def test_completed_invalid_response_gets_at_most_second_attempt(tmp_path):
    calls = []
    def call(**params):
        calls.append(params)
        return Response({} if len(calls) == 1 else decision())
    _, planner = setup_planner(tmp_path, call)
    assert planner.select_system(payload())["decision_source"] == "gpt"
    assert len(calls) == 2
    assert all(p["model"] == MODEL and p["temperature"] == 0 and p["max_output_tokens"] == 2600 for p in calls)
    assert all(p["text"]["format"]["strict"] for p in calls)


def test_two_rejected_responses_never_yield_primary_fallback(tmp_path):
    calls = []
    _, planner = setup_planner(tmp_path, lambda **p: calls.append(p) or Response({}))
    with pytest.raises(CleanDecisionUnavailable):
        planner.select_system(payload())
    assert len(calls) == 2


@pytest.mark.parametrize("status", ["in_progress", "queued", "incomplete", "failed", "cancelled"])
def test_noncompleted_response_never_retried(tmp_path, status):
    calls = []
    _, planner = setup_planner(tmp_path, lambda **p: calls.append(p) or Response(decision(), status=status))
    with pytest.raises(execute.RequestStopped):
        planner.select_system(payload())
    assert len(calls) == 1


def test_snapshot_drift_stops_without_substitution(tmp_path):
    calls = []
    _, planner = setup_planner(tmp_path, lambda **p: calls.append(p) or Response(decision(), model="other"))
    with pytest.raises(execute.RequestStopped):
        planner.select_system(payload())
    assert len(calls) == 1


def test_budget_precedes_dispatch(tmp_path):
    _, planner = setup_planner(tmp_path, lambda **p: pytest.fail("not authorized"), cap=0)
    with pytest.raises(execute.RequestStopped):
        planner.select_system(payload())
    assert not (tmp_path / "ledger.json").exists()


def test_oneshot_full_sequence_precommitted_and_not_replanned(tmp_path):
    calls = []
    client, planner = setup_planner(tmp_path, lambda **p: calls.append(p) or Response(
        {"chemical_system_sequence": ["B-C-Ti", "B-N-V", "B-C-Ti", "B-N-V"]}))
    path = tmp_path / "complete_plan.json"
    oneshot = GPTOneShot(client, planner.config, path, rounds=4)
    for index in range(4):
        p = payload()
        p["previous_selected_chemical_systems"] = ["B-C-Ti"] * index
        if index:
            p["feedback_history"] = [{"must_not_be_used_for_replanning": True}]
        selected = oneshot.select_system(p)
        assert path.exists()
        assert selected["selected_chemical_system"] == execute.load(path)["sequence"][index]
    assert len(calls) == 1 and "feedback_history" not in calls[0]["input"]


def test_authorization_required_even_with_valid_manifests(monkeypatch):
    monkeypatch.setattr(execute, "validate", lambda: ({}, []))
    monkeypatch.setattr(sys, "argv", ["phase4", "search", "--seeds", "101"])
    with pytest.raises(SystemExit):
        execute.main()


def test_all30_manifest_pairing_budgets_and_matched_seeds():
    c = execute.load(execute.FREEZE / "benchmark.json")
    rows = [execute.load(p) for p in (execute.FREEZE / "experiments").glob("*.json")]
    assert len(rows) == 30 and len({r["execution_group"] for r in rows}) == 25
    assert len({r["generation_seeds"][0] for r in rows}) == 5
    for seed in c["seeds"]:
        block = [r for r in rows if r["seed"] == seed]
        assert len({tuple(r["generation_seeds"]) for r in block}) == 1
        assert all(r["logical_budget"]["generation_slots"] == 64 and
                   r["logical_budget"]["evaluation_slots"] == 16 for r in block)
        pair = [r for r in block if r["method"] in ("scalar", "diagnostic")]
        assert pair[0]["config"] == pair[1]["config"] and pair[0]["output_dir"] == pair[1]["output_dir"]
        assert all(r["config"]["physical"] == c["physical"] for r in block)


def test_no_outcomes_are_imputed_for_unstarted_runs():
    rows = [execute.load(p) for p in (execute.FREEZE / "experiments").glob("*.json")]
    # Preparation has not created any formal output roots.
    assert all(not (execute.ROOT / r["output_dir"]).exists() for r in rows)
    report = analysis.analyze(rows)
    assert report["planned"] == report["not_started"] == 30 and report["completed"] == report["incomplete"] == 0
    assert report["paired_primary"]["n_complete_pairs"] == 0 and report["paired_primary"]["p_two_sided"] is None
    assert all(r["mattersim"]["operational_sunp"] is None and
               r["mattersim"]["operational_nAUC"] is None for r in report["runs"])
    assert all(not p["complete"] for p in report["paired_primary"]["pairs"])


def test_fixed_unused_slots_only_carry_when_complete():
    complete = analysis.metrics([], True)
    incomplete = analysis.metrics([], False)
    assert complete["operational_sunp"] == complete["operational_nAUC"] == 0
    assert len(complete["discovery_curve"]) == 16 and complete["unused_slots"] == 16
    assert incomplete["operational_sunp"] is incomplete["operational_nAUC"] is None
    assert incomplete["incomplete_operational_count_bounds"] == [0, 16]
    assert all(p["operational_hits"] is None for p in incomplete["discovery_curve"])
    assert all(v["among_observed"] is None for v in complete["component_pass_rates"].values())


def test_exact_paired_test_small_sample_limit():
    assert analysis.exact_paired([1] * 5)["p_two_sided"] == .0625
    assert analysis.exact_paired([0] * 5)["p_two_sided"] == 1
    assert analysis.exact_paired([])["p_two_sided"] is None


def test_candidate_intersection_uses_identity_not_counts():
    def hit(slot, sha):
        return {"slot": slot, "original_cif_sha256": sha,
                "endpoints": {"operational": {"status": "hit"}}}
    assert analysis.candidate_hits([hit(1, "A")]) & analysis.candidate_hits([hit(1, "B")]) == set()


def test_incomplete_stage_cannot_be_restarted(tmp_path, monkeypatch):
    # Run boundary refuses before constructing a physical pipeline or API client.
    c = execute.load(execute.FREEZE / "experiments/random-seed101.json")
    c = deepcopy(c)
    c["output_dir"] = str(tmp_path)
    save(tmp_path / "formal_status.json", {"status": "incomplete"})
    with pytest.raises(RuntimeError, match="no selective restart"):
        execute.run_group(c, "search", {})


@pytest.mark.parametrize("method", ["random", "linucb", "direct"])
def test_formal_launch_plumbing_with_empty_mock_physics(tmp_path, monkeypatch, method):
    import materials_agent.search.physics as physics
    import materials_agent.search.baseline_experiment as baseline
    m = deepcopy(execute.load(execute.FREEZE / f"experiments/{method}-seed101.json"))
    m["output_dir"] = str(tmp_path)
    calls = []
    class Pipeline:
        def __init__(self, root, pool, config, paths, journal, **kwargs):
            assert config["generation_budget"] == 16 and config["high_cost_candidate_budget"] == 4
            if method == "direct":
                assert kwargs == {"generation_slots": 16, "evaluation_slots": 4, "direct": True}
        def generate(self, system, seed):
            calls.append(("generation", seed))
            return {"key": str(seed), "metadata": {"actual_generated_count": 16}}
        def screen(self, generation, system):
            return {"rows": [], "selected": []}
        def evaluate(self, generation, system, screening, backend):
            if backend == "mattersim":
                assert (tmp_path / "seals" / f"{method}.json").exists()
            calls.append((backend, generation["key"]))
            return []
        def close(self):
            pass
    monkeypatch.setattr(physics, "PhysicalPipeline", Pipeline)
    monkeypatch.setattr(baseline, "BaselinePipeline", Pipeline)
    execute.run_group(m, "search", {})
    assert [s for kind, s in calls if kind == "generation"] == [101000, 101001, 101002, 101003]
    assert not any(kind == "mattersim" for kind, _ in calls)
    before = deepcopy(calls)
    execute.run_group(m, "search", {})
    assert calls == before
    reservations = [execute.load(p) for p in (tmp_path / "reservations" / method).glob("round-*.json")]
    assert sum(r["generation_slots"] for r in reservations) == 64
    assert sum(r["evaluation_slots"] for r in reservations) == 16
    execute.run_group(m, "mattersim", {})
    assert sum(kind == "mattersim" for kind, _ in calls) == 4
    assert execute.load(tmp_path / "formal_status.json")["status"] == "completed"
