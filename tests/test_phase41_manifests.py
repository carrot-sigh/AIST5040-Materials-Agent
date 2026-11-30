import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import pytest
import phase41_execute as launch
from materials_agent.agent.openai_planner import PlannerConfig
from materials_agent.search.grounded_planner_v11 import NoFallbackPlanner
from types import SimpleNamespace


def test_all30_prepared_manifests_and_no_outputs():
    c, manifests = launch.validate(require_seal=False)
    assert c["seeds"] == [102,103,104,105,106] and len(manifests) == 30
    assert all(not (launch.ROOT/m["output_dir"]).exists() for m in manifests)
    assert launch.load(launch.FREEZE/"seed101-status.json")["status"] == "ABORTED"
    assert len({m["output_dir"] for m in manifests}) == 25


def test_execution_requires_new_approval(monkeypatch):
    monkeypatch.setattr(launch,"validate",lambda: ({},[]))
    monkeypatch.setattr(sys,"argv",["phase41","search","--seeds","102"])
    with pytest.raises(SystemExit):
        launch.main()


def test_v11_no_fallback_boundary_does_not_retry_uncertain_request():
    calls = []
    def stopped(**params):
        calls.append(params)
        raise launch.RequestStopped("simulated indeterminate dispatch")
    planner = NoFallbackPlanner(PlannerConfig(model="mock",max_attempts=2),
                                client=SimpleNamespace(responses=SimpleNamespace(create=stopped)))
    planner.log_key = "offline"
    payload = {"remaining_generation_budget":64,"remaining_evaluation_budget":16,"source_backend":"chgnet",
               "feedback_history":[],"evidence_catalog":{},"allowed_action_pool":["B-C-Ti"],
               "previous_selected_chemical_systems":[]}
    with pytest.raises(launch.RequestStopped):
        planner.select_system(payload)
    assert len(calls) == 1
