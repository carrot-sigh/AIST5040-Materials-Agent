from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import phase43_execute as launch
    from phase42_prepare import generated
    from phase43_protocol import call_caps, LIMITS
finally:
    sys.path.pop(0)

from materials_agent.agent.openai_planner import PlannerConfig
from materials_agent.search.correction_v2 import LocalFailure
from materials_agent.search.isolated_v2 import METHODS, SeedRunner
from materials_agent.search.journal import digest, save
from materials_agent.search.worker_v2 import sha


def test_approval_is_single_seed_exact_and_not_default(tmp_path, monkeypatch):
    fake = {"approved": False, "approved_by": None, "seed": 103, "stages": ["search", "mattersim"],
            "methods": list(METHODS), "seal_sha256": "sealed", "limits_sha256": digest(LIMITS)}
    monkeypatch.setattr(launch, "approval_template", lambda seed: {**fake, "seed": seed})
    p = tmp_path / "approval.json"
    save(p, fake)
    with pytest.raises(ValueError, match="explicit"):
        launch.approval(103, p)
    save(p, {**fake, "approved": True, "approved_by": "test fixture"})
    assert launch.approval(103, p)["seed"] == 103
    with pytest.raises(ValueError, match="exact"):
        launch.approval(104, p)
    save(p, {**fake, "approved": True, "approved_by": "test fixture", "methods": ["scalar"]})
    with pytest.raises(ValueError, match="exact"):
        launch.approval(103, p)


def test_systemd_command_and_caps():
    cmd = launch.systemd_command(103, Path("/tmp/example"))
    assert "--unit=phase4-v2-formal" in cmd
    assert all(f"--property={k}" in cmd for k in (
        "Type=notify", "KillMode=control-group", "OOMPolicy=stop", "Restart=no",
        "MemoryMax=16000000000", "WatchdogSec=30s", "RuntimeMaxSec=7200s"))
    assert any("stop-post --seed 103" in arg for arg in cmd)
    caps = call_caps(4, 5)
    assert caps == {"shared": 5, "oneshot": 5, "scalar": 15, "diagnostic": 15}
    assert sum(caps.values()) == 40


def test_formal_worker_real_wiring_with_mock_api_physics(tmp_path, monkeypatch):
    from materials_agent.search import physics, baseline_experiment
    values = generated()
    c = deepcopy(values["benchmark.json"])
    c["execution_protocol"]["api_dispatch_caps"] = call_caps(4, 5)
    manifests = {m: values[f"experiments/{m}-seed103.json"] for m in METHODS}
    out = tmp_path / "seed103"
    events, calls = [], []
    cfg = PlannerConfig(**c["planner_config"])
    pool = c["action_pool"]["systems"]

    @contextmanager
    def fake_api(_):
        def send(**params):
            context = json.loads(params["input"])
            ident = f"request-{len(calls)}"
            calls.append(context)
            if "rounds" in context:
                output = {"chemical_system_sequence": [pool[0]] * 4}
            elif context["feedback_variant"] == "scalar":
                output = {}  # exhaust real correction, not a runner stub
            else:
                action = next(s for s in pool if s not in context["previous_selected_chemical_systems"])
                output = {"selected_chemical_system": action, "evidence_ids": [],
                          "unverified_hypotheses": [], "limitations": ["approximate_reference_hull"]}
            raw = SimpleNamespace(model=cfg.model, status="completed", id=ident, usage=None,
                                  output_text=json.dumps(output))
            raw.model_dump = lambda **_: {"id": ident, "output_text": raw.output_text}
            return raw
        yield cfg, SimpleNamespace(responses=SimpleNamespace(create=send))

    class FakePhysical:
        def __init__(self, root, pool, physical, paths, journal, **kwargs):
            self.root = root
            assert paths["energy_cache"] == str(root / "energy_cache")
            assert kwargs.get("direct", False) == (root.name == "direct")

        def close(self):
            pass

        def generate(self, system, seed):
            if self.root.name == "random":
                count = 0
            else:
                count = 16
            directory = self.root / "physical" / str(seed)
            p = directory / "generation" / "candidate_pool" / "fixture.cif"
            p.parent.mkdir(parents=True)
            p.write_text("fixture")
            save(p.parent.parent / "candidate_manifest.json", [{"cif_path": p.name, "cif_sha256": sha(p)}])
            return {"directory": str(directory), "metadata": {"actual_generated_count": count}}

        def screen(self, *_):
            return {"selected": [], "rows": []}

        def evaluate(self, generation, system, screening, backend):
            events.append((self.root.name, backend))
            return []

    monkeypatch.setattr(physics, "PhysicalPipeline", FakePhysical)
    monkeypatch.setattr(baseline_experiment, "BaselinePipeline", FakePhysical)
    monkeypatch.setattr(launch, "api", fake_api)
    schedule = []
    def worker(seed, method, stage):
        schedule.append((method, stage))
        try:
            launch.run_worker(out, seed, method, stage, c, manifests)
        except LocalFailure as exc:
            return exc.code
    runner = SeedRunner(out, 103, METHODS, worker, lambda s, m: launch.verify_method(out, c, manifests[m]))
    states = runner.run()
    assert states["random"]["search_failure"] == "empty_generation_output"
    assert states["scalar"]["search_failure"] == "validation_exhausted"
    assert states["diagnostic"]["evaluation_status"] == "completed"
    assert states["diagnostic"]["pair_status"] == "incomplete"
    assert states["scalar"]["primary_endpoints"]["operational_sunp"] is None
    assert states["oneshot"]["evaluation_status"] == "completed"
    assert (out / "scalar/decisions/initial_shared.json").read_bytes() == (
        out / "diagnostic/decisions/initial_shared.json").read_bytes()
    assert [x for x in schedule if x[1] == "search"] == [(m, "search") for m in METHODS]
    assert schedule.index(("direct", "search")) < schedule.index(("diagnostic", "mattersim"))
    assert schedule.count(("shared", "initial")) == 1
    assert events.count(("diagnostic", "mattersim")) == 4
    rejected = [row for row in calls if row.get("feedback_variant") == "scalar"]
    assert len(rejected) == 5 and "validation_feedback" not in rejected[0]
    assert all("validation_feedback" in row for row in rejected[1:])
    assert len(calls) == 10  # 1 shared + 1 one-shot + 5 exhausted + 3 Diagnostic
    assert launch.accounting(out, c)["mattersim_slots"] == 64
    assert launch.accounting(out, c)["generation_slots"] == 288
    assert launch.accounting(out, c)["dispatches"] == 10
    assert launch.oracle_receipt(out / "diagnostic", "diagnostic", 4) == launch.load(out / "diagnostic/oracle-receipt.json")
    (out / "diagnostic/physical/103000/generation/candidate_pool/fixture.cif").write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        launch.verify_method(out, c, manifests["diagnostic"])


def test_reservation_and_unknown_dispatch_cost_are_enforced(tmp_path):
    c = generated()["benchmark.json"]
    c["execution_protocol"]["api_dispatch_caps"] = call_caps(4, 5)
    ledger = tmp_path / "shared/api_ledger.json"
    row = {"reserved_usd": .1, "estimated_usd": None}
    save(ledger, {"requests": [row]})
    counts = launch.accounting(tmp_path, c)
    assert counts["dispatches"] == 1 and counts["api_committed_usd"] == .1
    save(ledger, {"requests": [row] * 6})
    with pytest.raises(ValueError, match="API budget"):
        launch.accounting(tmp_path, c)
    save(ledger, {"requests": [row]})
    save(tmp_path / "direct/mattersim_reservation.json", {"slots": 17})
    with pytest.raises(ValueError, match="oracle reservation"):
        launch.accounting(tmp_path, c)


def test_stop_post_preserves_other_invocations_and_nulls_interrupted_result(tmp_path, monkeypatch):
    save(tmp_path / "started.json", {"invocation_id": "fixture"})
    p = tmp_path / "scalar/status.json"
    save(p, {"search_status": "completed", "seal_status": "sealed", "evaluation_status": "running",
             "evaluation_eligible": True, "pair_status": "search_complete"})
    monkeypatch.setenv("INVOCATION_ID", "not-fixture")
    monkeypatch.setenv("SERVICE_RESULT", "watchdog")
    launch.stop_post(tmp_path)
    assert not (tmp_path / "execution-status.json").exists()
    monkeypatch.setenv("INVOCATION_ID", "fixture")
    launch.stop_post(tmp_path)
    assert launch.load(tmp_path / "execution-status.json")["status"] == "global_stop"
    assert launch.load(p)["evaluation_status"] == "interrupted"
    assert launch.load(p)["pair_status"] == "incomplete"
    assert launch.load(p)["primary_endpoints"]["operational_sunp"] is None
