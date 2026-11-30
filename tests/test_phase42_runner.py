import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest
from materials_agent.search.isolated_v2 import NULL_ENDPOINTS, SeedRunner, run_study
from materials_agent.search.journal import AmbiguousOperation, Journal, save
from materials_agent.search.worker_v2 import CheckedPhysics, MethodRunner, sha, scientific_errors
from materials_agent.search.correction_v2 import LocalFailure


@pytest.mark.parametrize("failure", ["validation_exhausted", "api_uncertain_dispatch", "api_rate_limited",
                                     "empty_generation_output", "worker_crash"])
def test_method_failure_leaves_other_methods_and_seed_eligible(tmp_path, failure):
    events = []
    def launch(seed, method, stage):
        events.append((seed, method, stage))
        if seed == 1 and (method, stage) == ("scalar", "search"):
            return failure
        if stage == "mattersim":
            save(tmp_path / str(seed) / method / "summary.json", {"methods": {method: {
                "mattersim": dict.fromkeys(NULL_ENDPOINTS, 0)}}})
    study = run_study(SeedRunner(tmp_path / str(s), s, ("scalar", "diagnostic", "random"),
                                 launch, lambda *_: None) for s in (1, 2))
    state, next_seed = study[1], study[2]
    assert state["scalar"]["search_failure"] == failure and state["scalar"]["primary_endpoints"] == NULL_ENDPOINTS
    assert state["diagnostic"]["pair_status"] == "incomplete"
    assert all(state[m]["evaluation_status"] == "completed" for m in ("diagnostic", "random"))
    assert next_seed["scalar"]["pair_status"] == "complete"
    assert events.count((1, "shared", "initial")) == 1
    assert events.index((1, "random", "search")) < events.index((1, "diagnostic", "mattersim"))


def test_shared_failure_blocks_only_pair_and_preserves_null(tmp_path):
    events = []
    def launch(seed, method, stage):
        events.append((method, stage))
        if method == "shared":
            return "validation_exhausted"
        if stage == "mattersim":
            save(tmp_path / method / "summary.json", {"methods": {method: {
                "mattersim": dict.fromkeys(NULL_ENDPOINTS, 0)}}})
    states = SeedRunner(tmp_path, 1, ("scalar", "diagnostic", "random"), launch, lambda *_: None).run()
    assert events == [("shared", "initial"), ("random", "search"), ("random", "mattersim")]
    assert states["scalar"]["search_status"] == states["diagnostic"]["search_status"] == "blocked"
    assert states["scalar"]["primary_endpoints"] == NULL_ENDPOINTS


def test_unexpected_integrity_failure_propagates(tmp_path):
    stages = []
    def verify(*_):
        raise ValueError("seal changed")
    with pytest.raises(ValueError, match="seal changed"):
        SeedRunner(tmp_path, 1, ("random", "direct"), lambda *x: stages.append(x), verify).run()
    assert stages == [(1, "random", "search")]


def test_duplicate_live_launch_fails(tmp_path):
    with Journal(tmp_path).lock(), pytest.raises(BlockingIOError):
        SeedRunner(tmp_path, 1, ("random",), None, None).run()


def test_crash_recovers_checkpoint_without_duplicate_budget_or_dispatch(tmp_path):
    code = """
import os, sys
from pathlib import Path
from materials_agent.search.journal import Journal, save
root=Path(sys.argv[1])
j=Journal(root)
with j.lock():
    save(root/'reservation.json', {'slots': 16})
    j.run('finished', {}, lambda: 10)
    j.run('ambiguous', {}, lambda: os._exit(9))
"""
    assert subprocess.run([sys.executable, "-c", code, str(tmp_path)]).returncode == 9
    j = Journal(tmp_path)
    with j.lock():
        assert j.run("finished", {}, lambda: pytest.fail("repeated completed work")) == 10
        with pytest.raises(AmbiguousOperation):
            j.run("ambiguous", {}, lambda: pytest.fail("repeated ambiguous dispatch"))
    assert len(list(tmp_path.glob("reservation.json"))) == 1


def test_candidate_relaxation_and_eos_failures_are_not_method_failures():
    scientific_errors([{"energy_record": {"status": "not_converged"}},
                       {"energy_record": {"status": "success"}, "eos": {
                           "status": "ionic_nonconvergence",
                           "point_errors": ["ionic relaxation did not converge (max force=2)"]}},
                       {"energy_record": {"status": "success"}, "eos": {"status": "fit_quality_failed"}}])
    with pytest.raises(RuntimeError, match="unexpected relaxation"):
        scientific_errors([{"energy_record": {"status": "failed", "error": "OutOfMemoryError: CUDA"}}])


@pytest.mark.parametrize("count", [0, 17])
def test_empty_generation_is_local_but_overgeneration_is_global(count):
    pipe = CheckedPhysics(SimpleNamespace(generate=lambda *_: {"metadata": {"actual_generated_count": count}}), 16, 4)
    with pytest.raises(LocalFailure if count == 0 else ValueError):
        pipe.generate("B-C-Ti", 1)


def test_process_cleanup_after_worker_leader_has_already_crashed():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    try:
        from phase42_execute import kill_group
    finally:
        sys.path.pop(0)
    child = subprocess.Popen([sys.executable, "-c", """
import subprocess, sys
subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
print("ready", flush=True)
sys.exit(1)
"""], start_new_session=True, stdout=subprocess.PIPE, text=True)
    import select
    try:
        assert child.stdout.readline().strip() == "ready"
        assert child.wait(timeout=5) == 1
        # The descendant inherits the pipe. EOF proves it cannot keep running.
        assert not select.select([child.stdout], [], [], 0)[0]
        kill_group(child)
        assert select.select([child.stdout], [], [], 5)[0] == [child.stdout]
        assert child.stdout.read() == ""
    finally:
        child.stdout.close()
        kill_group(child)


def test_completed_checkpoint_recovery_and_physical_seal_gate(tmp_path):
    config = {"rounds": 1, "generation_per_round": 8, "evaluation_per_round": 2, "seed": 3000,
              "variants": ["random"], "physical": {"matcher": {}}}
    pool = {"executable_systems": ["B-C-Ti"], "actions": []}
    calls = []
    directory = tmp_path / "physical" / "example" / "generation"
    path = directory / "candidate_pool" / "sample.cif"
    path.parent.mkdir(parents=True)
    path.write_text("test-only structure bytes")
    save(directory / "candidate_manifest.json", [{"cif_path": path.name, "cif_sha256": sha(path)}])

    class MockPhysical:
        def generate(self, *_):
            calls.append("generate")
            return {"directory": str(directory.parent), "metadata": {"actual_generated_count": 8}}

        def screen(self, *_):
            return {"selected": [], "rows": []}

        def evaluate(self, *args):
            calls.append(args[-1])
            return []

    mock = MockPhysical()
    runner = MethodRunner(tmp_path, config, pool,
                          SimpleNamespace(select_system=lambda _: {"selected_chemical_system": "B-C-Ti"}),
                          CheckedPhysics(mock, 8, 2), Journal(tmp_path))
    runner.search()
    # A crash after the legacy seal and before the new companion should recover
    # without a second generation, search decision or allocation.
    (tmp_path / "seals/physical-files.json").unlink()
    runner.search()
    assert calls == ["generate", "chgnet"]
    assert len(list((tmp_path / "reservations/random").glob("*.json"))) == 1
    assert runner.final_evaluate()["random"]["mattersim"]["operational_sunp"] == 0
    assert (tmp_path / "mattersim_reservation.json").is_file()
    path.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        runner.final_evaluate()
    assert calls == ["generate", "chgnet", "mattersim"]
