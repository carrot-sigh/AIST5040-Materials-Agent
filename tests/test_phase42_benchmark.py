from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from phase42_prepare import generated, PARENT
    from phase4_execute import load
finally:
    sys.path.pop(0)


def test_proposal_unchanged_physics_and_metrics_and_distinct_roots():
    contents = generated()
    c = contents["benchmark.json"]
    parent = load(PARENT / "benchmark.json")
    for key in ("physical", "budget", "action_pool", "elemental_policy", "dense_reward", "reward_missing",
                "direct", "reference_policy", "metrics", "endpoints", "uniqueness", "required_runtime_versions"):
        assert c[key] == parent[key]
    assert {k: v for k, v in c["paths"].items() if k != "energy_cache"} == {
        k: v for k, v in parent["paths"].items() if k != "energy_cache"}
    assert not c["execution_protocol"]["formal_launch_approved"]
    assert not {101, 102} & set(c["seeds"])
    rows = [row for path, row in contents.items() if path.startswith("experiments/")]
    assert len(rows) == len({m["output_dir"] for m in rows}) == 30
    for m in rows:
        assert m["config"]["variants"] == [m["method"]]
        assert m["logical_budget"] == c["budget"]
        assert not m["fallback_allowed"] and not m["selective_restart_allowed"]
        if m["method"] in ("scalar", "diagnostic"):
            assert m["shared_initial_dir"] == f"results/formal_phase4_v2/seed{m['seed']}/shared"
