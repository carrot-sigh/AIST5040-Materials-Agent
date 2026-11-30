"""Versioned v1.1 launcher. Default: offline validation; no execution approved."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from time import perf_counter
from phase4_execute import ROOT, load, sha, DurableClient, RequestStopped
import phase4_execute as parent
FREEZE = ROOT / "benchmark/phase4-v1.1"


def validate(require_seal=True):
    if sys.flags.optimize:
        raise RuntimeError("Do not disable validation assertions.")
    parent.validate()
    for path in FREEZE.rglob("*.json"):
        load(path)
    if require_seal:
        seal = load(FREEZE / "seal.json")
        assert sha(FREEZE / "artifact-index.json") == seal["artifact_index_sha256"]
        for name, fingerprint in load(FREEZE / "artifact-index.json").items():
            assert sha(ROOT / name) == fingerprint, name
    c = load(FREEZE / "benchmark.json")
    old = load(ROOT / "benchmark/phase4-v1/benchmark.json")
    assert c["version"] == "phase4-v1.1" and c["seeds"] == [102,103,104,105,106]
    for key in ["physical", "api", "planner_config", "action_pool", "elemental_policy",
                "dense_reward", "reward_missing", "uniqueness", "reference_policy",
                "budget", "endpoints", "direct", "required_runtime_versions"]:
        assert c[key] == old[key], key
    from materials_agent.search import grounded_planner as v1, grounded_planner_v11 as v11
    assert v1.SYSTEM_PROMPT == v11.SYSTEM_PROMPT and v1.SCHEMA == v11.SCHEMA
    for filename in ["models.json","references.json","prompts.json","dependencies.json"]:
        assert sha(FREEZE / filename) == sha(ROOT / "benchmark/phase4-v1" / filename)
    for row in load(FREEZE / "validator.json")["files"]:
        assert sha(ROOT / row["path"]) == row["sha256"], row["path"]
    assert sha(ROOT / c["historical_seed101"]["status_overlay"]) == c["historical_seed101"]["status_overlay_sha256"]
    from importlib.metadata import version
    pinned = load(FREEZE / "dependencies.json")["installed_distributions"]
    for name in ["numpy","scipy"]:
        assert version(name) == pinned[name]
    if require_seal:
        for row in load(FREEZE / "source-manifest.json")["files"]:
            assert sha(ROOT / row["path"]) == row["sha256"], row["path"]
    manifests = [load(p) for p in sorted((FREEZE / "experiments").glob("*.json"))]
    methods = load(FREEZE / "methods.json")
    assert len(manifests) == 30
    assert {(m["seed"],m["method"]) for m in manifests} == {(s,k) for s in c["seeds"] for k in methods}
    for m in manifests:
        assert m["benchmark_sha256"] == sha(FREEZE / "benchmark.json")
        assert m["logical_budget"] == c["budget"] and m["status"] == "planned_not_authorized"
        assert m["config"]["physical"] == c["physical"]
        assert m["config"]["action_pool"] == c["action_pool"]["source"]
        assert m["config"]["rounds"] == 4 and m["config"]["generation_per_round"] == 16 and m["config"]["evaluation_per_round"] == 4
        assert m["generation_seeds"] == [m["seed"]*1000+r for r in range(4)]
        assert m["config"]["seed"] == m["generation_seeds"][0]
        assert m["output_dir"].startswith("results/formal_phase4_v11/")
        assert m["config"]["variants"] == (["scalar","diagnostic"] if m["method"] in ["scalar","diagnostic"] else [m["method"]])
        assert m["validator_manifest_sha256"] == sha(FREEZE / "validator.json")
        for key,filename in [("model_manifest_sha256","models.json"),("reference_manifest_sha256","references.json"),("prompt_manifest_sha256","prompts.json")]:
            assert m[key] == sha(FREEZE / filename)
        assert not m["fallback_allowed"] and not m["selective_restart_allowed"]
    for seed in c["seeds"]:
        pair = [m for m in manifests if m["seed"]==seed and m["method"] in ["scalar","diagnostic"]]
        assert pair[0]["config"] == pair[1]["config"] and pair[0]["output_dir"] == pair[1]["output_dir"]
    assert load(FREEZE / "authorization-template.json")["approved"] is False
    print("PASS v1.1: 30 manifests; unchanged scientific settings; no API or physics.")
    return c, manifests


def run_group(manifest, stage, authorization):
    """Only protocol plumbing; all physics, rewards, prompts, seals are reused."""
    from materials_agent.search.journal import Journal, save
    from materials_agent.search.runtime import ExperimentRunner
    from materials_agent.search.physics import PhysicalPipeline
    from materials_agent.search.baseline_experiment import BaselinePipeline
    from materials_agent.search.baseline_policies import RandomSystem, LinUCB, MatterGenDirect, GPTOneShot
    from materials_agent.search.grounded_planner_v11 import NoFallbackPlanner
    from materials_agent.agent.openai_planner import PlannerConfig
    c = load(FREEZE / "benchmark.json")
    root = ROOT / manifest["output_dir"]
    config = manifest["config"]
    pool = load(ROOT / config["action_pool"])
    method = manifest["method"]
    j = Journal(root)
    with j.lock(), ExitStack() as stack:
        status_path = root / "formal_status.json"
        old = load(status_path) if status_path.exists() else {}
        if old.get("status") == "incomplete":
            raise RuntimeError("incomplete run: no selective restart or replacement seed")
        if stage == "search" and old.get("search") == "completed":
            return
        if stage == "mattersim" and old.get("mattersim") == "completed":
            return
        # Intent also protects interrupted Python invocations before a status is saved.
        intent = root / f"{stage}_started.json"
        if intent.exists():
            raise RuntimeError("interrupted stage; do not silently restart")
        save(intent, {"stage": stage, "benchmark_sha256": manifest["benchmark_sha256"]})
        tick = perf_counter()
        pipeline = None
        try:
            planner = None
            if stage == "search":
                if method in ("scalar", "diagnostic", "oneshot"):
                    import httpx
                    from openai import OpenAI
                    from dotenv import load_dotenv
                    load_dotenv(ROOT / ".env")
                    pc = PlannerConfig(**c["planner_config"])
                    # Read-only availability gate is repeated at authorized launch, not paid reliability.
                    from materials_agent.search.api_reliability import preflight
                    check = preflight(pc.proxy_url, pc.model, authenticated=True)
                    save(root / "model_preflight.json", check)
                    if check.get("status_code") != 200 or check.get("model_available") is not True:
                        raise RuntimeError("pinned snapshot unavailable; no substitution")
                    http = stack.enter_context(httpx.Client(http2=False, proxy=pc.proxy_url))
                    raw = stack.enter_context(OpenAI(
                        api_key=os.environ["OPENAI_API_KEY"], http_client=http, max_retries=0,
                        timeout=httpx.Timeout(120, connect=10)))
                    # Per-seed cap is partitioned in the authorization, never inferred.
                    cap = authorization["pair_api_limit_usd"] if method in ("scalar", "diagnostic") else authorization["oneshot_api_limit_usd"]
                    client = DurableClient(raw, root / "api_ledger.json", cap, pc.model,
                                           14 if method in ("scalar", "diagnostic") else 2)
                    if method == "oneshot":
                        # Keep the existing One-Shot prompt and strict schema. One attempt
                        # is deliberately <= the two-attempt maximum, as in Phase 3.3R.
                        planner = GPTOneShot(client, pc, root / "complete_plan.json", rounds=4)
                    else:
                        planner = NoFallbackPlanner(pc, client=client, request_log_path=root / "api_requests.jsonl")
                else:
                    planner = {"random": lambda: RandomSystem(manifest["seed"]),
                               "linucb": lambda: LinUCB(1., manifest["seed"]),
                               "direct": MatterGenDirect}[method]()
            cls = BaselinePipeline if method == "direct" else PhysicalPipeline
            kwargs = {"generation_slots": 16, "evaluation_slots": 4, "direct": True} if method == "direct" else {}
            pipeline = cls(root, pool, config["physical"], c["paths"], j, **kwargs)
            runner = ExperimentRunner(root, config, pool, planner, pipeline, j)
            if stage == "search":
                runner.search()
            else:
                # Original all-variants-complete AND hash-seal gate is unchanged.
                summary = runner.final_evaluate()
                save(root / "formal_summary.json", {
                    "protocol_version": c["version"], "benchmark_sha256": manifest["benchmark_sha256"],
                    "scientific_protocol_frozen": True, "methods": summary,
                    "elemental_policy_sha256": c["elemental_policy"]["sha256"],
                    "interpretation": "Operational approximate-local-hull results, not confirmed complete-reference stability.",
                    "compatibility_note": "summary.json is untouched legacy-runner output with hard-coded development metadata; this formal wrapper and final analysis define the protocol status."})
            save(status_path, {**old, stage: "completed", "status": "completed" if stage == "mattersim" else "search_sealed",
                               "methods": config["variants"], "selective_restart_allowed": False})
        except BaseException as exc:
            message = str(exc)
            if os.getenv("OPENAI_API_KEY"):
                message = message.replace(os.environ["OPENAI_API_KEY"], "[REDACTED]")
            save(status_path, {**old, "status": "incomplete", "failed_stage": stage,
                               "error_type": type(exc).__name__, "failure_cause": message,
                               "methods": config["variants"],
                               "partial_results_preserved": True, "selective_restart_allowed": False,
                               "unknown_costs": "inspect api_ledger.json and operations; never impute zero"})
            raise
        finally:
            if pipeline is not None:
                pipeline.close()
            save(root / f"{stage}_timing.json", {"wall_seconds": perf_counter() - tick,
                                                "gpu_kernel_seconds": None})


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["validate","search","mattersim"], nargs="?", default="validate")
    p.add_argument("--seeds", type=int, nargs="+", default=[102])
    p.add_argument("--authorization-json", type=Path)
    a = p.parse_args()
    c, manifests = validate()
    if a.stage == "validate":
        return
    if not a.authorization_json:
        p.error("New explicit v1.1 owner approval required; no execution is currently authorized.")
    auth = load(a.authorization_json)
    assert auth["approved"] is True and auth["approved_by"].strip()
    assert auth["protocol_version"] == c["version"] and auth["benchmark_sha256"] == sha(FREEZE/"benchmark.json")
    assert set(a.seeds) <= set(auth["seeds"]) <= set(c["seeds"]) and 101 not in auth["seeds"]
    assert a.stage in auth["stages"] and set(auth["methods"]) == set(load(FREEZE/"methods.json"))
    assert auth["pair_api_limit_usd"] > 0 and auth["oneshot_api_limit_usd"] > 0
    from materials_agent.search.journal import Journal
    for seed in a.seeds:
        with Journal(ROOT / f"results/formal_phase4_v11/seed{seed}").lock():
            for method in ["random","linucb","oneshot","scalar","direct"]:
                m = next(m for m in manifests if m["seed"]==seed and m["method"]==method)
                run_group(m, a.stage, auth)  # stop on any error; no replacement/restart


if __name__ == "__main__":
    main()
