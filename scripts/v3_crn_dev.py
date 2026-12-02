"""Run the coverage-gated six-method V3 CRN development preset."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from audit_v3_action_space import BENCHMARK, ROOT, sha
from materials_agent.agent.openai_planner import PlannerConfig
from materials_agent.search.correction_v2 import LocalFailure
from materials_agent.search.crn_physics import CRNPhysicalAdapter
from materials_agent.search.hybrid_runner_v3 import V3Runner
from materials_agent.search.journal import Journal, digest, save
from materials_agent.search.openai_compatible_v3 import CompatibleClient, OpenAICompatibleConfig
from materials_agent.search.resilient_dispatch_v25 import DecisionReplayJournal
from materials_agent.search.resilient_dispatch_v3 import V3Dispatch
from materials_agent.search.runtime import aggregate
from materials_agent.search.schedule_v25 import IsolatedDevelopmentRunner
from materials_agent.search.v3_acquisition import V3Acquisition, V3Policy
from materials_agent.search.v3_funnel import V3PhysicalPipeline
from materials_agent.search.v3_reasoner import V3Reasoner
from materials_agent.search.worker_v2 import CheckedPhysics
from v2_improved_dev import search_pool

PLAN = ROOT / "configs/v3_crn_dev.json"
OUT = ROOT / "results/v3_crn_dev"
METHODS = ("random", "linucb", "non_llm_prior", "direct_llm_diagnostic", "llm_scalar", "llm_diagnostic")
SEEDS = (76001, 76002)
FEEDBACK = {"non_llm_prior": "conventional", "llm_scalar": "scalar",
            "llm_diagnostic": "diagnostic", "direct_llm_diagnostic": "diagnostic"}


def read(path):
    return json.loads(path.read_text())


def validate_plan(plan):
    if (plan["plans"] != {str(seed): list(METHODS) for seed in SEEDS}
            or set(plan["api_groups"]) != set(METHODS[3:])
            or any(not 0 < cap <= 1.5 for cap in plan["api_groups"].values())
            or plan["crn_enabled"] is not True or plan["shared_generation_cache_dir"] != "_crn_pools"
            or plan["budget"] != dict(rounds=4, generation_per_round=16, evaluation_per_round=4)
            or plan["funnel_mode"] != "signed_sp_hull_v3"
            or plan["search_reward"] != {"reward_mode": "margin_aware_v3"}
            or plan["diagnostic_prompt_version"] != "falsification_v2"
            or plan["diagnostic_short_evidence_ids"] is not True
            or plan["require_non_flat_priors"] is not True):
        raise ValueError("invalid V3 method matrix or scientific configuration")
    V3Acquisition(**plan["acquisition"])


def api_config(plan, model=None):
    settings = dict(plan["api"])
    settings["model"] = model or os.getenv("MIXROUTE_MODEL") or settings["model"]
    config = OpenAICompatibleConfig(**settings)
    if config.redact(settings) != settings:
        raise ValueError("API credential appeared in public V3 settings")
    return config


def admit(plan):
    space = plan["action_space"]
    audit_path = ROOT / space["audit"]
    if not audit_path.is_file():
        raise ValueError(f"missing offline coverage audit: {audit_path}")
    audit = read(audit_path)
    if audit["status"] != "qualified" or len(audit["frozen_systems"]) != 10:
        raise ValueError(f"V3 blocked by incomplete reference coverage: {audit_path}")
    if (space["systems"] != audit["frozen_systems"] or len(set(space["systems"])) != 10
            or any(system.split("-") != sorted(set(system.split("-"))) for system in space["systems"])
            or not space["reference_action_pool"] or not space["reference_action_pool_sha256"]
            or any(space[key] != audit[key] for key in ("reference_action_pool", "reference_action_pool_sha256"))):
        raise ValueError("the qualified ten-system reference pool has not been frozen")
    pool_path = ROOT / space["reference_action_pool"]
    if sha(pool_path) != space["reference_action_pool_sha256"]:
        raise ValueError("the frozen V3 reference action-pool checksum changed")
    pool = read(pool_path)
    if (pool["executable_systems"] != space["systems"]
            or {row["chemical_system"] for row in pool["actions"] if row["executable"]} != set(space["systems"])):
        raise ValueError("reference action pool does not match the audited V3 grid")
    return pool


def identity(plan, api, benchmark):
    directories = (ROOT / "src/materials_agent/search", ROOT / "src/materials_agent/evaluation/v3")
    paths = [PLAN, BENCHMARK, Path(__file__).resolve(), ROOT / plan["action_space"]["audit"],
             *(p for directory in directories for p in directory.glob("*.py"))]
    checkpoint = ROOT / benchmark["paths"]["mattergen"]
    generation = {
        "configuration": plan["generator"], "checkpoint": sha(checkpoint / "checkpoints/last.ckpt"),
        "checkpoint_config": sha(checkpoint / "config.yaml"), "pool_size": plan["budget"]["generation_per_round"],
        "adapter": sha(ROOT / "src/materials_agent/tools/mattergen_conditioned.py"),
    }
    return {"plan_sha256": sha(PLAN), "model_api": asdict(api), "systems": plan["action_space"]["systems"],
            "generator_config_hash": digest(generation), "sources": {str(p.relative_to(ROOT)): sha(p) for p in paths}}


def method_config(benchmark, plan, run_identity, seed, method):
    return {
        **plan["budget"], "experiment_id": plan["protocol"], "variants": [method], "seed": seed * 1000,
        "benchmark_seed": seed, "physical": benchmark["physical"],
        "crn_enabled": True, "generator_config_hash": run_identity["generator_config_hash"],
        "phase7_feedback": FEEDBACK.get(method), "phase7_acquisition": plan["acquisition"],
        "diagnostic_prompt_version": plan["diagnostic_prompt_version"], "funnel_mode": plan["funnel_mode"],
        "search_reward": plan["search_reward"], "model_api": run_identity["model_api"],
    }


def pin_snapshot(run, snapshot):
    if not isinstance(snapshot, str) or not snapshot.strip() or "[REDACTED]" in snapshot:
        raise LocalFailure("api_snapshot_missing")
    path = run / "model_snapshot.json"
    with (run / "model_snapshot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if read(path)["model"] != snapshot:
                raise LocalFailure("api_model_snapshot_mismatch")
        else:
            save(path, {"model": snapshot})


def make_policy(plan, folder, run, benchmark, api, seed, method, *, client=None):
    reasoner = None
    if method in plan["api_groups"]:
        settings = {**benchmark["planner_config"], "model": api.model}
        planner = PlannerConfig(**settings)
        dispatch = V3Dispatch(client or CompatibleClient(api), folder, snapshot=lambda model: pin_snapshot(run, model),
                              cap=plan["api_groups"][method])
        reasoner = V3Reasoner(dispatch, planner, folder, require_non_flat=plan["require_non_flat_priors"])
    return V3Policy(method, seed, V3Acquisition(**plan["acquisition"]), reasoner)


def verify_trajectory(run, benchmark, plan, run_identity, pool, seed, method):
    folder = run / f"seed{seed}" / method
    if not (folder / "run_identity.json").is_file():
        raise ValueError("V3 trajectory lacks an identity")
    config = method_config(benchmark, plan, run_identity, seed, method)
    V3Runner(folder, config, search_pool(pool), None, None, Journal(folder)).verify_complete(method)


def execute_stage(run, benchmark, plan, run_identity, pool, seed, method, stage, api):
    folder = run / f"seed{seed}" / method
    state = read(folder / "status.json")
    search = stage == "search"
    if search:
        if state["search_status"] != "running":
            raise ValueError("search stage not admitted")
    else:
        if (state["search_status"], state["seal_status"], state["evaluation_status"],
            state["evaluation_eligible"]) != ("completed", "sealed", "running", True):
            raise ValueError("independent evaluation stage not admitted")
        verify_trajectory(run, benchmark, plan, run_identity, pool, seed, method)

    config = method_config(benchmark, plan, run_identity, seed, method)
    journal = DecisionReplayJournal(folder) if search else Journal(folder)
    with journal.lock(), ExitStack() as cleanup:
        physical = V3PhysicalPipeline(
            folder, pool, config["physical"], {**benchmark["paths"], "energy_cache": str(folder / "energy_cache")},
            journal, backend="chgnet" if search else "mattersim", variant=method,
            funnel_mode=config["funnel_mode"], evaluation_slots=config["evaluation_per_round"])
        cleanup.callback(physical.close)
        checked = CheckedPhysics(physical, 16, 4)
        policy = None
        if search:
            policy = make_policy(plan, folder, run, benchmark, api, seed, method)
            checked = CRNPhysicalAdapter(checked, folder, run / plan["shared_generation_cache_dir"],
                                         Path(benchmark["paths"]["mattergen"]), plan["generator"])
        runner = V3Runner(folder, config, search_pool(pool), policy, checked, journal)
        if search:
            runner.search()
        else:
            runner.final_evaluate()
            from phase43_execute import oracle_receipt
            save(folder / "oracle-receipt.json", oracle_receipt(folder, method, 4))


def launch_stage(run, log_dir, seed, method, stage, gpu, config):
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{stage}.log"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    if stage != "search" or method not in METHODS[3:]:
        env = {key: value for key, value in env.items() if key not in config.key_names}
    command = [sys.executable, str(Path(__file__).resolve()), "_worker", str(seed), method, stage,
               str(gpu), str(log_dir), str(run)]
    from phase42_execute import kill_group
    from phase43_protocol import LIMITS
    with log_path.open("x") as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            code = child.wait(timeout=LIMITS["wall_seconds_per_seed"])
        except subprocess.TimeoutExpired:
            return "worker_timeout"
        finally:
            if child.poll() is None:
                kill_group(child)
    if code:
        failure = log_dir / f"{stage}-failure.json"
        return read(failure)["error_code"] if failure.is_file() else f"worker_exit_{code}"


def report(run, plan):
    records = []
    for seed in SEEDS:
        for method in METHODS:
            folder = run / f"seed{seed}" / method
            state_path = folder / "status.json"
            state = read(state_path) if state_path.is_file() else {}
            rounds = [read(path) for path in sorted((folder / "trajectories" / method).glob("round-*.json"))]
            sequence = [round_data["chemical_system"] for round_data in rounds]
            candidates = [row for round_data in rounds for row in round_data["candidates"]]
            chgnet = aggregate(candidates) if state.get("seal_status") == "sealed" else {}
            result_path = folder / "summary.json"
            final = read(result_path)["methods"][method] if state.get("evaluation_status") == "completed" else {}
            mattersim = final.get("mattersim", {})
            ledger = folder / "api_ledger.json"
            requests = read(ledger)["requests"] if ledger.is_file() else []
            applicable = [rd["decision"] for rd in rounds if rd["decision"].get("prior_source") in
                          ("llm", "reference_coverage")]
            records.append(dict(seed=seed, method=method, search_status=state.get("search_status"),
                                evaluation_status=state.get("evaluation_status"),
                                chgnet_sunp_at_16=chgnet.get("operational_sunp"),
                                chgnet_nauc=chgnet.get("operational_nAUC"),
                                mattersim_sunp_at_16=mattersim.get("operational_sunp"),
                                mattersim_nauc=mattersim.get("operational_nAUC"),
                                conversion_rate=final.get("cross_oracle_transfer_rate"),
                                unique_systems=len(set(sequence)) if rounds else None, action_space_size=10,
                                prior_override_rate=(sum(d["prior_changed_action"] for d in applicable) /
                                                     len(applicable) if applicable else None),
                                sequence=sequence, crn_cache_hits=sum(r["generation"]["crn"]["cache_hit"] for r in rounds),
                                crn_cache_misses=sum(r["generation"]["crn"]["cache_miss"] for r in rounds),
                                api_attempts=len(requests),
                                api_retries=sum(r["retries"] > 0 for r in requests),
                                api_http_failures=sum((r.get("http_status") or 0) >= 400 for r in requests),
                                api_failed_responses=sum(bool(r.get("failure")) for r in requests),
                                api_transport_failures=sum(bool(r.get("transport_error")) for r in requests),
                                api_unknown_cost_attempts=sum(r["estimated_usd"] is None for r in requests),
                                api_reference_estimated_usd=sum(r["estimated_usd"] or 0. for r in requests)))
    snapshot = run / "model_snapshot.json"
    result = {"protocol": plan["protocol"], "model_snapshot": read(snapshot)["model"] if snapshot.is_file() else None,
              "actual_api_invoice_usd": None, "trajectories": records}
    save(run / "qualification_summary.json", result)
    return result


def run_schedule(run, benchmark, plan, run_identity, pool, config, gpus, mode, *, selection=None, launcher=None):
    if mode == "run":
        run.mkdir(parents=True)
        save(run / "run_identity.json", run_identity)
        save(run / "gpu_assignment.json", {"gpus": gpus})
    if read(run / "run_identity.json") != run_identity or read(run / "gpu_assignment.json") != {"gpus": gpus}:
        raise ValueError("run identity or GPU assignment changed")
    assignments = dict(zip(SEEDS, (gpus[index % len(gpus)] for index in range(len(SEEDS)))))
    with Journal(run / "_control").lock():
        audit = Path(mkdtemp(prefix=mode + "-", dir=run / "_control"))
        archive = None
        if selection is not None:
            seed, method = selection
            target = run / f"seed{seed}" / method
            state = read(target / "status.json")
            if (state["search_status"] != "failed" or state["seal_status"] == "sealed"
                    or (target / "final").exists() or (target / "seals" / f"{method}.json").exists()):
                raise ValueError("backfill requires an unsealed failed search trajectory")
            archive = run / "_aborted_backup" / audit.name / f"seed{seed}" / method
            archive.parent.mkdir(parents=True)
            with Journal(target).lock():
                target.rename(archive)
            save(audit / "backfill.json", {"seed": seed, "method": method, "archive": str(archive.relative_to(run))})

        def run_seed(seed, gpu):
            seed_dir = run / f"seed{seed}"
            if mode == "eval-only" and not seed_dir.is_dir():
                return
            methods = (selection[1],) if selection else METHODS

            def stage(s, method, phase):
                if launcher:
                    return launcher(s, method, phase, gpu)
                return launch_stage(run, audit / str(s) / method, s, method, phase, gpu, config)

            runner = IsolatedDevelopmentRunner(seed_dir, seed, methods, stage, lambda s, m: verify_trajectory(
                run, benchmark, plan, run_identity, pool, s, m))
            runner.run(eval_only=mode == "eval-only")

        eligible = [(seed, gpu) for seed, gpu in assignments.items() if selection is None or selection[0] == seed]
        with ThreadPoolExecutor(max_workers=len(gpus)) as workers:
            for future in [workers.submit(run_seed, seed, gpu) for seed, gpu in eligible]:
                future.result()
        return report(run, plan)


def worker(args):
    seed, method, stage, gpu, log_dir, output = args
    log_dir, run = Path(log_dir), Path(output)
    plan = read(PLAN)
    try:
        if run != OUT or int(seed) not in SEEDS or method not in METHODS or stage not in ("search", "mattersim"):
            raise ValueError("invalid worker assignment")
        saved = read(run / "run_identity.json")
        api = OpenAICompatibleConfig(**saved["model_api"])
        benchmark = read(BENCHMARK)
        pool = admit(plan)
        if identity(plan, api, benchmark) != saved:
            raise ValueError("V3 run identity changed")
        if stage == "search" and method in plan["api_groups"]:
            api.key()
        from phase43_execute import host_preflight
        from phase43_protocol import LIMITS
        LIMITS["gpu_index"] = int(gpu)
        host_preflight(log_dir)
        execute_stage(run, benchmark, plan, saved, pool, int(seed), method, stage, api)
        return 0
    except Exception as exc:
        # Provider errors can embed arbitrary response bodies and headers.
        code = exc.code if isinstance(exc, LocalFailure) else type(exc).__name__
        save(log_dir / f"{stage}-failure.json", {"error_code": code})
        print(f"V3 worker failed: {code}", file=sys.stderr)
        return 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_worker":
        return worker(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for flag in ("plan", "run", "resume", "eval-only", "backfill", "report"):
        modes.add_argument(f"--{flag}", action="store_const", dest="mode", const=flag)
    parser.add_argument("--model", help="Override MIXROUTE_MODEL and the preset model")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument("--only-seed", type=int, choices=SEEDS)
    parser.add_argument("--only-method", choices=METHODS)
    args = parser.parse_args(argv)
    if (args.mode == "backfill") != (args.only_seed is not None and args.only_method is not None) or (
        args.mode != "backfill" and (args.only_seed is not None or args.only_method is not None)
    ):
        parser.error("--backfill requires both --only-seed and --only-method")
    if not 1 <= len(args.gpus) <= 2 or min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus):
        parser.error("provide one or two distinct nonnegative GPU indices")
    try:
        plan = read(PLAN)
        validate_plan(plan)
        if args.mode == "plan":
            audit_path = ROOT / plan["action_space"]["audit"]
            audit_state = read(audit_path)["status"] if audit_path.is_file() else "missing"
            print(json.dumps({**plan, "api": asdict(api_config(plan, args.model)), "audit_status": audit_state}, indent=2))
            return 0
        if args.mode == "report":
            if not OUT.is_dir():
                raise ValueError("no V3 qualification run exists")
            with Journal(OUT / "_control").lock():
                print(json.dumps(report(OUT, plan), indent=2))
            return 0
        pool = admit(plan)
        benchmark = read(BENCHMARK)
        if args.mode != "run" and args.model is None and not os.getenv("MIXROUTE_MODEL"):
            saved = read(OUT / "run_identity.json")
            args.model = saved["model_api"]["model"]
        config = api_config(plan, args.model)
        if args.mode != "eval-only":
            config.key()
        selected = (args.only_seed, args.only_method) if args.mode == "backfill" else None
        result = run_schedule(OUT, benchmark, plan, identity(plan, config, benchmark), pool,
                              config, args.gpus, args.mode, selection=selected)
        print(json.dumps(result, indent=2))
        return int(any(r["search_status"] == "failed" or r["evaluation_status"] == "failed"
                       for r in result["trajectories"] if selected is None or (r["seed"], r["method"]) == selected))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
