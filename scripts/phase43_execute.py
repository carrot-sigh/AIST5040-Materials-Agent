"""Offline formal dry run by default; explicit approval submits one seed to systemd."""
import argparse
from contextlib import ExitStack, contextmanager
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import psutil

from phase4_execute import ROOT, load, sha
from phase42_execute import helpers, kill_group, oom_count, LOCAL_EXIT
from phase43_protocol import FREEZE, LIMITS, require, verify
from materials_agent.search.correction_v2 import CorrectedPlanner, LocalFailure
from materials_agent.search.isolated_v2 import METHODS, PAIR, NULL_ENDPOINTS, TERMINAL_SEARCH, SeedRunner
from materials_agent.search.journal import AmbiguousOperation, Journal, digest, save

STUDY = ROOT / "results/formal_phase4_v2"
SCRIPT = Path(__file__).resolve()


def approval_template(seed):
    return {**load(FREEZE / "authorization-template.json"), "seed": seed,
            "seal_sha256": sha(FREEZE / "seal.json"), "limits_sha256": digest(LIMITS)}


def approval(seed, path):
    row = load(path)
    require(isinstance(row, dict) and row.get("approved") is True
            and isinstance(row.get("approved_by"), str) and bool(row["approved_by"].strip()),
            "explicit seed execution approval required")
    require(row == {**approval_template(seed), "approved": True, "approved_by": row["approved_by"]},
            "approval does not bind the exact seed, stages, full method list, seal and ceilings")
    return row


def make_plan(seed, c, manifests):
    require(seed in c["seeds"], "seed not in the frozen prospective cohort")
    budget = c["budget"]
    out = STUDY / f"seed{seed}"
    return {
        "seed": seed, "output": str(out), "release_seal_sha256": sha(FREEZE / "seal.json"),
        "methods": list(METHODS),
        "workers": [["shared", "initial"], *[[m, "search"] for m in METHODS],
                    *[[m, "mattersim"] for m in METHODS]],
        "evaluation_admission": "conditional on terminal search barrier and that method's verified seal",
        "workers_use": ["SeedRunner", "MethodRunner", "CheckedPhysics", "SharedPlanner",
                        "CorrectedPlanner", "DurableDispatch"],
        "manifest_sha256": {m: sha(FREEZE / f"experiments/{m}-seed{seed}.json") for m in manifests},
        "api_dispatch_caps": c["execution_protocol"]["api_dispatch_caps"],
        "ceilings": {"generation": len(METHODS) * budget["generation_slots"],
                     "chgnet": len(METHODS) * budget["evaluation_slots"],
                     "mattersim": len(METHODS) * budget["evaluation_slots"],
                     "api_usd": sum(LIMITS["api_limit_usd"].values())},
        "approval_template": approval_template(seed),
    }


def systemd_command(seed, authorization):
    # A fixed, single service name also serializes starts before the supervisor
    # takes the study lock. Explicit stop-post records abrupt supervisor loss.
    py = sys.executable
    opts = {
        "Type": "notify", "NotifyAccess": "main", "WatchdogSec": f"{LIMITS['watchdog_seconds']}s",
        "WatchdogSignal": "SIGKILL", "KillMode": "control-group", "OOMPolicy": "stop",
        "TimeoutStopSec": f"{LIMITS['stop_seconds']}s", "TimeoutStartSec": f"{LIMITS['startup_seconds']}s",
        "RuntimeMaxSec": f"{LIMITS['wall_seconds_per_seed']}s", "MemoryMax": LIMITS["process_tree_rss_bytes"],
        "Restart": "no", "ExecStopPost": f"{py} {SCRIPT} stop-post --seed {seed}",
    }
    return ["systemd-run", "--user", "--no-block", "--collect", "--unit=phase4-v2-formal",
            f"--working-directory={ROOT}", f"--setenv=PYTHONPATH={ROOT / 'src'}",
            "--setenv=PYTHONDONTWRITEBYTECODE=1", f"--setenv=CUDA_VISIBLE_DEVICES={LIMITS['gpu_index']}",
            *[f"--property={k}={v}" for k, v in opts.items()],
            py, str(SCRIPT), "supervise", "--seed", str(seed), "--authorization", str(authorization)]


@contextmanager
def api(config):
    import httpx
    from dotenv import load_dotenv
    from openai import OpenAI
    from materials_agent.agent.openai_planner import PlannerConfig
    load_dotenv(ROOT / ".env")
    pc = PlannerConfig(**config["planner_config"])
    spec = config["api"]
    with httpx.Client(http2=spec["http2"], proxy=pc.proxy_url, trust_env=False) as http, OpenAI(
            api_key=os.environ["OPENAI_API_KEY"], http_client=http, max_retries=spec["sdk_retries"],
            timeout=httpx.Timeout(spec["request_timeout_seconds"], connect=spec["connect_timeout_seconds"])) as raw:
        yield pc, raw


def policy_planner(stack, root, c, method):
    from materials_agent.search.dispatch_v2 import DurableDispatch
    cfg, raw = stack.enter_context(api(c))
    caps = c["execution_protocol"]["api_dispatch_caps"]
    client = DurableDispatch(raw, root / "api_ledger.json", cfg, LIMITS["api_limit_usd"][method], caps[method])
    return CorrectedPlanner(client, cfg, root, oneshot_rounds=c["budget"]["rounds"] if method == "oneshot" else None)


def verify_method(out, c, m):
    from materials_agent.search.worker_v2 import MethodRunner
    root = out / m["method"]
    require((root / "run_identity.json").is_file(), "run identity missing")
    pool = load(ROOT / c["action_pool"]["source"])
    MethodRunner(root, m["config"], pool, None, None, Journal(root)).verify_complete(m["method"])


def oracle_receipt(root, method, rounds):
    files = ["mattersim_reservation.json", "summary.json", *[
        f"final/{method}/round-{n}.json" for n in range(1, rounds + 1)]]
    return {name: sha(root / name) for name in files}


def run_worker(out, seed, method, stage, c, manifests):
    """Formal wiring only; reused search/evaluation/controller implementations."""
    from materials_agent.search.worker_v2 import CheckedPhysics, MethodRunner, prepare_shared, SharedPlanner
    from materials_agent.search.physics import PhysicalPipeline
    from materials_agent.search.baseline_experiment import BaselinePipeline
    from materials_agent.search.baseline_policies import RandomSystem, LinUCB, MatterGenDirect
    require((method == "shared" and stage == "initial") or
            (method in METHODS and stage in ("search", "mattersim")), "invalid worker stage/method")
    pool = load(ROOT / c["action_pool"]["source"])
    config = manifests["scalar" if method == "shared" else method]["config"]
    root = out / method
    j = Journal(root)
    with j.lock(), ExitStack() as stack:
        if method == "shared":
            runner = MethodRunner(root, config, pool, None, None, j)
            prepare_shared(runner, policy_planner(stack, root, c, "shared"), root / "decision.json")
            return
        policy = None
        if stage == "search":
            if method in PAIR:
                policy = SharedPlanner(policy_planner(stack, root, c, method), out / "shared/decision.json")
            elif method == "oneshot":
                policy = policy_planner(stack, root, c, method)
            else:
                policy = {"random": lambda: RandomSystem(seed), "linucb": lambda: LinUCB(1., seed),
                          "direct": MatterGenDirect}[method]()
        else:
            statuses = {m: load(out / m / "status.json") for m in METHODS}
            target = statuses[method]
            require(all(s["search_status"] in TERMINAL_SEARCH for s in statuses.values())
                    and target["evaluation_eligible"] and target["search_status"] == "completed"
                    and target["seal_status"] == "sealed" and target["evaluation_status"] == "running",
                    "MatterSim called before seed barrier or without method eligibility")
            verify_method(out, c, manifests[method])
        slots, eval_slots = config["generation_per_round"], config["evaluation_per_round"]
        paths = {**c["paths"], "energy_cache": str(root / "energy_cache")}
        kwargs = {"generation_slots": slots, "evaluation_slots": eval_slots, "direct": True} if method == "direct" else {}
        physical = (BaselinePipeline if method == "direct" else PhysicalPipeline)(
            root, pool, config["physical"], paths, j, **kwargs)
        stack.callback(physical.close)
        runner = MethodRunner(root, config, pool, policy, CheckedPhysics(physical, slots, eval_slots), j)
        if stage == "search":
            runner.search()
        else:
            runner.final_evaluate()
            receipt = root / "oracle-receipt.json"
            hashes = oracle_receipt(root, method, config["rounds"])
            if receipt.is_file():
                require(load(receipt) == hashes, "MatterSim output changed on recovery")
            else:
                save(receipt, hashes)


def accounting(out, c):
    """Monitor the same on-disk ledgers that survive worker death."""
    budget = c["budget"]
    counts = dict(dispatches=0, api_committed_usd=0., generation_slots=0, chgnet_slots=0, mattersim_slots=0)
    for method in ("shared", *METHODS):
        root = out / method
        requests = (load(root / "api_ledger.json")["requests"] if (root / "api_ledger.json").is_file() else [])
        cap = c["execution_protocol"]["api_dispatch_caps"].get(method, 0)
        costs = [r["reserved_usd"] if r["estimated_usd"] is None else r["estimated_usd"] for r in requests]
        require(all(math.isfinite(n) and n >= 0 for n in costs) and len(requests) <= cap
                and sum(costs) <= LIMITS["api_limit_usd"].get(method, 0), f"API budget violation: {method}")
        counts["dispatches"] += len(requests)
        counts["api_committed_usd"] += sum(costs)
        if method == "shared":
            continue
        for p in (root / "reservations" / method).glob("round-*.json"):
            r = load(p)
            require(type(r["round"]) is int and 1 <= r["round"] <= budget["rounds"]
                    and p.name == f"round-{r['round']}.json"
                    and r["generation_slots"] == budget["generation_per_round"]
                    and r["evaluation_slots"] == budget["evaluation_per_round"], f"round reservation invalid: {p}")
            counts["generation_slots"] += r["generation_slots"]
            counts["chgnet_slots"] += r["evaluation_slots"]
        path = root / "mattersim_reservation.json"
        if path.is_file():
            slots = load(path)["slots"]
            require(slots == budget["evaluation_slots"], f"oracle reservation invalid: {method}")
            counts["mattersim_slots"] += slots
    return counts


def host_preflight(out):
    require(psutil.virtual_memory().available >= LIMITS["minimum_host_available_ram_bytes"], "host memory unavailable")
    require(shutil.disk_usage(out).free >= LIMITS["seed_filesystem_delta_bytes"] + LIMITS["disk_free_margin_bytes"],
            "insufficient output filesystem capacity")
    result = subprocess.check_output(["nvidia-smi", "-i", str(LIMITS["gpu_index"]),
                                     "--query-gpu=uuid,memory.total,memory.used",
                                     "--format=csv,noheader,nounits"], text=True, timeout=10)
    uuid, total, used = (x.strip() for x in result.strip().split(","))
    require(int(total) >= LIMITS["gpu_min_total_mib"] and int(used) <= LIMITS["gpu_max_initial_used_mib"]
            and os.environ.get("CUDA_VISIBLE_DEVICES") == str(LIMITS["gpu_index"]), "reserved GPU is not available")
    save(out / "host-preflight.json", {"gpu_uuid": uuid, "total_mib": int(total), "used_mib": int(used)})


def require_order(seed, c):
    for prior in c["seeds"][:c["seeds"].index(seed)]:
        root = STUDY / f"seed{prior}"
        require((root / "execution-status.json").is_file() and (root / "systemd-exit.json").is_file()
                and load(root / "execution-status.json")["status"] == "completed_schedule"
                and load(root / "systemd-exit.json")["SERVICE_RESULT"] == "success"
                and load(root / "started.json")["release_seal_sha256"] == sha(FREEZE / "seal.json"),
                f"Seed{prior} must finish under this release before Seed{seed}; no skip after global stop")


def supervised(seed, c, manifests, auth):
    from materials_agent.search.api_reliability import preflight
    need_service()
    reuse = helpers()
    notify, sample = reuse["notify"], reuse["sample"]
    out = STUDY / f"seed{seed}"
    with Journal(STUDY).lock():
        require_order(seed, c)
        out.mkdir()  # never restart/reuse a seed, even after a global failure
        plan = make_plan(seed, c, manifests)
        save(out / "started.json", {**plan, "invocation_id": os.environ["INVOCATION_ID"],
                                    "supervisor_pid": os.getpid(), "authorization_sha256": digest(auth)})
        save(out / "authorization.json", auth)
        start = time.monotonic()
        free = shutil.disk_usage(out).free
        initial_oom = oom_count()

        def terminate(*_):
            raise InterruptedError("supervisor terminated")
        signal.signal(signal.SIGTERM, terminate)

        def limits(rss=0):
            costs = accounting(out, c)
            observation = {**costs, "rss_bytes": rss, "elapsed_seconds": time.monotonic() - start,
                           "disk_delta_bytes": max(0, free - shutil.disk_usage(out).free)}
            from json import dumps
            with (out / "resource-samples.jsonl").open("a") as log:
                log.write(dumps(observation, sort_keys=True) + "\n")
            require(rss <= LIMITS["process_tree_rss_bytes"] and oom_count() == initial_oom
                    and observation["elapsed_seconds"] <= LIMITS["wall_seconds_per_seed"]
                    and observation["disk_delta_bytes"] <= LIMITS["seed_filesystem_delta_bytes"],
                    "shared resource ceiling exceeded")
            notify("WATCHDOG=1")
            return observation

        def launch(worker_seed, method, stage):
            require(seed == worker_seed, "unexpected worker seed")
            root = out / method
            root.mkdir(exist_ok=True)
            failure = root / f"{stage}-local-failure.json"
            command = [sys.executable, str(SCRIPT), "worker", "--seed", str(seed), "--method", method, "--stage", stage]
            unexpected_signals = (-signal.SIGSEGV, -signal.SIGBUS, -signal.SIGKILL, -signal.SIGABRT)
            for attempt in range(1, 2 + LIMITS["max_worker_recovery_attempts"]):
                if failure.is_file():
                    return load(failure)["error_code"]
                save(out / "active-worker.json", {"method": method, "stage": stage, "attempt": attempt})
                with (root / f"{stage}-{attempt}.log").open("x") as log:
                    tick = time.monotonic()
                    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        try:
                            process = psutil.Process(child.pid)
                        except psutil.NoSuchProcess:
                            process = None
                        while child.poll() is None:
                            require(process is not None, "worker process identity unavailable")
                            limits(sample(process)[1])
                            time.sleep(.5)
                        code = child.returncode
                    finally:
                        kill_group(child)
                        save(root / f"{stage}-{attempt}-timing.json",
                             {"wall_seconds": time.monotonic() - tick, "exit_code": child.returncode})
                    limits()
                if code == 0:
                    return None
                if code == LOCAL_EXIT:
                    return load(failure)["error_code"]
                require(code in unexpected_signals, f"unexpected worker error: {method}/{stage} exit {code}")
            return "worker_crash"

        try:
            host_preflight(out)
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env")
            pc = c["planner_config"]
            check = preflight(pc["proxy_url"], pc["model"], authenticated=True)
            save(out / "model-preflight.json", check)
            require(check.get("status_code") == 200 and check.get("model_available") is True, "pinned API model unavailable")
            notify("READY=1\nWATCHDOG=1")
            states = SeedRunner(out, seed, METHODS, launch, lambda s, m: verify_method(out, c, manifests[m])).run()
            limits()
            verify()
            save(out / "execution-status.json", {"status": "completed_schedule", "methods": states, "resources": limits()})
        except BaseException as exc:
            save(out / "execution-status.json", {"status": "global_stop", "error_type": type(exc).__name__})
            raise


def need_service():
    require(os.getenv("INVOCATION_ID") and
            any("phase4-v2-formal.service" in line.split(":", 2)[-1].split("/")
                for line in Path("/proc/self/cgroup").read_text().splitlines()), "formal systemd service required")


def stop_post(out):
    marker = out / "started.json"
    if not marker.is_file() or load(marker)["invocation_id"] != os.environ.get("INVOCATION_ID"):
        return
    scheduler = {key: os.getenv(key) for key in ("SERVICE_RESULT", "EXIT_CODE", "EXIT_STATUS", "INVOCATION_ID")}
    status = out / "execution-status.json"
    if not status.is_file() or scheduler["SERVICE_RESULT"] != "success":
        prior = load(status) if status.is_file() else {}
        save(status, {**prior, "status": "global_stop", "scheduler": scheduler})
        for m in METHODS:
            p = out / m / "status.json"
            if p.is_file():
                state = load(p)
                if state["search_status"] == "running":
                    state.update(search_status="interrupted", search_failure="global_stop", evaluation_eligible=False)
                if state["evaluation_status"] == "running":
                    state.update(evaluation_status="interrupted", evaluation_failure="global_stop",
                                 primary_endpoints=dict(NULL_ENDPOINTS))
                if m in PAIR and state["pair_status"] != "complete":
                    state["pair_status"] = "incomplete"
                save(p, state)
    save(out / "systemd-exit.json", scheduler)


def main():
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("dry-run", "submit", "supervise", "worker", "stop-post"), nargs="?", default="dry-run")
    p.add_argument("--seed", type=int, default=103)
    p.add_argument("--authorization", type=Path)
    p.add_argument("--method", choices=("shared", *METHODS))
    p.add_argument("--stage", choices=("initial", "search", "mattersim"))
    a = p.parse_args()
    os.chdir(ROOT)
    out = STUDY / f"seed{a.seed}"
    if a.action == "stop-post":
        need_service()
        stop_post(out)
        return 0
    c, manifests = verify()
    require(a.seed in manifests, "seed outside frozen cohort")
    if a.action == "dry-run":
        plan = make_plan(a.seed, c, manifests[a.seed])
        plan["output_available"] = not out.exists()
        plan["systemd_argv_preview"] = systemd_command(a.seed, "/path/to/explicit-owner-approval.json")
        print(json.dumps(plan, indent=2))
        return 0
    if a.action == "worker":
        need_service()
        marker = load(out / "started.json")
        require(marker["invocation_id"] == os.environ["INVOCATION_ID"] and marker["supervisor_pid"] == os.getppid()
                and marker["release_seal_sha256"] == sha(FREEZE / "seal.json"), "worker not bound to live supervisor")
        active = load(out / "active-worker.json")
        require((active["method"], active["stage"]) == (a.method, a.stage), "worker is not the active assignment")
        auth = approval(a.seed, out / "authorization.json")
        require(digest(auth) == marker["authorization_sha256"], "worker approval changed")
        try:
            run_worker(out, a.seed, a.method, a.stage, c, manifests[a.seed])
        except (LocalFailure, AmbiguousOperation) as exc:
            save(out / a.method / f"{a.stage}-local-failure.json", {
                "error_code": exc.code if isinstance(exc, LocalFailure) else "ambiguous_checkpoint", "detail": str(exc)})
            return LOCAL_EXIT
        return 0
    require(a.authorization is not None, "--authorization is required; no execution approved by this tool")
    auth = approval(a.seed, a.authorization)
    if a.action == "submit":
        require(not out.exists(), "formal seed already attempted")
        require_order(a.seed, c)
        subprocess.run(systemd_command(a.seed, a.authorization.resolve()), check=True)
    else:
        supervised(a.seed, c, manifests[a.seed], auth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
