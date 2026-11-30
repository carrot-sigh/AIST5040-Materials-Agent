"""Systemd-supervised development-only launcher; no formal execution entrypoint."""
import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
import sys
import time

import psutil

from phase4_execute import ROOT, load, sha
from materials_agent.search.isolated_v2 import METHODS, PAIR, SeedRunner, run_study, NULL_ENDPOINTS
from materials_agent.search.journal import AmbiguousOperation, Journal, save
from materials_agent.search.correction_v2 import MAX_ATTEMPTS, CorrectedPlanner, LocalFailure


DEV_SEED = 94201
DEV_METHODS = PAIR
DEV_ROUNDS = 2
API_CAP_PER_GROUP = .30
RSS_MAX, DISK_MAX, WALL_MAX = 16_000_000_000, 10_000_000_000, 2400
LOCAL_EXIT = 42
FREEZE = ROOT / "benchmark/phase4-v1.1"
PRIOR_SUPERVISOR = ROOT / "results/phase51r_seed102_recovery/supervise.py"


def helpers():
    # Reuse the prior systemd notification and process-tree sampling implementation.
    return runpy.run_path(str(PRIOR_SUPERVISOR))


@contextmanager
def api():
    import httpx
    from dotenv import load_dotenv
    from openai import OpenAI
    from materials_agent.agent.openai_planner import PlannerConfig
    load_dotenv(ROOT / ".env")
    cfg = replace(PlannerConfig(**load(FREEZE / "benchmark.json")["planner_config"]), max_attempts=MAX_ATTEMPTS)
    with httpx.Client(http2=False, proxy=cfg.proxy_url, trust_env=False) as http, OpenAI(
        api_key=os.environ["OPENAI_API_KEY"], http_client=http, max_retries=0,
        timeout=httpx.Timeout(120, connect=10),
    ) as raw:
        yield cfg, raw


def planner(stack, root, groups, *, oneshot=False):
    from materials_agent.search.dispatch_v2 import DurableDispatch
    cfg, raw = stack.enter_context(api())
    client = DurableDispatch(raw, root / "api_ledger.json", cfg, API_CAP_PER_GROUP, groups * MAX_ATTEMPTS)
    return CorrectedPlanner(client, cfg, root, oneshot_rounds=DEV_ROUNDS if oneshot else None)


def configuration(seed, method):
    c = load(FREEZE / "benchmark.json")
    config = {"experiment_id": "phase4-v2-development", "variants": [method], "rounds": DEV_ROUNDS,
              "generation_per_round": 16, "evaluation_per_round": 4,
              "seed": seed * 1000, "physical": c["physical"]}
    pool_path = ROOT / c["action_pool"]["source"]
    if sha(pool_path) != c["action_pool"]["sha256"]:
        raise ValueError("action pool changed")
    return c, config, load(pool_path)


def verify(out, seed, method):
    from materials_agent.search.worker_v2 import MethodRunner
    c, config, pool = configuration(seed, method)
    root = out / method
    runner = MethodRunner(root, config, pool, None, None, Journal(root))
    runner.verify_complete(method)


def worker(out, seed, method, stage):
    from materials_agent.search.worker_v2 import CheckedPhysics, MethodRunner, prepare_shared, SharedPlanner
    from materials_agent.search.physics import PhysicalPipeline
    from materials_agent.search.baseline_experiment import BaselinePipeline
    from materials_agent.search.baseline_policies import RandomSystem, LinUCB, MatterGenDirect
    if not os.getenv("INVOCATION_ID") or not (out / "started.json").exists():
        raise RuntimeError("supervised execution required")
    c, config, pool = configuration(seed, method)
    root = out / method
    j = Journal(root)
    with j.lock(), ExitStack() as stack:
        if method == "shared":
            if stage != "initial":
                raise ValueError("invalid shared stage")
            runner = MethodRunner(root, config, pool, None, None, j)
            prepare_shared(runner, planner(stack, root, 1), root / "decision.json")
            return
        policy = None
        if stage == "search":
            if method in PAIR:
                policy = SharedPlanner(planner(stack, root, DEV_ROUNDS - 1), out / "shared/decision.json")
            elif method == "oneshot":
                policy = planner(stack, root, 1, oneshot=True)
            else:
                policy = {"random": lambda: RandomSystem(seed), "linucb": lambda: LinUCB(1., seed),
                          "direct": MatterGenDirect}[method]()
        else:
            statuses = [load(out / m / "status.json") for m in DEV_METHODS]
            if (not all(s["search_status"] in ("completed", "failed", "blocked") for s in statuses)
                    or not load(root / "status.json")["evaluation_eligible"]):
                raise ValueError("independent evaluation gate not satisfied")
        paths = {**c["paths"], "energy_cache": str(root / "energy_cache")}
        kwargs = dict(generation_slots=16, evaluation_slots=4, direct=True) if method == "direct" else {}
        pipeline = (BaselinePipeline if method == "direct" else PhysicalPipeline)(
            root, pool, config["physical"], paths, j, **kwargs)
        stack.callback(pipeline.close)
        wrapped = CheckedPhysics(pipeline, 16, 4, inject_empty=(
            method == "diagnostic" and stage == "search"))
        runner = MethodRunner(root, config, pool, policy, wrapped, j)
        if stage == "search":
            runner.search()
        else:
            runner.final_evaluate()


def kill_group(child):
    # Kill the group even if its leader has already exited. systemd provides a
    # separate cgroup-wide cleanup fence if the supervisor itself is lost.
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()


def oom_count():
    relative = Path("/proc/self/cgroup").read_text().strip().split(":", 2)[2].lstrip("/")
    counts = dict(line.split() for line in (Path("/sys/fs/cgroup") / relative / "memory.events").read_text().splitlines())
    return int(counts["oom_kill"])


def supervised(out):
    from phase41_execute import validate
    from materials_agent.search.api_reliability import preflight
    if not os.getenv("INVOCATION_ID") or not os.getenv("NOTIFY_SOCKET"):
        raise RuntimeError("launch via phase42_submit.sh")
    reuse = helpers()
    notify, sample = reuse["notify"], reuse["sample"]
    with (out / "started.json").open("x") as marker:
        marker.write(json.dumps({"seed": DEV_SEED, "methods": DEV_METHODS, "rounds": DEV_ROUNDS,
                                 "fault_injection": "diagnostic first generation returns empty"}))
        marker.flush()
        os.fsync(marker.fileno())
    def terminated(*_):
        raise InterruptedError("supervisor terminated by systemd")
    signal.signal(signal.SIGTERM, terminated)
    start, free_before, initial_oom = time.monotonic(), shutil.disk_usage(out).free, oom_count()

    def limits(rss=0):
        disk = max(0, free_before - shutil.disk_usage(out).free)
        rows = [r for p in out.glob("*/api_ledger.json") for r in load(p)["requests"]]
        commitment = sum(r["reserved_usd"] if r["estimated_usd"] is None else r["estimated_usd"] for r in rows)
        slots = [load(p) for p in out.glob("*/reservations/*/round-*.json")]
        oracle_slots = sum(load(p)["slots"] for p in out.glob("*/mattersim_reservation.json"))
        elapsed = time.monotonic() - start
        costs = {"elapsed_seconds": elapsed, "rss_bytes": rss, "disk_delta_bytes": disk,
                 "api_committed_usd": commitment, "api_calls": len(rows),
                 "generation_slots": sum(r["generation_slots"] for r in slots),
                 "evaluation_slots": sum(r["evaluation_slots"] for r in slots), "mattersim_slots": oracle_slots}
        with (out / "resource-samples.jsonl").open("a") as f:
            f.write(json.dumps(costs) + "\n")
        if (elapsed > WALL_MAX or rss > RSS_MAX or disk > DISK_MAX or oom_count() != initial_oom
                or commitment > 3 * API_CAP_PER_GROUP or len(rows) > (1 + 2 * (DEV_ROUNDS - 1)) * MAX_ATTEMPTS
                or costs["generation_slots"] > 2 * DEV_ROUNDS * 16
                or costs["evaluation_slots"] > 2 * DEV_ROUNDS * 4 or oracle_slots > 2 * DEV_ROUNDS * 4):
            raise RuntimeError("shared resource ceiling exceeded")
        notify("WATCHDOG=1")
        return costs

    def launch(seed, method, stage):
        root = out / method
        root.mkdir(exist_ok=True)
        for attempt in (1, 2):
            failure_file = root / f"{stage}-local-failure.json"
            if failure_file.exists():
                return load(failure_file)["error_code"]
            with (root / f"{stage}-{attempt}.log").open("x") as log:
                child = subprocess.Popen([sys.executable, __file__, "worker", str(out), method, stage],
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    save(out / "active-worker.json", {"method": method, "stage": stage, "pid": child.pid})
                    try:
                        process = psutil.Process(child.pid)
                    except psutil.NoSuchProcess:
                        process = None
                    while child.poll() is None:
                        if process is None:
                            raise RuntimeError("live worker has no process identity")
                        _, rss = sample(process)
                        limits(rss)
                        time.sleep(.5)
                    code = child.returncode
                finally:
                    kill_group(child)
                limits()
            if code == 0:
                return None
            if code == LOCAL_EXIT:
                return load(failure_file)["error_code"]
            if code not in (-signal.SIGSEGV, -signal.SIGBUS, -signal.SIGKILL, -signal.SIGABRT):
                raise RuntimeError(f"unexpected worker failure: {method}/{stage} ({code}); see worker log")
            # A single worker crash recovery, only with the supervisor still
            # live. Journal intents prevent repeating uncertain work.
            print(f"worker crash: {method}/{stage} ({code}), recovery attempt {attempt}", flush=True)
        return "worker_crash"

    try:
        validate()
        with api() as (cfg, _):
            check = preflight(cfg.proxy_url, cfg.model, authenticated=True)
            save(out / "model_preflight.json", check)
            if check.get("status_code") != 200 or check.get("model_available") is not True:
                raise RuntimeError("shared API preflight failed")
        notify("READY=1\nWATCHDOG=1")
        study = run_study([SeedRunner(out, DEV_SEED, DEV_METHODS, launch, lambda s, m: verify(out, s, m))])
        states = study[DEV_SEED]
        save(out / "execution-status.json", {"status": "completed_schedule", "methods": states, "resources": limits()})
    except BaseException as exc:
        save(out / "execution-status.json", {"status": "global_stop", "error_type": type(exc).__name__})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("supervise", "worker", "stop-post"))
    p.add_argument("out", type=Path)
    p.add_argument("method", nargs="?", choices=("shared", *METHODS))
    p.add_argument("stage", nargs="?", choices=("initial", "search", "mattersim"))
    a = p.parse_args()
    out = a.out.resolve()
    if out.parent != ROOT / "results" or not out.name.startswith(f"phase42_dev_seed{DEV_SEED}_"):
        p.error("only a dedicated fresh development directory is supported")
    if a.action == "supervise":
        supervised(out)
    elif a.action == "worker":
        if (a.method, a.stage) not in {("shared", "initial"), *((m, s) for m in DEV_METHODS for s in ("search", "mattersim"))}:
            p.error("invalid development stage")
        try:
            worker(out, DEV_SEED, a.method, a.stage)
        except (LocalFailure, AmbiguousOperation) as exc:
            save(out / a.method / f"{a.stage}-local-failure.json", {
                "error_code": exc.code if isinstance(exc, LocalFailure) else "ambiguous_checkpoint",
                "detail": str(exc)})
            return LOCAL_EXIT
    else:
        helpers()["write"](out / "systemd-exit.json", {k: os.getenv(k) for k in
                           ("SERVICE_RESULT", "EXIT_CODE", "EXIT_STATUS", "INVOCATION_ID")})
        scheduler = load(out / "systemd-exit.json")
        if (out / "started.json").exists() and not (out / "execution-status.json").exists():
            save(out / "execution-status.json", {"status": "global_stop", "scheduler": scheduler})
        if (out / "execution-status.json").exists() and load(out / "execution-status.json")["status"] == "global_stop":
            for method in DEV_METHODS:
                path = out / method / "status.json"
                if not path.exists():
                    continue
                state = load(path)
                if state["search_status"] == "running":
                    state.update(search_status="interrupted", search_failure="global_stop",
                                 evaluation_eligible=False)
                if state["evaluation_status"] == "running":
                    state.update(evaluation_status="interrupted", evaluation_failure="global_stop",
                                 primary_endpoints=dict(NULL_ENDPOINTS))
                if state["pair_status"] != "complete":
                    state["pair_status"] = "incomplete"
                save(path, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
