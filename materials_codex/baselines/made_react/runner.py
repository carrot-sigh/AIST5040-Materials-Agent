"""Future host entry points. Inspection never initializes a live session."""
from contextlib import contextmanager
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import os
import sys
from time import monotonic

from .event_logger import EventLog, canonical
from .guidance import GUIDANCE, TASK
from .model_access import ModelSpec

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / "results/codex_made_react_integration/20261202_v1"
DEFAULT_PLAN = BUNDLE / "benchmark.json"
METHODS = {
    "R0": {"harness": "deterministic_m3", "guidance": "frozen_router"},
    "R1": {"harness": "dspy_react", "guidance": "none"},
    "R2": {"harness": "dspy_react", "guidance": "matched_v2"},
    "R3": {"harness": "codex_native", "guidance": "none"},
    "R4": {"harness": "codex_native", "guidance": "materials_discovery_v2"},
}
PHYSICS = {"generation": 64, "spe": 64, "chgnet": 16, "mattersim": 16}
MODEL_LIMITS = {"adaptive_tool_calls": 192, "react_iterations": 192, "react_model_calls": 193,
                "codex_outer_turns": 1}
SKILL = ROOT / "materials_codex/made_plus_v2/skill/materials-discovery/SKILL.md"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    with path.open("x", encoding="utf-8") as f:
        f.write(canonical(value) + "\n")


def validate(plan):
    if plan["methods"] != METHODS or plan["physical_limits"] != PHYSICS or plan["model_limits"] != MODEL_LIMITS:
        raise ValueError("benchmark method or budget drift")
    if plan["objective"] != {"hull_lt_ev_atom": .10, "bulk_modulus_gt_gpa": 200,
                             "novel": True, "unique": True}:
        raise ValueError("benchmark endpoint drift")
    if (plan.get("generators") != ["mattergen", "chemeleon"]
            or not plan["systems"] or len(set(plan["systems"])) != len(plan["systems"])):
        raise ValueError("invalid benchmark action space")
    if len(plan["seeds"]) != 5:
        raise ValueError("expected five seed allocations")
    if plan["status"] == "pending":
        if plan["seeds"] != [None] * 5:
            raise ValueError("pending seed slots must remain unallocated")
    elif plan["status"] == "approved":
        seeds = plan["seeds"]
        if any(type(seed) is not int or seed < 1 for seed in seeds) or len(set(seeds)) != 5:
            raise ValueError("five distinct approved seeds required")
        if set(seeds) & {*range(77001, 77006), *range(78001, 78006), 79211, 79212, *range(79601, 79606)}:
            raise ValueError("seed overlaps a known protected or development allocation")
    else:
        raise ValueError("unknown benchmark status")
    ModelSpec(**plan["react_model"])
    return plan


def admitted(plan_path, approval_path):
    plan = validate(read(plan_path))
    if plan["status"] != "approved":
        raise RuntimeError("benchmark_pending")
    approval = read(approval_path)
    if (approval.get("plan_sha256") != sha(plan_path)
            or approval.get("authorized_after_existing_experiments_complete") is not True
            or approval.get("v2_physics_verified") is not True
            or approval.get("native_isolation_verified") is not True
            or approval.get("fresh_seed_allocation_verified") is not True):
        raise RuntimeError("missing future launch authorization or preflight evidence")
    if approval.get("matched_model_inference_verified") is not True:
        raise RuntimeError("matched_model_access_pending")
    if not ModelSpec(**plan["react_model"]).matches_codex_configuration:
        raise RuntimeError("nonmatched_model_requires_separate_experimental_design")
    draft = validate(read(DEFAULT_PLAN))
    immutable = ("systems", "generators", "sources", "tool_catalog_sha256", "react_model", "codex_model")
    if any(plan[key] != draft[key] for key in immutable):
        raise RuntimeError("approved launch differs from the delivered source or action-space lock")
    from .tool_gateway import catalog
    from .event_logger import digest

    files = plan["sources"]
    if not files or any(not (ROOT / name).resolve().is_relative_to(ROOT) or
                        sha(ROOT / name) != value for name, value in files.items()):
        raise RuntimeError("frozen source identity changed")
    if plan["tool_catalog_sha256"] != digest(catalog()):
        raise RuntimeError("tool schema drift")
    return plan


def allocate(plan, out, method, seed):
    from materials_codex.made_plus_v2.session import StudyBuffer
    from materials_codex.made_plus_v2.study import PILOT
    from materials_codex.multigenerator.contracts import Limits, Objective

    objective = Objective(systems=plan["systems"], limits=Limits(**PHYSICS, decisions=int(method != "R0")))
    return StudyBuffer(out / "episode", "live", seed, method, objective,
                       PILOT, plan["generators"], cache=out.parent / "physical_cache")


def run_in_process(plan, out, method, seed):
    from .tool_gateway import ToolGateway
    from .model_access import budgeted_lm, create_openai_lm
    from .react_agent import run_react

    upstream = create_openai_lm(ModelSpec(**plan["react_model"])) if method in ("R1", "R2") else None
    session = allocate(plan, out, method, seed)
    try:
        with EventLog(out / "tool_events.jsonl", provenance="live_v2") as log:
            gateway = ToolGateway(session, log, max_calls=MODEL_LIMITS["adaptive_tool_calls"])
            if method == "R0":
                from materials_codex.made_plus_v2.planner import fixed

                class RoutedSession:
                    def __getattr__(self, name):
                        return getattr(session, name)

                    def checked(self, name, args):
                        receipt = gateway.call(name, args)
                        if receipt["status"] != "ok":
                            raise RuntimeError(receipt.get("reason", "tool_error"))
                        return receipt["data"]

                fixed(RoutedSession(), "M3", seed)
            else:
                decision = session.call("decision", {})
                if decision["status"] != "ok":
                    raise RuntimeError("decision_reservation_failed")
                lm = budgeted_lm(upstream, log, max_calls=MODEL_LIMITS["react_model_calls"],
                                 spec=ModelSpec(**plan["react_model"]))
                try:
                    run_react(method, gateway, lm, log, max_iterations=MODEL_LIMITS["react_iterations"],
                              task="Complete the shared materials discovery task.")
                except Exception as exc:
                    if not gateway.seal_receipt or gateway.interrupted:
                        raise
                    log.write("post_seal_model_error", error_type=type(exc).__name__)
            return gateway.seal_receipt
    finally:
        session.engine.close()


@contextmanager
def run_lock(root):
    with (root / ".allocation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute(args):
    plan = admitted(args.plan, args.approval)
    if args.method not in METHODS or args.seed not in plan["seeds"]:
        raise ValueError("allocation absent from the approved plan")
    future = (BUNDLE / "future_runs").resolve()
    root = args.output.resolve()
    if root.parent != future:
        raise ValueError("output must be a direct child of the integration future_runs directory")
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        identity = root / "identity.json"
        expected = {"plan_sha256": sha(args.plan), "approval_sha256": sha(args.approval)}
        if not identity.exists():
            write_new(identity, expected)
        if read(identity) != expected:
            raise RuntimeError("output belongs to a different approved benchmark")
        out = root / f"{args.method}-{args.seed}"
        out.mkdir()  # Single attempt. Never resume an ambiguous dispatch.
        temp = out / "tmp"
        temp.mkdir()
        os.environ.update(TMPDIR=str(temp), MPLCONFIGDIR=str(temp), HF_HUB_OFFLINE="1",
                          TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled",
                          DSPY_CACHEDIR=str(temp / "dspy_cache"), LITELLM_LOCAL_MODEL_COST_MAP="True")
        start = monotonic()
        write_new(out / "intent.json", {**expected, "method": args.method, "seed": args.seed})
        try:
            if METHODS[args.method]["harness"] == "codex_native":
                from .native import run_native
                receipt = run_native(args, out)
            else:
                receipt = run_in_process(plan, out, args.method, args.seed)
            if receipt:
                write_new(out / "seal_receipt.json", receipt)
            write_new(out / "exit.json", {"status": "sealed" if receipt else "unsealed",
                                           "elapsed_seconds": monotonic()-start})
        except Exception as exc:
            write_new(out / "exit.json", {"status": "needs_reconciliation",
                                           "error_type": type(exc).__name__,
                                           "elapsed_seconds": monotonic()-start})
            raise RuntimeError("allocation stopped; preserve receipts and reconcile before any further action") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect", help="Validate and print the frozen design without opening an episode")
    live = sub.add_parser("run", help="Future operator-authorized single allocation")
    live.add_argument("--approval", required=True, type=Path)
    live.add_argument("--method", required=True, choices=METHODS)
    live.add_argument("--seed", required=True, type=int)
    live.add_argument("--output", required=True, type=Path)
    report = sub.add_parser("report", help="Read future allocation receipts and emit JSON")
    report.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "inspect":
        print(json.dumps(validate(read(args.plan)), indent=2))
    elif args.command == "report":
        from .report import summarize
        print(json.dumps(summarize(validate(read(args.plan)), args.output), indent=2))
    else:
        execute(args)


if __name__ == "__main__":
    main()
