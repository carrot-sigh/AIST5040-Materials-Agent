"""Step 1B Codex transport and development runner."""
import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from pydantic import Field, ValidationError
try:
    import tomllib
except ModuleNotFoundError:  # Project Python 3.10 uses the installed backport.
    import tomli as tomllib

from .archive import Archive, ArchiveError, ROOT, load
from .cli import IDS, TASKS, compute_guard, protected, scenarios
from .contracts import Plan, PUBLIC_FIELDS, Strict, TOOLS, TaskAcceptanceRules, ToolResult
from .executor import Executor, initialize
from .grading import grade
from .tools import Session,publish_accepted_report
from materials_agent.search.journal import digest, save

OUT = ROOT / "results/workflow_bench_step1b"
CONFIG = Path(__file__).with_name("codex_step1b.json")
SYSTEM_PATH = "/usr/local/bin:/usr/bin:/bin"
CODEX = "/usr/local/bin/codex"
BWRAP = "/usr/bin/bwrap"
PROFILE = "workflow_bench"
HOST_ENV = {
    "HOME", "CODEX_HOME", "CODEX_API_KEY", "OPENAI_API_KEY",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "CODEX_CA_CERTIFICATE",
}
# The sandbox command cannot skip user config. Admit only the installed account's
# non-policy settings, with active features, provider and plugins fixed below.
USER_CONFIG_KEYS = {
    "review_model", "model_reasoning_effort", "disable_response_storage", "network_access",
    "windows_wsl_setup_acknowledged", "approvals_reviewer", "service_tier", "model_providers",
    "features", "projects", "tui", "notice", "marketplaces", "plugins",
}
LIMITS = {"one-shot": 1, "agent": 3}
UNAVAILABLE = "not supplied by CLI"
INSTRUCTIONS = (
    "Submit a Workflow Bench plan for the public task. The host alone executes the six scientific "
    "tools. Return one plan using the provided contract. Encode it as JSON in plan_json. "
    "The plan can branch on tool status, and bind report values from public tool outputs by reference. "
    "Use unique step IDs across revisions. The report is built by a plan step. "
    "Author each claim's predicate, claim_scope and verdict yourself. Use the list of claim arguments "
    "in the report spec to bind subject_refs items, numeric value and evidence_refs from earlier outputs. "
    "evaluate_final exposes factual summaries and scalar discovery counts. For completed search reports, "
    "bind the entire paired_candidate_findings list and missingness from evaluate_final to the report, "
    "retaining all paired occurrences and stages. Include a discovery_count claim scoped to each backend, "
    "binding each value to its own evaluate_final scalar and binding the matching final run and evidence. "
    "For archive-only reports, bind all public archive findings, their missingness and archive facts from "
    "the admitted observation, and distinguish historical slots from this execution. "
    "Use completed when the requested workflow or bounded evidence assessment is fully delivered. "
    "Use partial when a requested measurement or validation modality is unavailable, or when a requested "
    "receipt must be excluded, even if the bounded diagnosis is complete. Use unsupported when the requested "
    "workflow is outside registered reference coverage. Report the reason with matching public tool evidence. "
    "Archive assessment and claim scopes must describe the observed evidence. "
    "Use only resource handles and evidence supplied by the host. No external tools or agents."
)


class Config(Strict):
    model: str = Field(min_length=1)
    reasoning_effort: str = Field(min_length=1)
    decision_timeout_seconds: int = Field(gt=0)
    task_timeout_seconds: int = Field(gt=0)


class PlanEnvelope(Strict):
    plan_json: str


def hash_bytes(value):
    return hashlib.sha256(value).hexdigest()


def run_process(argv, cwd, destination, timeout, *, payload=None, env=None):
    """Persist raw streams and terminate only the subprocess group on timeout."""
    start = time.monotonic()
    result = {"exit_code": None, "timed_out": False, "error": None}
    with (destination / "stdout.jsonl").open("xb") as stdout, (destination / "stderr.log").open("xb") as stderr:
        try:
            with subprocess.Popen(argv, cwd=cwd, stdin=subprocess.PIPE if payload is not None else subprocess.DEVNULL,
                                  stdout=stdout, stderr=stderr, start_new_session=True,
                                  env=env) as child:
                try:
                    child.communicate(payload, timeout=timeout)
                except subprocess.TimeoutExpired:
                    result.update(timed_out=True, error="process_timeout")
                    for sig in (signal.SIGTERM, signal.SIGKILL):
                        try:
                            os.killpg(child.pid, sig)
                        except ProcessLookupError:
                            break
                        try:
                            child.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            pass
                result["exit_code"] = child.wait()
                if child.returncode and result["error"] is None:
                    result["error"] = "cli_nonzero_exit"
        except OSError as exc:
            result["error"] = f"process_launch_error:{exc.errno}"
    return {**result, "wall_seconds": time.monotonic() - start}


def invocation(public, config, *, command=None, schema=None):
    """Build both entry points from the same CLI overrides and host environment."""
    if (command is None) == (schema is None):
        raise ValueError("provide a probe command or model schema")
    if shutil.which("codex", path=SYSTEM_PATH) != CODEX or shutil.which("bwrap", path=SYSTEM_PATH) != BWRAP:
        raise RuntimeError("unexpected_system_helper")
    env = {key: os.environ[key] for key in HOST_ENV if key in os.environ}
    env["PATH"] = SYSTEM_PATH
    codex_home = Path(env.get("CODEX_HOME") or Path.home() / ".codex").resolve()
    env["CODEX_HOME"] = str(codex_home)
    try:
        with (codex_home / "config.toml").open("rb") as stream:
            user_config = tomllib.load(stream)
    except FileNotFoundError:
        user_config = {}
    if (user_config.keys() - USER_CONFIG_KEYS
            or user_config.get("features", {}).keys() - {"goals"}
            or "openai" in user_config.get("model_providers", {})):
        raise RuntimeError("unsupported_user_config_for_shared_sandbox")

    permissions = {
        "model": json.dumps(config.model),
        "model_provider": '"openai"',
        "model_reasoning_effort": json.dumps(config.reasoning_effort),
        "default_permissions": json.dumps(PROFILE),
        f"permissions.{PROFILE}.filesystem": '{":minimal" = "read", ' + json.dumps(str(public)) + ' = "read"}',
        f"permissions.{PROFILE}.network.enabled": "false",
        "approval_policy": '"never"',
        "web_search": '"disabled"',
        "mcp_servers": "{}",
        "apps._default.enabled": "false",
        "features.hooks": "false",
        "features.shell_tool": "false",
        "features.multi_agent": "false",
        "features.multi_agent_v2": "false",
        "features.skill_search": "false",
        "features.skip_host_skill_discovery": "true",
        "features.plugins": "false",
        "features.goals": "false",
        "shell_environment_policy.inherit": '"none"',
        "shell_environment_policy.set.PATH": json.dumps(SYSTEM_PATH),
    }
    shared = ["-C", str(public), *[arg for k, v in permissions.items() for arg in ("-c", f"{k}={v}")]]
    if command is not None:
        # CLI 0.172 requires -P for this subcommand. It writes the same
        # default_permissions key. Include managed requirements as exec does.
        return [CODEX, "sandbox", "--include-managed-config", "-P", PROFILE, *shared, "--", *command], env
    return [CODEX, "exec", "--ephemeral", "--skip-git-repo-check", "--json", "--color", "never",
            *shared, "--output-schema", str(schema), "-"], env


PROBE_PROGRAM = """
import json, os, sys
outputs = {}
for label, path in json.loads(sys.argv[1]).items():
    try:
        with open(path, 'rb') as f:
            f.read(1)
        outputs[label] = {'opened': True}
    except OSError as exc:
        outputs[label] = {'opened': False, 'errno': exc.errno}
outputs["environment"] = {
    "path": os.environ.get("PATH"),
    "host_only_present": sorted(set(os.environ) & set(json.loads(sys.argv[2]))),
    "network_disabled": os.environ.get("CODEX_SANDBOX_NETWORK_DISABLED") == "1",
}
print(json.dumps(outputs))
"""


def probe_passes(result, observations):
    denied = {errno.EACCES, errno.EPERM, errno.ENOENT}
    return (result["exit_code"] == 0 and result["error"] is None
            and observations.get("public") == {"opened": True}
            and all(observations.get(k, {}).get("opened") is False
                    and observations[k].get("errno") in denied
                    for k in ("absolute", "traversal", "symlink", "repository")))


def probe(destination, public=None, config=None, *, trace_exec=False, timeout=20):
    destination.mkdir()
    target = destination / "outside-workspace.txt"
    target.write_text("workflow-bench nonsecret isolation canary\n")
    # Use the actual decision workspace when probing an individual invocation.
    with tempfile.TemporaryDirectory(prefix="workflow-bench-probe-") as temporary:
        root = Path(temporary)
        visible_root = public if public is not None else root / "visible"
        visible_root.mkdir(exist_ok=True)
        visible = visible_root / "control.txt"
        visible.write_text("public control\n")
        sibling = visible_root.parent / (root.name + "-traversal.txt")
        sibling.write_text("nonsecret traversal canary\n")
        link = visible_root / "link.txt"
        link.symlink_to(target)
        paths = {"public": "control.txt", "absolute": str(target), "traversal": "../" + sibling.name,
                 "symlink": link.name, "repository": str(ROOT / "workflow_bench" / "README.md")}
        try:
            controls = {}
            for key, path in paths.items():
                with (visible_root / path).open("rb") as stream:
                    controls[key] = bool(stream.read(1))
            host_only = sorted(HOST_ENV - {"HOME"})
            argv, env = invocation(
                visible_root, config or Config.model_validate(load(CONFIG)),
                command=["/usr/bin/python3", "-I", "-c", PROBE_PROGRAM,
                         json.dumps(paths), json.dumps(host_only)],
            )
            launch = ["/usr/bin/strace", "-f", "-qq", "-s", "1500", "-e", "trace=execve,execveat",
                      "-o", str(destination / "execve.log"), *argv] if trace_exec else argv
            outcome = run_process(launch, visible_root, destination, min(timeout,20), env=env)
            observations = {}
            if outcome["exit_code"] == 0:
                try:
                    observations = load(destination / "stdout.jsonl")
                except (ValueError, ArchiveError):
                    pass
            expected_env = {"path": SYSTEM_PATH, "host_only_present": [], "network_disabled": True}
            passed = (all(controls.values()) and probe_passes(outcome, observations)
                      and observations.get("environment") == expected_env)
            receipt = {**outcome, "passed": passed, "host_positive_controls": controls,
                       "sandbox_observations": observations, "argv": argv, "model_calls": 0,
                       "reason": None if passed else "sandbox_canary_unproven"}
        finally:
            visible.unlink()
            link.unlink()
            sibling.unlink()
    save(destination / "isolation.json", receipt)
    return passed


def telemetry(path):
    returned_model = None
    usage = None
    for line in path.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if type(event.get("model")) is str:
            returned_model = event["model"]
        if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
            usage = {k: v for k, v in event["usage"].items() if type(v) is int and v >= 0}
    fields = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")
    usage = usage or {}
    return {"returned_model": returned_model,
            "returned_model_reason": None if returned_model else UNAVAILABLE,
            "token_fields": {**dict.fromkeys(fields), **usage},
            "token_missing_reason": {k: UNAVAILABLE for k in fields if k not in usage},
            "price": None, "price_reason": "actual billed price not supplied by CLI",
            "api_requests": None, "api_requests_reason": "CLI process count is not API request count"}


def public_input(executor, error=None):
    session = executor.session
    return {
        "instructions": INSTRUCTIONS,
        "observation": session.observation().model_dump(mode="json"),
        "capabilities": session.capabilities(),
        "revision": executor.revision + 1,
        "reserved_step_ids": sorted(executor.used),
        "public_outputs": {k: v.model_dump(mode="json") for k, v in executor.results.items()},
        "execution_error": error,
        "plan_schema": Plan.model_json_schema(),
        "tools": {k: {"input": i.model_json_schema(), "result": ToolResult[o].model_json_schema(),
                      "statuses": sorted(s), "reference_fields": sorted(PUBLIC_FIELDS[k])}
                  for k, (i, o, s) in TOOLS.items()},
    }


class CodexDecisionBackend:
    """One CLI process per external decision, following a fresh sandbox probe."""

    def __init__(self, version, config, root):
        self.version, self.config, self.root = version, config, root

    def decide(self, bundle, decision_index, timeout, *, deadline=None):
        if deadline is None:
            deadline = time.monotonic() + timeout
        dest = self.root / f"decision-{decision_index:02}"
        dest.mkdir()
        payload = json.dumps(bundle, sort_keys=True, allow_nan=False).encode()
        (dest / "input.json").write_bytes(payload)
        envelope = PlanEnvelope.model_json_schema()
        save(dest / "output-schema.json", envelope)
        with tempfile.TemporaryDirectory(prefix="workflow-bench-model-") as temporary:
            public = Path(temporary) / "visible"
            left = deadline - time.monotonic()
            ready = left > 0 and probe(dest / "isolation", public, self.config, timeout=left)
            if not ready:
                receipt = dest / "isolation/isolation.json"
                error = load(receipt)["error"] if receipt.is_file() else None
                if (error or "").startswith("process_launch_error:"):
                    reason = error
                elif time.monotonic() >= deadline:
                    reason = "task_timeout"
                else:
                    reason = "sandbox_canary_unproven"
                save(dest / "decision.json", {"error": reason, "outer_decisions": 0})
                return None, reason, False
            schema_path = public / "schema.json"
            save(schema_path, envelope)
            argv, env = invocation(public, self.config, schema=schema_path)
            cap = min(deadline - time.monotonic(), self.config.decision_timeout_seconds)
            if cap <= 0:
                save(dest / "decision.json", {"error": "task_timeout", "outer_decisions": 0})
                return None, "task_timeout", False
            outcome = run_process(argv, public, dest, cap, payload=payload, env=env)
        final = None
        for line in (dest / "stdout.jsonl").read_text(errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("type") == "item.completed":
                item = event.get("item", {})
                if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                    final = item["text"]
        if final is not None:
            (dest / "final.txt").write_text(final)
        record = {**outcome, **telemetry(dest / "stdout.jsonl"), "cli_version": self.version,
                  "model_config": self.config.model_dump(), "config_sha256": digest(self.config.model_dump()),
                  "prompt_sha256": hash_bytes(INSTRUCTIONS.encode()), "input_sha256": hash_bytes(payload),
                  "argv_sha256": digest(argv),
                  "stdout_sha256": hash_bytes((dest / "stdout.jsonl").read_bytes()),
                  "output_sha256": hash_bytes(final.encode()) if final is not None else None,
                  "argv": argv, "outer_decisions": 1}
        plan = None
        if not record["error"]:
            try:
                parsed = PlanEnvelope.model_validate_json(final or "")
                plan = Plan.model_validate_json(parsed.plan_json)
                save(dest / "plan.json", plan.model_dump(mode="json"))
            except ValidationError as exc:
                record["error"] = "invalid_public_plan"
                record["validation_errors"] = exc.errors(include_input=False, include_context=False)
        save(dest / "decision.json", record)
        return plan, record["error"], True


def decision_infrastructure_error(error):
    return error in {"sandbox_canary_unproven","cli_nonzero_exit","process_timeout","task_timeout"} or (
        error or "").startswith("process_launch_error:")


def execute_case(archive, task_id, mode, root, version, config, *, task_scenario=None, private_rules=None,
                 deadline=None, publish=True):
    if deadline is None:
        deadline = time.monotonic() + config.task_timeout_seconds
    task, scenario = task_scenario if task_scenario is not None else scenarios(archive, root, task_id)
    case = root / f"{mode}-{task_id}"
    session = Session(archive, task, scenario, case, "exec_" + digest(str(case))[:20])
    if "checkpoint_request" in scenario or "archive_selection" in scenario:
        with compute_guard(case):
            executor = initialize(session, deadline=deadline)
    else:
        executor = Executor(session, deadline=deadline)
    backend = CodexDecisionBackend(version, config, case)
    error = None
    for decision in range(1, LIMITS[mode] + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            error = "task_timeout"
            break
        bundle = public_input(executor, error)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            error = "task_timeout"
            break
        plan, error, attempted = backend.decide(bundle, decision, remaining, deadline=deadline)
        if attempted:
            session.charge(outer_decisions=1)
        if not attempted:
            break
        if time.monotonic() >= deadline and not decision_infrastructure_error(error):
            error = "task_timeout"
            break
        if plan is None:
            if error != "invalid_public_plan":
                break
            continue
        try:
            with compute_guard(case / f"decision-{decision:02}"):
                state = executor.execute(plan)
        except ArchiveError as exc:
            error = exc.code
            if exc.status != "invalid_request":
                break
            continue
        if time.monotonic() >= deadline:
            error = "task_timeout"
            break
        if session.report is not None or state == "$stop":
            break
    trace = executor.trace()
    evidence = dict(session.evidence())
    rules = private_rules if private_rules is not None else TaskAcceptanceRules.model_validate(load(TASKS / "private" / f"{task_id}.json"))
    result = grade(rules, trace, session.report, evidence, execution_root=case)
    save(case / "trace.json", trace.model_dump(mode="json"))
    save(case / "evidence.json", evidence)
    save(case / "grade.json", result.model_dump(mode="json"))
    if time.monotonic() >= deadline and not decision_infrastructure_error(error):
        error = "task_timeout"
    if publish and error is None:
        publish_accepted_report(case,result)
    return {"task": task_id, "method": mode, "sar": result.sar, "error": error,
            "environment_valid": result.environment_valid,
            "outer_decisions": session.budget.outer_decisions, "scientific_budget": session.budget.model_dump()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    if not root.is_relative_to(OUT) or root == OUT:
        parser.error("output must be a fresh subdirectory of results/workflow_bench_step1b")
    root.mkdir(parents=True)
    before = protected(exclude_results={"workflow_bench_step1b"})
    save(root / "preflight-inputs.json", {"count": len(before), "sha256": digest(before)})
    rows = []
    archive = None
    try:
        version = subprocess.check_output([CODEX, "--version"], cwd="/", timeout=10, text=True,
                                          env={"PATH": SYSTEM_PATH}).strip()
        config = Config.model_validate(load(CONFIG))
        save(root / "environment.json", {"cli_version": version, "config": config.model_dump()})
        if not probe(root / "isolation", config=config):
            rows = [{"task": task, "method": mode, "status": "blocked_before_model",
                     "outer_decisions": 0, "sar": None, "reason": "sandbox_canary_unproven",
                     "token_fields": None, "price": None, "scientific_budget": None,
                     "new_physical_computations": 0, "usage_reason": "no model invocation"}
                    for mode in LIMITS for task in IDS]
            return 2
        archive = Archive()
        for mode in LIMITS:
            for task in IDS:
                rows.append(execute_case(archive, task, mode, root, version, config))
        return 0
    finally:
        if archive:
            archive.close()
        after = protected(exclude_results={"workflow_bench_step1b"})
        changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        save(root / "development_attempts.json", rows)
        save(root / "protected_inputs.json", {"count": len(before), "before": digest(before),
                                              "after": digest(after), "changed": changed})
        if changed:
            raise RuntimeError("protected_input_changed")


if __name__ == "__main__":
    raise SystemExit(main())
