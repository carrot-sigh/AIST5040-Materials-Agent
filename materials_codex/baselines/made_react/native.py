"""Future native Codex app-server bridge, restricted to the same V2 gateway."""
import argparse
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
from time import monotonic

from .runner import (MODEL_LIMITS, ROOT, SKILL, TASK, admitted, allocate, read, sha)


def service(args):
    from materials_codex.multigenerator import server
    from .event_logger import EventLog
    from .tool_gateway import ToolGateway, tool_schema

    plan = admitted(args.plan, args.approval)
    if args.method not in ("R3", "R4") or args.seed not in plan["seeds"]:
        raise ValueError("invalid native allocation")
    out = args.allocation.resolve()
    registered_output = ROOT / "results/codex_made_react_integration/20261202_v1/future_runs"
    if out.parent.parent != registered_output.resolve() or out.name != f"{args.method}-{args.seed}":
        raise ValueError("unexpected allocation path")
    if read(out / "intent.json") != {"method": args.method, "seed": args.seed,
                                     "plan_sha256": sha(args.plan), "approval_sha256": sha(args.approval)}:
        raise RuntimeError("native authorization binding changed")

    def factory():
        session = allocate(plan, out, args.method, args.seed)
        if session.call("decision", {})["status"] != "ok":
            session.engine.close()
            raise RuntimeError("decision_reservation_failed")
        return ToolGateway(session, log, max_calls=MODEL_LIMITS["adaptive_tool_calls"])

    # Mutation is scoped to this dedicated stdio server only.
    server.SCHEMA = tool_schema()
    with EventLog(out / "tool_events.jsonl", provenance="live_v2") as log:
        server.serve(factory)


def run_native(args, out):
    room = out / "room"
    room.mkdir()
    subprocess.run(["git", "init", "-q", str(room)], check=True, timeout=10)
    skill_path = room / ".agents/skills/materials-discovery/SKILL.md"
    if args.method == "R4":
        skill_path.parent.mkdir(parents=True)
        shutil.copyfile(SKILL, skill_path)
    cli = shutil.which("codex")
    if cli is None:
        raise RuntimeError("Codex CLI unavailable")
    svc = ["-B", "-m", "materials_codex.baselines.made_react.native",
           "--plan", str(args.plan.resolve()), "--approval", str(args.approval.resolve()),
           "--method", args.method, "--seed", str(args.seed), "--allocation", str(out)]
    settings = {
        "default_permissions": '"materials_eval"',
        "permissions.materials_eval.filesystem": '{":minimal"="read",'+json.dumps(str(room))+'="read"}',
        "permissions.materials_eval.network.enabled": "false",
        "model_provider": '"openai"', "approval_policy": '"on-request"',
        "web_search": '"disabled"', "features.shell_tool": "false", "features.multi_agent": "false",
        "features.multi_agent_v2": "false", "features.plugins": "false", "features.hooks": "false",
        "apps._default.enabled": "false", "shell_environment_policy.inherit": '"none"',
        "mcp_servers.materials.command": json.dumps(sys.executable),
        "mcp_servers.materials.args": json.dumps(svc),
        "mcp_servers.materials.cwd": json.dumps(str(ROOT)),
        "mcp_servers.materials.env.PYTHONPATH": json.dumps(f"{ROOT}:{ROOT / 'src'}"),
        "mcp_servers.materials.env.TMPDIR": json.dumps(str(out / "tmp")),
        "mcp_servers.materials.env.MPLCONFIGDIR": json.dumps(str(out / "tmp")),
        "mcp_servers.materials.env.HF_HUB_OFFLINE": '"1"',
        "mcp_servers.materials.env.TRANSFORMERS_OFFLINE": '"1"',
        "mcp_servers.materials.env.WANDB_MODE": '"disabled"',
        "mcp_servers.materials.startup_timeout_sec": "60",
        "mcp_servers.materials.tool_timeout_sec": "1200",
    }
    command = [cli, "app-server", *[arg for k, v in settings.items() for arg in ("-c", f"{k}={v}")]]
    permitted = ("HOME", "CODEX_HOME", "CODEX_API_KEY", "OPENAI_API_KEY", "PATH", "SSL_CERT_FILE",
                 "SSL_CERT_DIR", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY")
    env = {k: os.environ[k] for k in permitted if k in os.environ}
    thread_id, calls, seal = None, 0, None
    turn = None
    deadline = monotonic() + 14400
    with (out / "native_events.jsonl").open("x") as log, (out / "native_stderr.log").open("x") as err:
        proc = subprocess.Popen(command, cwd=room, env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err, text=True)
        events = queue.Queue()

        def collect():
            try:
                for line in proc.stdout:
                    events.put(json.loads(line))
            finally:
                events.put(None)

        threading.Thread(target=collect, daemon=True).start()

        def send(message):
            proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()

        def receive():
            nonlocal calls, seal, turn
            event = events.get(timeout=max(.01, deadline-monotonic()))
            if event is None:
                raise RuntimeError("native server exited")
            log.write(json.dumps(event) + "\n")
            log.flush()
            method, params = event.get("method"), event.get("params", {})
            if method and "id" in event:
                meta = params.get("_meta", {})
                if (method != "mcpServer/elicitation/request" or params.get("serverName") != "materials"
                        or thread_id is None or params.get("threadId") != thread_id
                        or params.get("mode") != "form" or meta.get("codex_approval_kind") != "mcp_tool_call"
                        or meta.get("tool_name") not in {"capabilities","generate","screen","evaluate","buffer","seal"}):
                    raise RuntimeError("unexpected native permission request")
                calls += 1
                send({"id": event["id"], "result": {"action": "accept" if calls <=
                      MODEL_LIMITS["adaptive_tool_calls"] else "decline", "content": None}})
                if calls > MODEL_LIMITS["adaptive_tool_calls"]:
                    raise RuntimeError("native tool limit")
            if method == "item/completed":
                item = params["item"]
                if item["type"] == "mcpToolCall":
                    if item["server"] != "materials":
                        raise RuntimeError("unexpected native tool server")
                    if item["tool"] == "seal" and not item.get("error"):
                        receipt = json.loads(item["result"]["content"][0]["text"])
                        if receipt["status"] == "ok":
                            seal = receipt
            if method == "turn/completed":
                turn = params["turn"]
            return event

        def rpc(i, method, params):
            send(dict(id=i, method=method, params=params))
            while True:
                event = receive()
                if event.get("id") == i and "method" not in event:
                    if "error" in event:
                        raise RuntimeError("native protocol rejected " + method)
                    return event["result"]

        try:
            rpc(1, "initialize", {"clientInfo":{"name":"made-react-benchmark","version":"1"},
                                  "capabilities":{"experimentalApi":True}})
            send({"method":"initialized"})
            skills = rpc(2, "skills/list", {"cwds":[str(room)],"forceReload":True})
            matches = [s for g in skills["data"] for s in g["skills"]
                       if s["name"] == "materials-discovery" and s["enabled"]]
            if [s["path"] for s in matches] != ([str(skill_path)] if args.method == "R4" else []):
                raise RuntimeError("native Skill isolation drift")
            result = rpc(3, "thread/start", {"cwd":str(room),"model":"gpt-6.2-sol","ephemeral":True})
            thread_id = result["thread"]["id"]
            if (result["model"] != "gpt-6.2-sol" or result["sandbox"]["type"] != "readOnly"
                    or result["sandbox"].get("networkAccess") is not False
                    or result.get("modelProvider") != "openai"):
                raise RuntimeError("native model or sandbox drift")
            items = [{"type":"skill","name":s["name"],"path":s["path"]} for s in matches]
            items.append({"type":"text","text":TASK})
            rpc(4, "turn/start", {"threadId":thread_id,"effort":"medium","input":items})
            while turn is None:
                receive()
            if turn["status"] != "completed" and seal is None:
                raise RuntimeError("native turn did not complete")
            return seal
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()  # Only this newly spawned child.
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    service(parser.parse_args())
