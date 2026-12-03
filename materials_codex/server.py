"""Newline-framed MCP JSON-RPC over stdin/stdout. Scientific sessions open lazily."""
import argparse
from contextlib import ExitStack, redirect_stdout
import json
import os
from pathlib import Path
import re
import sys
import uuid
from .contracts import TOOLS, Receipt, CandidateFinding

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/codex_materials_agent_mvp"
VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")


def specs():
    return [{"name": n, "description": desc, "inputSchema": args.model_json_schema()}
            for n, (args, desc) in TOOLS.items()]


def options(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["replay", "live"], default="replay")
    p.add_argument("--seed", type=int)
    p.add_argument("--round-limit", type=int, choices=range(1,5), default=4)
    p.add_argument("--authorized-live-run", metavar="UNIQUE_ALLOCATION")
    p.add_argument("--system", action="append", default=[])
    p.add_argument("--export-schema", action="store_true")
    args = p.parse_args(argv)
    if args.mode == "live":
        if (not args.authorized_live_run or not re.fullmatch("[A-Za-z0-9_-]{1,80}", args.authorized_live_run)
            or not args.system or args.seed is None or args.seed <= 0 or 77001 <= args.seed <= 77005
            or 78001 <= args.seed <= 78005):
            p.error("live requires a unique operator allocation, explicit allowed systems and a new admissible seed")
    elif args.authorized_live_run or args.system or args.seed not in (None, *range(77001, 77006)):
        p.error("replay admits only development archive seeds and no live settings")
    if args.seed is None:
        args.seed = 77001
    return args


def main():
    args = options()
    if args.export_schema:
        print(json.dumps({"tools": specs(), "receipt": Receipt.model_json_schema(), "finding": CandidateFinding.model_json_schema()}, indent=2))
        return
    wire = sys.stdout
    initialized = False
    session = None
    init_error = None
    with ExitStack() as stack, redirect_stdout(sys.stderr):
        for line in sys.stdin:
            msg = {}
            try:
                msg = json.loads(line)
                if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
                    raise ValueError("invalid JSON-RPC request")
                method = msg.get("method")
                if "id" not in msg:
                    continue
                if method == "initialize":
                    requested = msg["params"]["protocolVersion"]
                    result = {"protocolVersion": requested if requested in VERSIONS else VERSIONS[0],
                              "capabilities": {"tools": {}}, "serverInfo": {"name": "materials", "version": "1.0.0"}}
                    initialized = True
                elif method == "ping":
                    result = {}
                elif not initialized:
                    raise ValueError("initialize first")
                elif method == "tools/list":
                    result = {"tools": specs()}
                elif method == "tools/call":
                    params = msg["params"]
                    if params.get("name") not in TOOLS:
                        raise ValueError("unknown tool")
                    if init_error:
                        raise ValueError(init_error)
                    if session is None:
                        try:
                            name = "live-" + args.authorized_live_run if args.mode == "live" else "replay-" + uuid.uuid4().hex
                            root = OUT / "runs" / name
                            root.mkdir(parents=True, exist_ok=False)
                            scratch = root / "tmp"
                            scratch.mkdir()
                            os.environ.update(TMPDIR=str(scratch), MPLCONFIGDIR=str(scratch),
                                              XDG_CACHE_HOME=str(scratch), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
                            import tempfile
                            tempfile.tempdir = str(scratch)
                            if args.mode == "replay":
                                os.environ["CUDA_VISIBLE_DEVICES"] = ""
                            from .session import Session
                            if args.mode == "replay":
                                from workflow_bench.cli import compute_guard
                                guard = stack.enter_context(ExitStack())
                                guard.enter_context(compute_guard(root))
                            session = Session(root, args.mode, args.seed, tuple(args.system), args.round_limit)
                            stack.callback(session.close)
                        except Exception as exc:
                            import traceback
                            traceback.print_exc()
                            init_error = "session_init_failed: " + type(exc).__name__ + ": " + str(exc)
                            raise ValueError(init_error) from exc
                    receipt = session.call(params["name"], params.get("arguments", {}))
                    if args.mode == "replay" and params["name"] == "seal_and_validate" and receipt["status"] == "ok":
                        # Some MCP clients terminate stdio helpers without delivering EOF.
                        # Flush the guard covering initialization through final before replying.
                        guard.close()
                        from materials_agent.search.journal import save
                        evidence = json.loads((root / "compute_guard.json").read_text())
                        save(root / "seal_compute_guard.json", evidence)
                        guard.enter_context(compute_guard(root))
                        if evidence["forbidden_calls"]:
                            raise ValueError("offline compute guard recorded a forbidden call")
                    result = {"content": [{"type": "text", "text": json.dumps(receipt, allow_nan=False, separators=(",", ":"))}],
                              "isError": receipt["status"] != "ok"}
                else:
                    response = {"error": {"code": -32601, "message": "method not found"}}
                    result = None
                if result is not None:
                    response = {"result": result}
            except (ValueError, TypeError, KeyError) as exc:
                response = {"error": {"code": -32602, "message": str(exc)}}
            print(json.dumps({"jsonrpc": "2.0", "id": msg.get("id") if isinstance(msg, dict) else None, **response}),
                  file=wire, flush=True)


if __name__ == "__main__":
    main()

