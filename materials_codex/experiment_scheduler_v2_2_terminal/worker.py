"""Bounded live worker entry points. Importing this module performs no experiment."""
import os
import sys
from pathlib import Path
from .config import OLD,ROOT,MODEL,read,sha,atomic,jobpath,SCOPE,CAMPAIGN,SMOKE,approval

def task_text(b):
    prompt=read(OLD/"protocol.json")["prompts"]["study"]
    return prompt if b==16 else prompt.replace("64 actual draws, 64 SPE, 16 full CHGNet and 16 post-seal MatterSim",
                                                "200 actual draws, 200 SPE, 50 full CHGNet and 50 post-seal MatterSim")

def bind(root,b,m,seed,action):
    from .config import check_config
    root=root.resolve(strict=True)
    if root.parent!=SCOPE:
        raise PermissionError("UNREGISTERED_RUN")
    check_config(root)
    smoke = action == "_smoke"
    if smoke and (b,m,seed) != (0,"M7",0):
        raise PermissionError("INVALID_SMOKE_ALLOCATION")
    authfile = root/("smoke_authorization.json" if smoke else "authorization.json")
    auth = read(authfile)
    expected = approval(SMOKE if smoke else CAMPAIGN,sha(root/"scheduler_config.json"))
    if not isinstance(auth,dict) or any(auth.get(k)!=v for k,v in expected.items()):
        raise PermissionError("MISSING_AUTHORIZATION")
    out=root/"smoke" if smoke else jobpath(root,b,m,seed)
    if read(out/"intent.json") != {"budget":b,"method":m,"seed":seed,"authorization":sha(authfile)}:
        raise PermissionError("ALLOCATION_INTENT")
    from .recovery import record, status_path
    if (out/"work_exit.json").exists() or (record(status_path(out)) or {}).get("state") != "RUNNING":
        raise PermissionError("ALLOCATION_NOT_RUNNING")
    if smoke and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("SMOKE_REQUIRES_CPU")
    if action!="_smoke" and os.environ.get("CUDA_VISIBLE_DEVICES")!=auth["gpu_uuid"]:
        raise PermissionError("DEVICE_MISMATCH")
    return out

def run(action,root,b,m,seed,*,terminal_key=None):
    from .science import session,fixed,Integrity
    out=bind(root,b,m,seed,action)
    if action=="_service":
        from materials_codex.multigenerator import server
        from materials_codex.baselines.made_react.tool_gateway import tool_schema
        if m not in ("M4","M5","M8") or not (out/"room/.git").exists():
            raise PermissionError("UNKNOWN_MCP_ALLOCATION")
        server.SCHEMA=tool_schema()
        return server.serve(lambda:session(root,b,m,seed)[0])
    if action not in ("_smoke","_worker"):
        raise ValueError("INVALID_WORKER")
    with (out/"worker_claim").open("x") as claim:
        claim.write(str(os.getpid())+"\n")
        claim.flush();os.fsync(claim.fileno())
    # Guard even if the launching scheduler disappears. The process owns this
    # dedicated session; no signals are sent to the user's shell or other jobs.
    import signal
    if os.getsid(0)!=os.getpid():
        raise PermissionError("OWNED_PROCESS_GROUP_REQUIRED")
    def expired(_signal,_frame):
        atomic(out/"timeout.json",{"reason":"TRAJECTORY_TIMEOUT"})
        os.killpg(os.getpid(),signal.SIGTERM)
    signal.signal(signal.SIGALRM,expired)
    signal.alarm(190 if action=="_smoke" else 7210)
    reason=None
    try:
        if action=="_worker":
            import torch
            if torch.cuda.device_count()!=1 or str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")!=os.environ["CUDA_VISIBLE_DEVICES"].lower().removeprefix("gpu-"):
                raise Integrity("DEVICE_IDENTITY_MISMATCH")
        if action=="_smoke" or m=="M7":
            reason=private_run(out,root,b,m,seed,action=="_smoke",terminal_key=terminal_key)
        elif m in ("M4","M5","M8"):
            from .native import run as native
            native(root,b,m,seed,out)
        else:
            science,batches=session(root,b,m,seed)
            try:
                if m.startswith("R-"):
                    from materials_codex.baselines.random_selectors.runner import search
                    final=search(science,batches,m,seed)
                else:
                    final=fixed(science,m,seed,b)
                atomic(science.root/"final.json",final)
            finally:
                science.engine.close()
    except BaseException as exc:
        # Only registered error codes are persisted. SDK exceptions may contain sensitive headers or body.
        known={"M7_CREDENTIAL_PERMISSIONS","M7_ROUTE_MISMATCH","M7_SECRET_NOT_ISOLATED","BLOCKED_AUTH",
               "MATCHED_SOURCE_UNAVAILABLE","CODEX_PROVIDER_UNVERIFIED","CODEX_SUBSCRIPTION_UNVERIFIED","NATIVE_MODEL_FAILURE",
               "NATIVE_ENVIRONMENT_BLOCKED","CODEX_DOTENV_UNVERIFIED","M7_SMOKE_UNVERIFIED"}
        reason=str(exc) if isinstance(exc,Integrity) or str(exc) in known else type(exc).__name__
        import traceback
        atomic(out/"failure_location.json",{"type":type(exc).__name__,"reason":reason,
              "frames":[{"file":f.filename,"line":f.lineno,"function":f.name} for f in traceback.extract_tb(exc.__traceback__)]})
    atomic(out/"work_exit.json",{"reason":reason,"clean_return":reason is None})
    return int(bool(reason))

def private_run(out,root,b,m,seed,smoke,*,terminal_key=None):
    import dspy
    from .m7_v2_adapter.adapter import run_search
    from .m7_v2_adapter.control import Budget,StopEpisode
    from materials_codex.baselines.made_react.event_logger import EventLog
    from .channels import private_client,tunnel
    from .private_lm import responses_lm,signature,smoke_check
    from .science import session
    if not smoke and not verified_smoke(root):
        return "M7_SMOKE_UNVERIFIED"
    from .channels import credential_status
    credential = credential_status(terminal_key=terminal_key)
    if credential != "READY":
        return credential
    if not tunnel():
        return "BLOCKED_TUNNEL"
    with EventLog(out/"gateway.jsonl",provenance="private_responses") as log:
        budget=Budget(log,tool_marker=out/"active_tool.deadline")
        try:
            with private_client(terminal_key=terminal_key) as client:
                if smoke:
                    from materials_codex.made_plus_v2.study import StudyBuffer,PILOT
                    from .science import objective
                    probe=StudyBuffer(out/"capabilities","live",0,"api-smoke",objective(16,"M7"),PILOT,
                                      ["mattergen","chemeleon"],cache=out/"unused_cache")
                    try:
                        ok=smoke_check(client,log,budget,probe)
                    finally:
                        probe.engine.close()
                    atomic(out/"smoke_receipt.json",{"passed":ok,"signature":signature(),"requests":budget.model_calls,
                                                    "verified_tool":"capabilities" if ok else None,"log_sha256":sha(out/"gateway.jsonl")})
                    return None if ok else "M7_SMOKE_FAILED"
                science,_=session(root,b,m,seed)
                try:
                    science.checked("decision",{})
                    lm=responses_lm(client,budget)
                    with dspy.context(adapter=dspy.ChatAdapter(use_json_adapter_fallback=False),disable_history=True):
                        result=run_search(science,lm,budget,task_text(b))
                    atomic(out/"search_end.json",result)
                    if result["reason"] not in ("explicit_finish","planner_stopped","iteration_exhausted"):
                        return result["reason"]
                finally:
                    science.engine.close()
        except StopEpisode as exc:
            return str(exc)

def verified_smoke(root):
    from .private_lm import signature
    directory=root/"smoke"
    try:
        authfile = root/"smoke_authorization.json"
        auth = read(authfile)
        expected = approval(SMOKE,sha(root/"scheduler_config.json"))
        if any(auth.get(k)!=v for k,v in expected.items()):
            return False
        rec=read(directory/"smoke_receipt.json")
        return (read(directory/"work_exit.json")["clean_return"] and rec["passed"] is True and rec["verified_tool"]=="capabilities"
                and rec["signature"]==signature() and rec["log_sha256"]==sha(directory/"gateway.jsonl")
                and read(directory/"intent.json")==dict(budget=0, method="M7", seed=0, authorization=sha(authfile))
                and type(rec.get("requests")) is int and 1 <= rec["requests"] <= 3)
    except (OSError,KeyError,ValueError,TypeError,AttributeError):
        return False
