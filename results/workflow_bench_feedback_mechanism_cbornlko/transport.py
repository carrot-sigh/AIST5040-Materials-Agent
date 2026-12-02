"""The frozen CLI transport plus accounting and last-moment deadline/visibility checks."""
import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from unittest.mock import patch
from study import BASE, MODEL, codex_cli, save, sha, sha256

TZ=ZoneInfo("Asia/Hong_Kong")
CUTOFF=datetime(2026,12,3,12,tzinfo=TZ)
def now():
    return datetime.now(TZ)
def allowed():
    return now()<CUTOFF

class IntegrityStop(RuntimeError):
    pass

def verify_visible(cwd, payload, expected):
    files=sorted(p.name for p in cwd.iterdir())
    if files!=["schema.json"] or (cwd/"schema.json").is_symlink() or json.loads((cwd/"schema.json").read_bytes())!=codex_cli.PlanEnvelope.model_json_schema():
        raise IntegrityStop("unexpected_visible_workspace")
    if payload!=json.dumps(expected,sort_keys=True,allow_nan=False).encode():
        raise IntegrityStop("model_stdin_mismatch")
    return {"files":files,"schema_sha256":sha(cwd/"schema.json"),"stdin_sha256":sha256(payload).hexdigest()}

class Calls:
    def __init__(self,folder,version):
        self.folder,self.version=folder,version
        folder.mkdir()
        self.entries=[]
    def decide(self,call_id,bundle,*,deadline=None):
        if not allowed():
            return None,"cutoff_not_started",None
        if any(c["call_id"]==call_id for c in self.entries) or len(self.entries)>=18:
            raise IntegrityStop("repeat_or_over_budget_call")
        folder=self.folder/call_id
        folder.mkdir()
        entry={"call_id":call_id,"attempt_started":now().isoformat(),"quota_consumed":1}
        self.entries.append(entry)
        save(self.folder/"ledger.json",self.entries)
        backend=codex_cli.CodexDecisionBackend(self.version,MODEL,folder)
        real=codex_cli.run_process
        def bounded(argv,cwd,destination,timeout,*,payload=None,env=None):
            if argv[:2]==[codex_cli.CODEX,"exec"]:
                inspection=verify_visible(cwd,payload,bundle)
                save(folder/"visible_input.json",{**inspection,"instructions_sha256":sha256(bundle["instructions"].encode()).hexdigest(),
                     "contract_sha256":sha(BASE/"public_contract.json"),"model":MODEL.model,"effort":MODEL.reasoning_effort,
                     "cwd":str(cwd),"system_path":env.get("PATH"),"argv":argv})
                if not allowed():
                    raise TimeoutError("deadline_before_cli_exec")
            return real(argv,cwd,destination,timeout,payload=payload,env=env)
        start=time.monotonic()
        raw=None
        try:
            with patch.object(codex_cli,"run_process",bounded):
                plan,error,started=backend.decide(bundle,1,MODEL.decision_timeout_seconds,deadline=min(deadline or float('inf'),time.monotonic()+MODEL.decision_timeout_seconds))
            recpath=folder/"decision-01/decision.json"
            record=json.loads(recpath.read_bytes())
            if plan is not None:
                envelope=codex_cli.PlanEnvelope.model_validate_json((folder/"decision-01/final.txt").read_text())
                raw=envelope.plan_json
                (folder/"raw_plan.json").write_bytes(raw.encode())
            entry.update({"cli_model_process_attempted":started,"exit_code":record.get("exit_code"),
                          "token_fields":record.get("token_fields"),"returned_model":record.get("returned_model"),
                          "price":record.get("price"),"api_requests":record.get("api_requests"),
                          "usage_missing_reason":record.get("token_missing_reason") or "see raw CLI telemetry; unavailable fields stay null",
                          "visible_retry_lines":None})
            stdout=folder/"decision-01/stdout.jsonl"
            stderr=folder/"decision-01/stderr.log"
            if stdout.exists():
                # Do not mistake generated plan prose for transport retries.
                retry_lines=[]
                for n,line in enumerate(stdout.read_text(errors="replace").splitlines(),1):
                    try: item=json.loads(line)
                    except ValueError: continue
                    if item.get("type") in ("error","warning") and any(w in str(item).lower() for w in ("retry","reconnect")):
                        retry_lines.append(["stdout",n])
                if stderr.exists():
                    retry_lines.extend(["stderr",n] for n,line in enumerate(stderr.read_text(errors="replace").splitlines(),1)
                                      if any(w in line.lower() for w in ("retrying","reconnecting")))
                entry["visible_retry_lines"]=retry_lines
        except (OSError,RuntimeError,ValueError) as exc:
            entry.update(error=type(exc).__name__+":"+str(exc)[:200])
            raise
        finally:
            entry["elapsed_seconds"]=time.monotonic()-start
            entry["finished_at"]=now().isoformat()
            save(self.folder/"ledger.json",self.entries)
        entry["error"]=error
        save(self.folder/"ledger.json",self.entries)
        if error=="sandbox_canary_unproven":
            raise IntegrityStop(error)
        return plan,error,raw

