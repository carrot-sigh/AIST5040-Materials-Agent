"""Single-writer queue. Immutable intents precede external work. Derived tables can be rebuilt."""
import csv
import fcntl
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from .channels import codex_env,codex_gate,tunnel,M7_CIRCUIT,private_preflight,m7_env
from .config import *
from .science import Integrity,finalize,reference_check,generation_index

from .recovery import AMBIGUOUS, NATIVE, native_returned, record, state, status_path

def current(root):
    stats=Counter();active=[];blocked=Counter()
    for job in jobs():
        out=jobpath(root,*job);r=state(out);stats[r["state"]]+=1
        if r["state"]=="RUNNING":
            p=out/"science/state.json"
            active.append({"job":list(job),"logical":(record(p) or {}).get("ledger")})
        if r["state"] in TERMINAL and r["reason"]:blocked[r["reason"]]+=1
    return dict(counts=dict(stats),active=active,terminal_reasons=dict(blocked),
                smoke=state(root/"smoke")["state"],authorized=(root/"authorization.json").is_file())

def status_set(out,status,reason=None,**details):
    row={"state":status,"reason":reason,"updated_unix":time.time(),**details}
    atomic(status_path(out),row)
    return row

def usage(out):
    totals=Counter(); known=[]; prices=[]; requests=0; failures=0; retries=0
    file=out/"gateway.jsonl"
    if file.is_file():
        for line in file.open():
            try:r=json.loads(line)
            except ValueError:break  # A crash may leave an unfinished last event.
            kind=r.get("event")
            if kind=="model_request":requests+=1
            if kind in ("gateway_error","gateway_receipt"):
                retries+=int(r["attempt"]>1)
            if kind=="gateway_error":failures+=1
            if kind=="gateway_receipt":
                totals.update({k:v for k,v in r["usage"].items() if type(v)==int})
                known.append(r["cached_input"]);prices.append((r["reported_cost"],r.get("currency")))
        priced=bool(prices) and len(prices)==requests and all(type(v) in (float,int) and currency==prices[0][1] and currency for v,currency in prices)
        return dict(requests=requests,failed_requests=failures,retries=retries,
                    observed_input_tokens=totals.get("input_tokens"),observed_output_tokens=totals.get("output_tokens"),
                    usage_complete=len(known)==requests and len(known)>0,
                    cached_input_tokens=sum(known) if known and len(known)==requests and None not in known else None,
                    cost=sum(v for v,_ in prices) if priced else None,currency=prices[0][1] if priced else None)
    file=out/"events.jsonl"
    if file.is_file():
        from materials_codex.baselines.made_react.report import native_usage
        with file.open() as events:
            try:tokens=native_usage(events)
            except (ValueError,KeyError,TypeError,AttributeError):tokens=None
        return {"last_reported_cumulative":tokens,"cost":None,"requests":None}
    return {}

def m7_totals(root):
    records=[state(root/"smoke")]+[state(jobpath(root,*j)) for j in jobs() if j[1]=="M7"]
    costs=[r["cost"] for r in records if "requests" in r.get("cost",{}) and r["cost"]["requests"]]
    total=lambda key:sum(c[key] for c in costs if c.get(key) is not None)
    prices=bool(costs) and all(c.get("cost") is not None and c["currency"]==costs[0]["currency"] for c in costs)
    return {"completed_or_failed_workflows_with_requests":len(costs),"requests":total("requests"),
            "failed_requests":total("failed_requests"),"retries":total("retries"),
            "observed_input_tokens":total("observed_input_tokens") if any(c["observed_input_tokens"] is not None for c in costs) else None,
            "observed_output_tokens":total("observed_output_tokens") if any(c["observed_output_tokens"] is not None for c in costs) else None,
            "all_request_usage_reported":all(c["usage_complete"] for c in costs) if costs else None,
            "cached_input_tokens":total("cached_input_tokens") if costs and all(c["cached_input_tokens"] is not None for c in costs) else None,
            "reported_cost":total("cost") if prices else None,"currency":costs[0]["currency"] if prices else None}

def historical_results():
    with (OLD/"method_results.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def publish(root):
    historical=historical_results()
    for b,methods in ORDER.items():
        rows=[]
        if b==16:
            rows.extend(dict(method=x["method"],seed=x["seed"],state="COMPLETED",reason=None,sunp=x["sunp16"],
                             nauc=x["nauc16"],source="original_v2") for x in historical)
        for m in methods:
            for seed in SEEDS:
                out=jobpath(root,b,m,seed)
                rec=state(out);score=rec.get("metrics",{}) if rec["state"]=="COMPLETED" else {}
                rows.append(dict(method=m,seed=seed,state=rec["state"],reason=rec["reason"],sunp=score.get("sunp"),
                                 nauc=score.get("nauc"),source="extension"))
        f=io.StringIO();writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        atomic(root/f"budget{b}"/"results.csv",f.getvalue(),raw=True)
        header=["# Budget "+str(b),"","| Method | Scored / 5 | Mean S.U.N.P. | Mean nAUC | States |","|---|---:|---:|---:|---|"]
        for m in dict.fromkeys(r["method"] for r in rows):
            subset=[r for r in rows if r["method"]==m];valid=[r for r in subset if r["sunp"] not in ("",None)]
            def mean(k):
                return f"{sum(float(r[k]) for r in valid)/len(valid):.4f}" if valid else "NA"
            counts=", ".join(f"{k} {v}" for k,v in Counter(r["state"] for r in subset).items())
            header.append(f"| {m} | {len(valid)}/5 | {mean('sunp')} | {mean('nauc')} | {counts} |")
        atomic(root/f"budget{b}"/"summary.md","\n".join(header)+"\n",raw=True)
    atomic(root/"progress.json",dict(counts=dict(Counter(state(jobpath(root,*j))["state"] for j in jobs())),
                                   m7_accounting_including_separate_smoke=m7_totals(root),updated_unix=time.time()))

def iterate(root,driver,on_change=publish):
    """Both production and CPU fixtures enter the same phase/skip/resume state machine."""
    circuit={}
    for b,m,seed in jobs():
        out=jobpath(root,b,m,seed)
        rec=state(out)
        if rec["state"] in TERMINAL:
            if m=="M7" and rec["reason"] in M7_CIRCUIT:circuit[m]=rec["reason"]
            continue
        try:
            if (out/"intent.json").exists() or rec["state"]=="RUNNING":
                driver.reconcile(out,b,m,seed)
            else:
                reason=circuit.get(m) or driver.gate(b,m,seed)
                if reason:
                    status_set(out,"SKIPPED",reason)
                else:
                    driver.dispatch(out,b,m,seed)
                    driver.reconcile(out,b,m,seed)
        except Integrity as exc:
            status_set(out,"FAILED",str(exc))
        except (Exception,) as exc:
            reserved = rec["state"] == "RUNNING" or state(out)["state"] == "RUNNING"
            status_set(out,"INCOMPLETE" if reserved else "FAILED",
                       AMBIGUOUS if reserved else "PRE_DISPATCH_ERROR",
                       error_type=type(exc).__name__)
        rec=state(out)
        if m=="M7" and rec["reason"] in M7_CIRCUIT:circuit[m]=rec["reason"]
        on_change(root)

def record_terminal(out,b,m,seed):
    exit_path = out/"work_exit.json"
    exit_rec = record(exit_path) or {}
    if exit_path.exists() and (type(exit_rec.get("clean_return")) is not bool or
            "reason" not in exit_rec or exit_rec["clean_return"] != (exit_rec["reason"] is None)):
        status_set(out,"INCOMPLETE",AMBIGUOUS,cause="INVALID_WORK_EXIT")
        return
    exit_reason=exit_rec.get("reason")
    if (out/"timeout.json").is_file():
        status_set(out,"INCOMPLETE","INCOMPLETE_NEEDS_RECONCILIATION",cause=(record(out/"timeout.json") or {}).get("reason","TIMEOUT_RECEIPT_UNREADABLE"),cost=usage(out))
        return
    if (out/"science/integrity_stop.json").exists():
        raise Integrity("SCIENTIFIC_INTEGRITY_STOP")
    home=out/"science"
    journal=home/"state.json"
    if journal.exists():
        ops=(record(journal) or {}).get("operations")
        if not isinstance(ops,list) or any(not isinstance(op,dict) or
                op.get("status") not in ("completed","failed") for op in ops):
            status_set(out,"INCOMPLETE",AMBIGUOUS,cause=exit_reason or "UNRESOLVED_OPERATION",cost=usage(out))
            return
    if exit_reason:
        if home.exists() and not journal.exists():
            status_set(out,"INCOMPLETE",AMBIGUOUS,cause=exit_reason,cost=usage(out))
        elif exit_reason == "BLOCKED_AUTH" and not journal.exists():
            status_set(out,"SKIPPED","BLOCKED_AUTH",cost=usage(out))
        else:
            status_set(out,"FAILED",exit_reason,cost=usage(out))
        return
    if not (home/"state.json").is_file():
        status_set(out,"INCOMPLETE","INCOMPLETE_NEEDS_RECONCILIATION",cost=usage(out));return
    try:
        metrics=finalize(home,b,m,seed)
    except Integrity as exc:
        if str(exc) != "LEDGER_INTEGRITY":
            raise
        status_set(out,"INCOMPLETE",AMBIGUOUS,cause="LEDGER_INTEGRITY",cost=usage(out))
        return
    except (OSError,KeyError,ValueError,TypeError,AttributeError) as exc:
        status_set(out,"INCOMPLETE",AMBIGUOUS,cause=str(exc) if str(exc)=="MISSING_PURCHASED_EVIDENCE" else type(exc).__name__,cost=usage(out));return
    # Native/M7 completion also requires a recorded method return, independent of physical seal.
    if (m in NATIVE and not native_returned(out,metrics)) or (m=="M7" and not exit_rec.get("clean_return")):
        status_set(out,"INCOMPLETE","INCOMPLETE_NEEDS_RECONCILIATION",verified_science=metrics,cost=usage(out));return
    if b==50 and m in ("M1","M2"):
        metrics["generation_index_sha256"]=generation_index(home)
    atomic(out/"verified.json",metrics)
    status_set(out,"COMPLETED",metrics={k:metrics[k] for k in ("sunp","nauc")},cost=usage(out),
               verified_sha256=sha(out/"verified.json"),recovered_from_sealed_journal=not bool(exit_rec))

def resource(root,uuid,cfg):
    t=cfg["timing"]
    for i in range(t["gpu_checks"]):
        try:
            def smi(query):
                return subprocess.check_output(["nvidia-smi","--id="+uuid,query,"--format=csv,noheader,nounits"],
                                               timeout=8,text=True,stderr=subprocess.DEVNULL).strip()
            row=smi("--query-gpu=uuid,memory.free,utilization.gpu").split(",")
            if (len(row)==3 and row[0].strip()==uuid and int(row[1])>=t["minimum_free_gpu_mib"] and int(row[2])<=30
                    and not smi("--query-compute-apps=pid") and shutil.disk_usage(root).free>=t["minimum_disk_gib"]*1024**3):
                return True
        except (OSError,subprocess.SubprocessError,ValueError):pass
        if i+1<t["gpu_checks"]:time.sleep(t["gpu_check_interval_seconds"])
    return False

class Live:
    def __init__(self,root,cfg,auth,lockfd,*,terminal_key=None):
        self.terminal_key=terminal_key
        self.root,self.cfg,self.auth,self.lockfd=root,cfg,auth,lockfd
        self.smoke_reason=None
        self.checked_assets={}
    def gate(self,b,m,seed):
        if m=="M8" and sha(ROOT/M8_SKILL_PATH)!=M8_SKILL_SHA:
            return "M8_SKILL_IDENTITY_MISMATCH"
        if m=="M7":
            from .worker import verified_smoke
            if self.smoke_reason:return self.smoke_reason
            if not verified_smoke(self.root):return "M7_SMOKE_UNVERIFIED"
            if not tunnel():return "BLOCKED_TUNNEL"
        if m in ("M4","M5","M8"):
            reason=codex_gate(self.root)
            if reason:return reason
        if b==50 and m.startswith("R-"):
            scoped="M1" if m=="R-MG" else "M2"
            if state(jobpath(self.root,b,scoped,seed))["state"]!="COMPLETED":return "MATCHED_SOURCE_UNAVAILABLE"
        reference_check()
        pre=read(OLD/"gpu_preflight.json")
        for name,expected in pre["checkpoint_hashes"].items():
            asset=Path(name)
            # Random controls consume recorded draws; generator weights are not dispatched.
            generator="mattergen" if "checkpoints/chemical_system" in name else "chemeleon" if (
                "MatTPUSciBERT" in name or "/weights/" in name and "chemeleon" in name) else None
            if generator and (m.startswith("R-") or (m=="M1" and generator!="mattergen") or (m=="M2" and generator!="chemeleon")):
                continue
            st=asset.stat()
            stamp=(b,name,st.st_ino,st.st_size,st.st_mtime_ns)
            if stamp not in self.checked_assets:
                self.checked_assets[stamp]=sha(asset)==expected
            if not self.checked_assets[stamp]:
                return "PHYSICAL_ASSET_IDENTITY"
        return None if resource(self.root,self.auth["gpu_uuid"],self.cfg) else "RESOURCE_UNAVAILABLE"
    def dispatch(self,out,b,m,seed,smoke=False):
        out.mkdir(exist_ok=True,parents=True)
        if (out/"intent.json").exists():raise RuntimeError("DUPLICATE_INTENT")
        tmp=out/"tmp";tmp.mkdir(exist_ok=True)
        intent=dict(budget=b,method=m,seed=seed,authorization=sha(self.root/("smoke_authorization.json" if smoke else "authorization.json")))
        atomic(out/"intent.json",intent)
        status_set(out,"RUNNING")
        env=codex_env()
        if m=="M7":
            env=m7_env(env,self.terminal_key)
        env.update(CUDA_VISIBLE_DEVICES="" if smoke else self.auth["gpu_uuid"],HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1",WANDB_MODE="disabled",TMPDIR=str(tmp),MPLCONFIGDIR=str(tmp),
                   DSPY_CACHEDIR=str(tmp/"dspy"),LITELLM_LOCAL_MODEL_COST_MAP="True",TOKENIZERS_PARALLELISM="false")
        argv=[str(PY),"-B",str(PACKAGE/"entry.py"),"_smoke" if smoke else "_worker",str(self.root),str(b),m,str(seed)]
        with (out/"worker.log").open("x") as log:
            p=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                               start_new_session=True,pass_fds=tuple(self.lockfd))
            atomic(out/"process.json",dict(pid=p.pid,argv=argv,start=time.time()))
            deadline=time.monotonic()+(180 if smoke else self.cfg["timing"]["trajectory_seconds"])
            try:
                while p.poll() is None:
                    try:tool_deadline=float((out/"active_tool.deadline").read_text())
                    except FileNotFoundError:tool_deadline=deadline
                    if time.monotonic()>=min(deadline,tool_deadline):
                        atomic(out/"timeout.json",{"reason":"TOOL_TIMEOUT" if tool_deadline<deadline else "TRAJECTORY_TIMEOUT"})
                        break
                    try:p.wait(timeout=1)
                    except subprocess.TimeoutExpired:pass
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            atomic(out/"process_exit.json",{"returncode":p.returncode,"end":time.time()})
    reconcile=staticmethod(record_terminal)

    def smoke(self):
        try:
            self._smoke()
        except Exception as exc:
            self.smoke_reason="M7_SMOKE_FAILED"
            status_set(self.root/"smoke","FAILED",self.smoke_reason,error_type=type(exc).__name__,cost=usage(self.root/"smoke"))

    def _smoke(self):
        from .worker import verified_smoke
        if verified_smoke(self.root):return
        out=self.root/"smoke"
        if not (out/"intent.json").exists():
            if not tunnel():
                self.smoke_reason="BLOCKED_TUNNEL"
                status_set(out,"SKIPPED",self.smoke_reason,requests=0)
                return
            try:self.dispatch(out,0,"M7",0,smoke=True)
            except (OSError,TimeoutError,subprocess.SubprocessError):pass
        if not verified_smoke(self.root):
            failed=read(out/"work_exit.json") if (out/"work_exit.json").exists() else {}
            self.smoke_reason=failed.get("reason") or "M7_SMOKE_FAILED"
            status_set(out,"FAILED",self.smoke_reason,cost=usage(out))
        else:
            status_set(out,"COMPLETED",cost=usage(out))

def owner_id(pid):
    try:return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
    except (OSError,IndexError):return None

@contextmanager
def exclusive(path,resuming=False):
    with path.open("a") as f:
        deadline=time.monotonic()+7230
        while True:
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                owner_file=path.parent/"host.json"
                owner=read(owner_file) if owner_file.is_file() else {}
                live_owner=bool(owner) and owner_id(owner["pid"])==owner["start_ticks"]
                if not resuming or live_owner or time.monotonic()>deadline:
                    raise SystemExit("Existing scheduler/worker owns the lease; no new dispatch.")
                time.sleep(3)
        yield f.fileno()

def validated_config(root):
    cfg=check_config(root)
    receipt=read(root/"config_identity.json")
    if not (receipt.get("six_cpu_tests_passed") is True
            and receipt.get("tested_config_sha256")==sha(root/"scheduler_config.json")
            and receipt.get("regression_log_sha256")==sha(root/"regression_tests.log")):
        raise SystemExit("Missing CPU validation for this Medium configuration.")
    return cfg


def smoke_only(root, fingerprint, *, terminal_key=None):
    from .worker import verified_smoke
    cfg=validated_config(root)
    if fingerprint != sha(root/"scheduler_config.json"):
        raise SystemExit("Explicit approval must bind this Medium smoke configuration.")
    with exclusive(root/"scheduler.lock") as lockfd:
        if verified_smoke(root):
            return 0
        if (root/"smoke/intent.json").exists():
            raise SystemExit("Smoke already reserved; inspect the existing receipts.")
        auth=approval(SMOKE,fingerprint)
        reason=private_preflight(terminal_key)
        if reason:
            status_set(root/"smoke","SKIPPED",reason,requests=0)
            return 1
        atomic(root/"smoke_authorization.json",auth)
        driver=Live(root,cfg,auth,(lockfd,),terminal_key=terminal_key)
        driver.smoke()
        return int(not verified_smoke(root))


def start(root,mode,approved_hash,gpu,release=False,*,terminal_key=None):
    cfg=validated_config(root)
    with exclusive(root/"scheduler.lock",resuming=mode=="resume") as lockfd:
        atomic(root/"host.json",{"pid":os.getpid(),"start_ticks":owner_id(os.getpid())})
        path=root/"authorization.json"; fingerprint=sha(root/"scheduler_config.json")
        if mode=="start":
            if approved_hash!=fingerprint or not re.fullmatch(r"GPU-[a-fA-F0-9-]{36}",gpu or ""):
                raise SystemExit("Explicit approval must bind this configuration and one GPU UUID.")
            if path.exists():raise SystemExit("Use resume for this allocation.")
            atomic(path,dict(approval(CAMPAIGN,fingerprint),gpu_uuid=gpu,time=time.time()))
        auth=read(path)
        if any(auth.get(k)!=v for k,v in approval(CAMPAIGN,fingerprint).items()):raise ValueError("AUTH_IDENTITY")
        with exclusive(GPU_LEASE_ROOT/(auth["gpu_uuid"]+".lock")) as gpu_fd:
            if release:
                for j in jobs():
                    out=jobpath(root,*j)
                    if state(out)["reason"] in {"RESOURCE_UNAVAILABLE","BLOCKED_TUNNEL","MATCHED_SOURCE_UNAVAILABLE","BLOCKED_AUTH","M7_SMOKE_UNVERIFIED"} and not (out/"intent.json").exists():
                        status_set(out,"PENDING","RELEASED_UNSTARTED")
            driver=Live(root,cfg,auth,(lockfd,gpu_fd),terminal_key=terminal_key)
            if any(j[1]=="M7" and state(jobpath(root,*j))["state"] not in TERMINAL for j in jobs()):
                driver.smoke_reason=private_preflight(terminal_key)
            iterate(root,driver)
            publish(root)

