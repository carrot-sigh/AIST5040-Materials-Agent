"""One admitted schedule. The host records the human's real approval separately."""
import argparse
import subprocess
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from pydantic import ValidationError
from workflow_bench.archive import ArchiveError
from workflow_bench.cli import compute_guard
from study import *
from acceptance import grade
from transport import Calls, IntegrityStop, allowed, now, CUTOFF

Q=BASE/"qualification"
def require(value,msg):
    if not value:
        raise IntegrityStop(msg)
def manifest_check():
    path=BASE/"candidate.json"
    manifest=load(path)
    for name,h in manifest["files"].items():
        require(sha(ROOT/name)==h,"candidate_changed:"+name)
    require(manifest["model"]==MODEL.model_dump() and manifest["deadline_hkt"]==CUTOFF.isoformat(),"identity_drift")
    require(load(BASE/"protection-after-prep.json")["unchanged"],"historical_mutation")
    return sha(path)

def authorization():
    identity=manifest_check()
    proof=BASE/"human_confirmation.json"
    require(proof.is_file(),"actual_six_case_human_confirmation_required")
    h=load(proof)
    require(h["candidate_sha256"]==identity and h["cases"]==[x[0] for x in DESIGN] and
            h["decision"]=="approve" and h["source"]=="project_owner_message" and h["verbatim"].strip(),
            "human_confirmation_not_bound_to_candidate")
    require(allowed(),"deadline_reached")
    return {"protocol":"feedback_supplement_v1","candidate_sha256":identity,
            "human_confirmation_sha256":sha(proof),"frozen_at_hkt":now().isoformat()}

def classify(error):
    if error is None:
        return None
    return "infrastructure" if error=="cutoff_not_started" or codex_cli.decision_infrastructure_error(error) else "method"
def absent(method,reason):
    return {"condition":method,"status":reason,"logical_execute":False,"scorable":False,
            "strict":None,"scientific":None,"contract":None,"logical_calls":[]}

def failure(method,error,kind,executed):
    result=absent(method,error)
    result.update(status=kind+"_failure",error=error,logical_execute=executed,scorable=kind=="method",
                  strict=False if kind=="method" else None,contract=False if kind=="method" else None)
    return result

def shared_failed(initial_error):
    return [failure("F",initial_error,classify(initial_error),False),
            absent("B","comparison_not_formed"),absent("R","comparison_not_formed")]

def run_case(a,row,folder,calls):
    mid,tid,family=row[:3]
    with compute_guard(folder):
        pub,scenario,sources=material(a,row)
    require(pub==load(Q/mid/"public.json") and sources==load(Q/mid/"sources.json"),"source_drift")
    target=sources["target"]["physical_identity"]["original_cif_sha256"]
    shared_id=tid+"_initial"
    reference={}
    rows=[]
    initial=raw=None
    for arm in ("F","B","R","Rules"):
        if arm in ("B","R") and not reference.get("eligible"):
            rows.append(absent(arm,"comparison_not_formed"))
            continue
        if arm!="Rules" and not allowed():
            rows.append(absent(arm,"cutoff_not_started"))
            continue
        if arm=="Rules" and not allowed():
            rows.append(absent(arm,"cutoff_not_started"))
            continue
        ex=open_session(a,pub,scenario,folder/arm)
        import time
        ex.deadline=time.monotonic()+MODEL.task_timeout_seconds
        t0=public_input(ex)
        if arm=="F":
            initial,error,raw=calls.decide(shared_id,t0,deadline=ex.deadline)
            if error:
                entry=shared_failed(error)[0]
                entry["logical_calls"]=[shared_id] if error!="cutoff_not_started" else []
                if entry["logical_calls"]:
                    ex.session.charge(outer_decisions=1)
                entry["ledger"]=ex.session.budget.model_dump()
                save(ex.session.root/"account.json",entry)
                rows.append(entry)
                continue
            require(initial is not None and raw is not None,"missing_shared_plan")
            reference["t0"]=digest(t0)
        elif arm in ("B","R"):
            require(reference["t0"]==digest(t0),"t0_science_drift")
        used=[] if arm=="Rules" else [shared_id]
        if used:
            ex.session.charge(outer_decisions=1)
        packet=None
        extra_error=None
        revision=None
        def checkpoint(engine,step_id,receipt,successor):
            nonlocal packet,extra_error,revision
            packet=step_id
            prefix=projected(receipt,engine)
            core=digest(prefix)
            local={"operation_id":receipt.operation_id,"packet_step":step_id,"scientific_sha256":core,
                   "initial_plan_raw_sha256":sha256(raw.encode()).hexdigest() if arm!="Rules" else None,
                   "execution":engine.session.execution_id,"ledger":engine.session.budget.model_dump(),
                   "archive_evidence_refs":receipt.evidence_refs,"successor":successor}
            save(ex.session.root/"checkpoint.json",local)
            if arm=="Rules":
                return rule_suffix(engine.session.observation(),step_id,receipt.data)
            if arm=="F":
                reference.update(prefix=core,eligible=successor!="$stop",step=step_id,successor=successor)
                return None
            require(core==reference["prefix"] and step_id==reference["step"] and successor==reference["successor"],
                    "branch_scientific_prefix_drift")
            b=extra_input(t0,initial,raw,ex,step_id,receipt,False)
            r=extra_input(t0,initial,raw,ex,step_id,receipt,True)
            require(r.pop("new_archive_receipt")==receipt.model_dump(mode="json") and r==b,"extra_science_leak")
            if "blinded_input" in reference:
                require(reference["blinded_input"]==digest(b),"B_R_control_differs")
            reference["blinded_input"]=digest(b)
            bundle=extra_input(t0,initial,raw,ex,step_id,receipt,arm=="R")
            cid=tid+"_"+arm
            revised,extra_error,_=calls.decide(cid,bundle,deadline=ex.deadline)
            if extra_error!="cutoff_not_started":
                used.append(cid)
                ex.session.charge(outer_decisions=1)
            if extra_error:
                raise CheckFailure(extra_error)
            revision="retain" if revised==initial else "replace"
            save(ex.session.root/"choice.json",{"choice":revision,"control_sha256":digest(b),
                 "receipt_disclosed":arm=="R","shared_initial_call_id":shared_id})
            if revision=="retain":
                return None
            if revised.revision!=2:
                raise CheckFailure("invalid_suffix_revision")
            return revised
        plan=rule_prefix(tid) if arm=="Rules" else initial
        save(ex.session.root/"initial_plan.json",plan.model_dump(mode="json"))
        try:
            # Guard the actual scientific tools. The model transport, inside the
            # checkpoint callback after invoke returns, retains its frozen network configuration.
            def guarded(tool):
                def call(args):
                    with compute_guard(ex.session.root):
                        return tool(args)
                return call
            with ExitStack() as stack:
                for name in ("inspect_context","build_report"):
                    stack.enter_context(patch.object(ex.session,name,guarded(getattr(ex.session,name))))
                ending=execute(ex,plan,checkpoint)
            result=grade(ex,family,target,packet,ending)
            save(ex.session.root/"supplement_grade.json",result)
            result={**result,"status":"submitted" if result["submitted"] else "method_no_report","scorable":True,
                    "condition":arm,"ending":ending,"logical_execute":True}
            if not result["submitted"]:
                result["scientific"]=None
        except (CheckFailure,ValidationError,ArchiveError) as err:
            error=extra_error or (err.code if isinstance(err,ArchiveError) else str(err))
            if isinstance(err,ArchiveError) and err.status in ("integrity_error","replay_unavailable","identity_unverifiable"):
                raise IntegrityStop("archive_or_protocol_invalid:"+error) from err
            result=failure(arm,error,classify(error),True)
        if arm in ("B","R") and not packet:
            raise IntegrityStop("shared_prefix_unreachable_on_clone")
        result.update(logical_calls=used,revision=revision,reached_checkpoint=bool(packet),
                      ledger=ex.session.budget.model_dump(),report_exists=ex.session.report is not None)
        save(ex.session.root/"account.json",result)
        rows.append(result)
    return [{**r,"case":mid,"public_id":tid,"shared_initial_call_id":shared_id if r["condition"]!="Rules" else None}
            for r in rows]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check-ready",action="store_true")
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    if args.check_ready and not args.execute:
        print("candidate",manifest_check(),"human confirmation file present",(BASE/"human_confirmation.json").is_file())
        return
    require(args.execute and not args.check_ready,"explicit_mode_required")
    freeze=authorization()
    folder=BASE/"experiment"
    folder.mkdir()  # refuse overwrite, never repeat an attempted call
    save(folder/"freeze_receipt.json",freeze)
    rows=[]
    error=None
    try:
        version=subprocess.check_output([codex_cli.CODEX,"--version"],text=True,timeout=10,
                                        env={"PATH":codex_cli.SYSTEM_PATH}).strip()
        require(version=="codex-cli 0.172.0","unexpected_cli_version:"+version)
        calls=Calls(folder/"calls",version)
        with compute_guard(folder):
            a=Archive()
        try:
            for row in DESIGN:
                if not allowed():
                    break
                slot=folder/row[0]
                slot.mkdir()
                rows.extend(run_case(a,row,slot,calls))
                save(folder/"results.json",rows)
        finally:
            a.close()
    except Exception as exc:
        error=str(exc)
        raise
    finally:
        # Recover already finished rows if a later branch failed an integrity gate.
        for mid,tid,*_ in DESIGN:
            for arm in ("F","B","R","Rules"):
                if not any(r["case"]==mid and r["condition"]==arm for r in rows):
                    leaf=folder/mid/arm
                    if (leaf/"account.json").exists():
                        item=load(leaf/"account.json")
                    else:
                        item=absent(arm,"interrupted" if leaf.exists() else "not_started")
                    rows.append({**item,"case":mid,"public_id":tid,
                        "shared_initial_call_id":tid+"_initial" if arm!="Rules" else None})
        save(folder/"results.json",rows)
        save(folder/"completion.json",{"stopped_at_hkt":now().isoformat(),"integrity_or_host_error":error,
              "do_not_retry":True,"cases":len(DESIGN),"model_attempts":len(load(folder/"calls/ledger.json"))
              if (folder/"calls/ledger.json").exists() else 0})
        from analysis import summarize
        summarize(folder)
        from workflow_bench.cli import protected
        snapshot=protected(exclude_results={BASE.name})
        prior=load(BASE/"protection-before.json")
        after={"count":len(snapshot),"digest":digest(snapshot)}
        after["unchanged"]=after["count"]==prior["count"] and after["digest"]==prior["digest"]
        save(folder/"protected_after.json",after)
        require(after["unchanged"],"post_execution_protected_inputs_changed")
if __name__=="__main__":
    main()

