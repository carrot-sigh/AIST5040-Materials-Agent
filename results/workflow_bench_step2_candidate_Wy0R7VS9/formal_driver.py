"""Thin serial dispatcher for a reviewed, separately frozen twelve-task candidate."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

from materials_agent.search.journal import save
from workflow_bench import cli,codex_cli
from workflow_bench.archive import ROOT,Archive,ArchiveError,load
from workflow_bench.contracts import GradeResult,TaskAcceptanceRules
from workflow_bench.tools import publish_accepted_report

HERE=Path(__file__).resolve().parent
FINAL=HERE/"validated"


def checksum(path):
    with path.open("rb") as stream:
        digest=sha256()
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def gate(condition, reason):
    if not condition:
        raise SystemExit(f"NOT STARTED: {reason}")


def verify_candidate():
    candidate=load(HERE/"freeze_candidate_v10.json")
    gate(candidate["contract_id"]=="report-bindings-v10","candidate contract identity changed")
    gate(Path(cli.__file__).is_relative_to(HERE/"candidate"),"versioned package not imported")
    for name,value in candidate["code_version"].items():
        gate(checksum(ROOT/name)==value,f"candidate code changed: {name}")
    catalog=HERE/"review_catalog.json"
    gate(checksum(catalog)==candidate["review_catalog_sha256"],"review catalog identity changed")
    catalog_data=load(catalog)
    gate(catalog_data["sealed_raw_assets"]==candidate["sealed_raw_assets"],"raw asset catalog binding changed")
    for row in (*catalog_data["ordered_files"],*catalog_data["sealed_raw_assets"]):
        path=ROOT/row["file"]
        gate(path.stat().st_size==row["bytes"] and checksum(path)==row["sha256"],f"review source changed: {row['file']}")
    expected=[[m,f"{g}{n}"] for m in ("rules","one-shot","agent") for g in "ABC" for n in range(1,5)]
    gate(candidate["scheduled_order"]==expected,"the 36 execution slots changed")
    bindings=load(FINAL/"host_registration.json")
    gate(set(bindings)=={t for _,t in expected},"host registration changed")
    for task in sorted(bindings):
        rule=TaskAcceptanceRules.model_validate(load(FINAL/"private"/f"{task}.json"))
        gate(rule.task_id==load(FINAL/"public"/f"{task}.json")["task_id"]==task,
             f"public and private task identities differ: {task}")
    return candidate,bindings


def check_gate(candidate, receipt_path):
    gate(receipt_path is not None,"complete independent receipt and freeze are absent")
    receipt=load(receipt_path.resolve())
    gate(receipt["candidate_sha256"]==checksum(HERE/"freeze_candidate_v10.json"),"freeze identity does not name this candidate")
    gate(receipt["frozen_before_formal_scores"] and receipt["version"]=="formal-freeze-v10","freeze protocol mismatch")
    reviews=receipt["independent_automated_reviews"]
    gate(len(reviews)==2 and len({r["context_id"] for r in reviews})==2,"two independent reviews are required")
    gate({r["role"] for r in reviews}=={"solvability_and_fairness","evidence_and_isolation"},"incorrect review roles")
    for review in reviews:
        path=ROOT/review["receipt_path"]
        gate(path.is_relative_to(HERE) and path.resolve()==path,"review receipt escapes the candidate directory")
        gate(checksum(path)==review["receipt_sha256"],"review receipt identity changed")
        item=load(path)
        gate(item["complete_delivery_acknowledged"] and item["passed"] and not item["blockers"] and not item["necessary_missing"],"review not complete and passing")
        gate(item["catalog_sha256"]==candidate["review_catalog_sha256"],"review did not use the complete frozen catalog")
        gate(item["context_id"]==review["context_id"],"review context identity mismatch")
        gate(item["role"]==review["role"],"actual review role does not match the freeze envelope")
        gate(item["candidate_sha256"]==receipt["candidate_sha256"],"review candidate identity mismatch")
    return receipt


def bind(archive,folder,task,registration):
    archived="observations" in registration
    seed=(registration["observations"][0]["seed"] if registration["observations"] else 77003) if archived else registration["seed"]
    fault=registration.get("identity_fault",False)
    with patch.object(cli,"TASKS",FINAL),patch.object(cli,"SCENARIOS",{task:(seed,fault)}):
        public,scenario=cli.scenarios(archive,folder,task)
    if archived:
        scenario["archive_selection"]=registration
    elif registration["checkpoint_request"] is not None:
        scenario["checkpoint_request"]=registration["checkpoint_request"]
    rules=TaskAcceptanceRules.model_validate(load(FINAL/"private"/f"{task}.json"))
    return public,scenario,rules


def dry_registration(candidate,bindings):
    root=HERE/"formal_driver_dry"
    root.mkdir()
    archive=Archive()
    rows=[]
    try:
        for task in sorted(bindings):
            folder=root/task
            folder.mkdir()
            public,scenario,rules=bind(archive,folder,task,bindings[task])
            assert public["task_id"]==rules.task_id
            rows.append({"task":task,"registered_resources":len(scenario["resources"]),
                         "retrospective":"archive_selection" in scenario,
                         "checkpoint":"checkpoint_request" in scenario})
    finally:
        archive.close()
    assert len(rows)==12
    save(root/"receipt.json",{"task_bindings":rows,"slots":len(candidate["scheduled_order"]),
                              "model_calls":0,"plans_executed":0,"formal_scores":0})


def run_slot(archive, config, version, method, task, folder, binding, deadline):
    public,scenario,rules=bind(archive,folder,task,binding)
    if method=="rules":
        try:
            with cli.compute_guard(folder):
                result,_=cli.execute_case(archive,public,scenario,folder/"execution",method,rules,deadline=deadline,publish=False)
        except ValueError as exc:
            if str(exc) not in ("unsupported_request_wording","archive_assessment_not_supported"):
                raise
            return {"task":task,"method":method,"sar":0,"outer_decisions":0,
                    "status":"finished_method_error","error":str(exc)}
        return {"task":task,"method":method,"outer_decisions":0,**classified(result.sar,None,result.environment_valid)}
    row=codex_cli.execute_case(archive,task,method,folder,version,config,task_scenario=(public,scenario),
                               private_rules=rules,deadline=deadline,publish=False)
    row.update(classified(row["sar"],row["error"],row["environment_valid"]))
    return row


def classified(sar, error, environment_valid):
    if not environment_valid or codex_cli.decision_infrastructure_error(error):
        return {"sar":None,"status":"infrastructure_missing","error":error or "archive_environment_invalid"}
    return {"sar":sar,"status":"finished","error":error}


def stops_model_schedule(error):
    return error=="sandbox_canary_unproven" or (error or "").startswith(("process_launch_error:","cli_preflight:"))


def complete_slot(row, case, deadline):
    accepted=None
    if row["status"]=="finished" and row["sar"]==1:
        accepted=GradeResult.model_validate(load(case/"grade.json"))
    if time.monotonic()>=deadline and row["status"]!="infrastructure_missing":
        row.update(classified(row["sar"],"task_timeout",True))
    if accepted is not None and row["status"]=="finished":
        publish_accepted_report(case,accepted)


def run(candidate,bindings,receipt):
    config=codex_cli.Config.model_validate(candidate["model_settings"])
    assert config.model=="gpt-6.2-sol" and config.reasoning_effort=="medium"
    root=HERE/"formal_results"
    root.mkdir()
    save(root/"freeze.json",receipt)
    rows=[]
    blocker=None
    exceptions=(ArchiveError,OSError,ValueError,RuntimeError,KeyError,TypeError,subprocess.SubprocessError)
    archive=None
    try:
        t0=time.monotonic()
        with cli.compute_guard(root):
            archive=Archive()
            _=archive.novelty
        save(root/"shared_archive_preparation.json",{"seconds":time.monotonic()-t0,
             "novelty_corpus_preloaded_before_all_slots":True,"slot_reference_and_novelty_memos_cleared":True})
    except exceptions as exc:
        if archive is not None:
            archive.close()
        reason=exc.code if isinstance(exc,ArchiveError) else f"archive_startup:{type(exc).__name__}"
        rows=[{"method":m,"task":t,"status":"infrastructure_missing","error":reason,"outer_decisions":0,"sar":None}
              for m,t in candidate["scheduled_order"]]
        save(root/"status.json",rows)
        return
    try:
        try:
            version=subprocess.check_output([codex_cli.CODEX,"--version"],cwd="/",timeout=10,text=True,
                                            env={"PATH":codex_cli.SYSTEM_PATH}).strip()
        except exceptions as exc:
            blocker=f"cli_startup:{type(exc).__name__}"
            version=None
        for method,task in candidate["scheduled_order"]:
            if blocker and method!="rules":
                rows.append({"method":method,"task":task,"status":"not_started","reason":blocker,"sar":None})
                save(root/"status.json",rows)
                continue
            folder=root/f"{method}-{task}"
            actual_case=folder/("execution" if method=="rules" else f"{method}-{task}")
            archive.reference.cache_clear()
            archive.novel.cache_clear()
            start=time.monotonic()
            try:
                folder.mkdir()
                deadline=start+config.task_timeout_seconds
                row=run_slot(archive,config,version,method,task,folder,bindings[task],deadline)
                complete_slot(row,actual_case,deadline)
            except exceptions as exc:
                preflight_errors={"unexpected_system_helper","unsupported_user_config_for_shared_sandbox"}
                if isinstance(exc,ArchiveError):
                    reason=exc.code
                elif method!="rules" and isinstance(exc,RuntimeError) and str(exc) in preflight_errors:
                    reason="cli_preflight:"+str(exc)
                else:
                    reason=f"host_slot_error:{type(exc).__name__}"
                decisions=0
                for entry in sorted(actual_case.glob("decision-*/decision.json")):
                    try:
                        decisions+=load(entry).get("outer_decisions",0)
                    except exceptions:
                        pass
                row={"method":method,"task":task,"status":"infrastructure_missing",
                     "error":reason,"sar":None,"outer_decisions":decisions}
            error=row.get("error")
            if row["status"]=="infrastructure_missing" and stops_model_schedule(error):
                blocker=error
            row["elapsed_seconds"]=time.monotonic()-start
            rows.append(row)
            assert sum(r.get("outer_decisions",0) for r in rows)<=48
            save(root/"status.json",rows)
    finally:
        archive.close()


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-inputs",action="store_true")
    mode.add_argument("--run",action="store_true")
    parser.add_argument("--freeze-receipt",type=Path)
    args=parser.parse_args()
    gate((HERE/"freeze_candidate_v10.json").is_file(),"review-fix version has no approved launch manifest")
    candidate,bindings=verify_candidate()
    if args.check_inputs:
        dry_registration(candidate,bindings)
    else:
        run(candidate,bindings,check_gate(candidate,args.freeze_receipt))


if __name__=="__main__":
    main()
