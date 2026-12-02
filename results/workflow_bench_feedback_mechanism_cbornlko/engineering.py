"""Offline controls at the real dispatcher and a single neutral, no-model file-isolation fixture."""
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
from workflow_bench import codex_cli
from workflow_bench.contracts import ContextView, ObservationBundle
from workflow_bench.archive import ArchiveError
from study import *
from prepare import fixture
from transport import verify_visible, IntegrityStop
from run import run_case, shared_failed
from analysis import summarize

class ScriptedInput:
    """Fixed deterministic plan fixtures. No CLI or simulated physical measurements."""
    def __init__(self,response):
        self.response=response
        self.inputs={}
        self.plans={}
    def decide(self,name,bundle,**ignored):
        assert name not in self.inputs
        self.inputs[name]=bundle
        if name.endswith("_initial"):
            if self.response=="invalid":
                return None,"invalid_public_plan",None
            obs=bundle["task"]
            target=obs["text"].split("SHA-256 ")[1][:64]
            p=fixture(obs,"identity",target)
            # Exercise a normal original on_status recovery before the packet. Use a legal
            # request with missing coverage handle where the status is independent of T1.
            before=step("precheck","inspect_context",{"kind":L("resource_metadata"),"resource_ref":L("resource_absent")})
            before["on_status"]={"invalid_request":"packet"}
            p=Plan(task_id=p.task_id,revision=1,entry_step="precheck",steps=[before,*p.steps])
            self.plans["initial"]=p
        elif name.endswith("_B"):
            p=self.plans["initial"]
        else:
            d=bundle["new_archive_receipt"]["data"]
            pub=bundle["task"]
            obs=ObservationBundle(task_id=pub["task_id"],task_text=pub["text"],resources=[],protocol_ref="resource_unused",
                         budget=bundle["new_archive_receipt"]["budget_receipt"],archive_review=True)
            p=rule_suffix(obs,bundle["checkpoint_control"]["packet_step"],ContextView.model_validate(d))
        return p,None,plan_bytes(p)

def main():
    place=BASE/sys.argv[1]
    place.mkdir()
    checks=[]
    def check(key,v):
        assert v,key
        checks.append(key)
    a=Archive()
    row=DESIGN[1]
    for mode in ("invalid","keep_and_replace"):
        f=place/mode
        f.mkdir()
        calls=ScriptedInput(mode)
        data=run_case(a,row,f,calls)
        idx={r["condition"]:r for r in data}
        check(mode+"_rules_real_receipt",idx["Rules"]["strict"] is True)
        if mode=="invalid":
            check("invalid_shared_plan_one_attempt",len(calls.inputs)==1 and idx["F"]["error"]=="invalid_public_plan")
            check("invalid_plan_no_fake_pair",all(idx[k]["strict"] is None and not idx[k]["logical_execute"] for k in ("B","R")))
        else:
            check("fixture_F_preserved",idx["F"]["status"]=="submitted" and not idx["F"]["strict"])
            check("blind_keep_same_result",idx["B"]["revision"]=="retain" and idx["B"]["strict"]==idx["F"]["strict"])
            check("receipt_replacement_accepts",idx["R"]["strict"] is True and idx["R"]["revision"]=="replace")
            check("three_distinct_fixture_requests",len(calls.inputs)==3)
            b,r=calls.inputs[row[1]+"_B"],calls.inputs[row[1]+"_R"]
            check("exact_actual_dispatch_input_difference",{k:v for k,v in r.items() if k!="new_archive_receipt"}==b)
            check("no_private_or_filename_channel",set(b["task"])=={"task_id","text"} and row[0] not in b["task"]["text"]
                and all(key not in b for key in ("new_archive_receipt","grade","gold","public_outputs","execution_error","archive_view")))
            for arm in ("F","B","R"):
                events=[json.loads(l) for l in (f/arm/"trace.jsonl").read_text().splitlines()]
                done=[e for e in events if e["event"]=="complete"]
                check("prewritten_status_edge_"+arm,[(e["step_id"],e["status"]) for e in done][:3]==
                       [("register","ok"),("precheck","invalid_request"),("packet","ok")])
                check("one_packet_charge_"+arm,sum(e["step_id"]=="packet" for e in done)==1 and
                      all(idx[arm]["ledger"][k]==0 for k in ("generation","single_point","chgnet","mattersim")))
            # Test private aggregation (fixed folders are not written to the formal run location).
            from analysis import attribution
            details=attribution(f,idx["F"],idx["R"])
            check("attribution_uses_actual_report_and_receipt","1_scientific_fact_or_evidence_correction" in details["classifications"])
    a.close()
    if "--reuse-isolation" not in sys.argv:
        with tempfile.TemporaryDirectory(prefix="workflow-bench-model-") as tmp:
            visible=Path(tmp)/"visible"
            check("shared_real_no_model_canary",codex_cli.probe(place/"native_isolation",visible,MODEL))
            schema=visible/"schema.json"
            save(schema,codex_cli.PlanEnvelope.model_json_schema())
            argv,env=codex_cli.invocation(visible,MODEL,schema=schema)
            inspect=verify_visible(visible,b'{"control": 1}',{"control":1})
            save(place/"visible_fixture.json",{"files_at_exec":inspect,"sandbox_cwd":str(visible),
                "argv":argv,"system_path":env["PATH"],"model_executed":False})
            (visible/"unexpected.txt").write_text("nonsensitive fixture")
            try:
                verify_visible(visible,b'{"control": 1}',{"control":1})
            except IntegrityStop as exc:
                check("unexpected_readable_file_rejected",str(exc)=="unexpected_visible_workspace")
            else:
                raise AssertionError("extra file was accepted")
    save(place/"checks.json",{"checks":checks,"model_calls":0,"physics_calls":0,
                             "fixture_only":True,"reused_native_attestation":"--reuse-isolation" in sys.argv})
if __name__=="__main__":
    main()

