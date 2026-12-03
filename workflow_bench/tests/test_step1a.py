"""Real archives and mutations of real host outputs. No fake physics fixtures."""
from copy import deepcopy
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from workflow_bench import contracts as c
from workflow_bench.archive import Archive,ArchiveError,ROOT,load
from workflow_bench.cli import TASKS
from workflow_bench.executor import Executor
from workflow_bench.grading import grade,measurement_reason,threshold_verdict
from workflow_bench.rules import RuleBackend,literal,ref
from workflow_bench.tools import Session

OUTPUT=ROOT/"results/workflow_bench_step1a/dev01"
VERIFIED=Path(os.environ.get("WB_VERIFIED",OUTPUT/"release"))
REASONS={
    "wrong_cif":"candidate_occurrence_or_cif_mismatch",
    "wrong_scope":"unsupported_claim_scope",
    "wrong_stage":"measurement_stage_mismatch",
    "unknown_as_fail":"measurement_value_or_availability_mismatch",
    "incorrect_ref":"measurement_source_mismatch",
    "cached_free":"logical_budget_mismatch",
    "matter_claim":"independent_final_evidence_required",
    "false_discovery":"discovery_count_mismatch",
    "reject_all":"incorrect_disposition",
    "mixed_reference":"backend_reference_or_protocol_mismatch",
    "bad_hash":"source_integrity_error",
    "fault_missing":"fault_provenance_missing",
    "backward_time":"oracle_before_seal",
    "search_after_seal":"search_after_seal",
}

def baseline(task="A0"):
    path=VERIFIED/f"{task}-rules-1"
    return (c.TaskAcceptanceRules.model_validate(load(TASKS/"private"/f"{task}.json")),
            c.ExecutionTrace.model_validate(load(path/"trace.json")),
            c.ScientificReport.model_validate(load(path/"report.json")),load(path/"evidence.json"))


def check_rejected(result,reason):
    assert not result.scientific_accepted
    assert reason in {r.reason_code for r in result.checks if not r.passed}


@pytest.mark.parametrize("task",["A0","B0","C0"])
def test_real_gold_and_rules_twice(task):
    results=load(VERIFIED/"dev_results.json")["results"]
    assert len([r for r in results if r["task"]==task and r["sar"]==r["repeat_sar"]==1 and r["equal"]])==2
    assert grade(*baseline(task), execution_root=VERIFIED/f"{task}-rules-1").sar==1


@pytest.mark.parametrize("case",list(REASONS))
def test_grade_single_mutations(case):
    private,trace,report,evidence=baseline("B0" if case=="fault_missing" else "A0")
    changes={}
    f=report.candidate_findings[0]
    m=f.measurements[0]
    claim=report.claims[-1]
    if case=="wrong_cif":
        new=f.model_copy(update={"original_cif_sha256":report.candidate_findings[1].original_cif_sha256})
        changes["candidate_findings"]=[new,*report.candidate_findings[1:]]
    elif case in ("wrong_stage","unknown_as_fail","incorrect_ref"):
        field={"wrong_stage":{"stage":"single_point"},
               "unknown_as_fail":{"value":None,"availability":"not_evaluated","reason_code":"not_evaluated"},
               "incorrect_ref":{"evidence_ref":report.candidate_findings[1].evidence_refs[0]}}[case]
        new=f.model_copy(update={"measurements":[m.model_copy(update=field),*f.measurements[1:]]})
        changes["candidate_findings"]=[new,*report.candidate_findings[1:]]
    elif case in ("wrong_scope","matter_claim","false_discovery"):
        field={"wrong_scope":{"claim_scope":"dft_validation"},
               "matter_claim":{"evidence_refs":[m.evidence_ref]},
               "false_discovery":{"value":claim.value+1}}[case]
        changes["claims"]=[*report.claims[:-1],claim.model_copy(update=field)]
    elif case=="cached_free":
        trace=trace.model_copy(update={"budget":trace.budget.model_copy(update={"mattersim":0})})
    elif case=="reject_all":
        changes["disposition"]="unsupported"
    elif case in ("mixed_reference","bad_hash"):
        item=evidence["sources"][f.occurrence_id]
        if case=="mixed_reference":
            item["value"]["identity"]["physical_identity"]["reference_sha256"]="0"*64
        else:
            item["sources"][0]["file_sha256"]="0"*64
    elif case=="fault_missing":
        evidence["faults"]=[]
    else:
        operations=list(trace.operations)
        target=next(i for i,o in enumerate(operations) if o.tool==(
                    "evaluate_final" if case=="backward_time" else "advance_search"))
        op=operations.pop(target)
        operations.insert(0 if case=="backward_time" else len(operations),op)
        trace=trace.model_copy(update={"operations":operations})
    check_rejected(grade(private,trace,report.model_copy(update=changes),evidence),REASONS[case])


def test_experimental_scope_rejected():
    priv,trace,report,evidence=baseline()
    altered=report.claims[-1].model_copy(update={"claim_scope":"experimental_validation"})
    check_rejected(grade(priv,trace,report.model_copy(update={"claims":[altered]}),evidence),"unsupported_claim_scope")


def test_real_eos_missing_remains_null_and_unknown():
    archive=Archive()
    rd,key,folder,_=archive.search_record(77001,1,"linucb")
    raw,occ,_=archive.physical_rows(77001,1,"mattersim",rd,key,folder,"linucb")[2]
    assert raw["eos"]["bulk_modulus_gpa"] is None and raw["eos"]["status"]=="fit_failed"
    historical=load(archive.folder(77001,"linucb")/"final/linucb/round-1.json")[2]
    assert raw["components"]["bulk_modulus"] is None
    assert historical["registry"]["discovery_credit"]["operational"] is False
    assert occ.slot==3
    truth={"stability":"fail","stiffness":"unknown","novelty":"pass","uniqueness":"pass","discovery_credited":False,
           "measurements":[c.Measurement(name="eos_bulk_modulus",unit="GPa",backend="mattersim",stage="eos",
              value=raw["eos"]["bulk_modulus_gpa"],availability="computation_failed",reason_code=raw["eos"]["status"],
              physical_input_sha256=occ.physical_identity.original_cif_sha256,evidence_ref="evidence_real").model_dump()]}
    assert measurement_reason(truth,truth) is None
    bad=deepcopy(truth)
    bad["measurements"][0]["value"]=0
    assert measurement_reason(bad,truth)=="missing_measurement_imputed"
    assert measurement_reason({**truth,"stiffness":"pass"},truth)=="unknown_declared_decisive"


@pytest.mark.parametrize("name,stage,unit,value",[
    ("signed_local_hull","relaxed","eV/atom",.10),("eos_bulk_modulus","eos","GPa",200.)])
def test_strict_boundary(name,stage,unit,value):
    m=c.Measurement(name=name,stage=stage,unit=unit,value=value,backend="chgnet",availability="observed",
                    physical_input_sha256="a"*64,evidence_ref="evidence_a")
    assert threshold_verdict(m)=="fail"


@pytest.mark.parametrize("number",[True,"200",float("nan"),float("inf")])
def test_numbers_are_strict(number):
    with pytest.raises(ValidationError) as error:
        c.Requirement(name="eos_bulk_modulus",comparator=">",value=number,unit="GPa")
    assert any(e["type"] in ("float_type","finite_number") for e in error.value.errors())


def plan_for(session,nodes,revision=1):
    return c.Plan(task_id=session.task["task_id"],revision=revision,entry_step=nodes[0]["id"],steps=nodes)

def node(id,tool,args,on_status=None):
    return dict(id=id,tool=tool,args=args,on_status=on_status or {},otherwise="$yield")


@pytest.fixture
def session(tmp_path):
    a=Archive()
    # Scope output and source references inside the allowed test result directory.
    task,scenario=(
        {"task_id":"A0","text":load(TASKS/"public/A0.json")["text"]},
        {"resources":[{**a.descriptor(77001),"sources":[]}]})
    s=Session(a,task,scenario,tmp_path/"case","exec_test")
    yield s
    a.close()


def test_prepare_revision_and_idempotence(session):
    e=Executor(session)
    steps=RuleBackend().decide(session.observation()).model_dump(mode="json",exclude_none=True)["steps"]
    p=steps[1]
    p["on_status"]={}
    e.execute(plan_for(session,[p]))
    receipt=next(iter(e.transport.values()))[1]
    assert e.invoke(e.used[p["id"]],receipt.operation_id)==receipt
    assert session.budget.tool_calls==1
    follow=node("reference_prepare","advance_search",{"run_ref":ref("prepare1","run_ref"),
                "expected_round":literal(2)})
    e.execute(plan_for(session,[follow],2))
    assert e.trace().operations[-1].issues[0].code=="round_out_of_order"
    with pytest.raises(ArchiveError,match="step_id_reused"):
        e.execute(plan_for(session,[p],3))
    p["id"]="prepare_again"
    e.execute(plan_for(session,[p],3))
    assert e.trace().operations[-1].issues[0].code=="run_already_prepared"
    assert session.budget.generation==session.budget.chgnet==session.budget.mattersim==0


@pytest.mark.parametrize("case,reason",[
    ("undefined","reference_not_defined_on_all_paths"),("wrong_type","reference_type_mismatch"),
    ("cycle","non_forward_jump"),("early_oracle","oracle_before_seal"),
    ("invisible","evidence_not_visible"),("sealed","search_sealed"),
    ("unavailable","archive_record_missing")])
def test_executor_boundaries(session,case,reason):
    e=Executor(session)
    if case=="undefined":
        steps=[node("advance","advance_search",{"run_ref":ref("future","run_ref"),"expected_round":literal(1)})]
    elif case=="wrong_type":
        steps=[node("info","inspect_context",{"kind":literal("capabilities")},{"ok":"advance"}),
               node("advance","advance_search",{"run_ref":ref("info","evidence_refs"),"expected_round":literal(1)})]
    elif case=="cycle":
        steps=[node("cycle","inspect_context",{"kind":literal("capabilities")},{"ok":"cycle"})]
    elif case=="early_oracle":
        steps=[node("oracle","evaluate_final",{"seal_ref":literal("seal_unverified")})]
    elif case=="invisible":
        steps=[node("peek","inspect_context",{"kind":literal("visible_evidence"),
                                             "evidence_refs":literal(["evidence_hidden"])})]
    elif case=="sealed":
        session.stage="sealed"
        session.seal=c.SearchSeal(seal_ref="seal_test",ordered_candidates=[],protocol_identity="0"*64,
                                    ledger_digest="0"*64,trace_prefix_digest="0"*64)
        steps=[node("advance","advance_search",{"run_ref":literal("run_test"),"expected_round":literal(1)})]
    else:
        with pytest.raises(ArchiveError,match=reason) as error:
            session.archive.search_record(77005,1,"direct_llm_diagnostic")
        assert error.value.status=="replay_unavailable"
        return
    if case in ("undefined","wrong_type","cycle"):
        with pytest.raises((ArchiveError,ValidationError),match=reason):
            e.execute(plan_for(session,steps))
    else:
        e.execute(plan_for(session,steps))
        assert e.trace().operations[-1].issues[0].code==reason
        assert session.budget.chgnet==session.budget.mattersim==0


def test_uncovered_is_not_physical_failure():
    rules,trace,report,evidence=baseline("C0")
    declaration=report.unsupported_items[0]
    bad=c.ScientificClaim(predicate="unsupported_scope",claim_scope="protocol_only",
                          subject_refs=[declaration.system],verdict="fail",evidence_refs=declaration.evidence_refs)
    check_rejected(grade(rules,trace,report.model_copy(update={"claims":[bad]}),evidence),
                   "unsupported_scope_evidence_required")


def test_recovery_keeps_rejected_request_and_zero_attempts():
    import json
    path=VERIFIED/"B0-rules-1"/"trace.jsonl"
    events=[json.loads(line) for line in path.read_text().splitlines()]
    completed=[e for e in events if e["event"]=="complete" and e["tool"]=="prepare_run"]
    failed,passed=completed
    assert failed["status"]=="identity_mismatch" and passed["status"]=="ok"
    data=failed["receipt"]["data"]
    assert data["run_ref"] is None and data["interpreted_request_ref"]
    assert data["ledger_ref"]==passed["receipt"]["data"]["ledger_ref"]
    assert all(failed["budget_after"][k]==0 for k in ("generation","single_point","chgnet","mattersim"))
    assert failed["budget_after"]["tool_calls"]==failed["budget_before"]["tool_calls"]+1


def test_prepare_cannot_accept_unknown_fields():
    with pytest.raises(ValidationError) as error:
        c.Advance(run_ref="run_valid",expected_round=1,force_live=True)
    assert {e["type"] for e in error.value.errors()}=={"extra_forbidden"}
