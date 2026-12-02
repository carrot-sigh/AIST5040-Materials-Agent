"""The renderer preserves method decisions; the verifier checks the facts."""
import json
from pathlib import Path
import os

import pytest
from pydantic import ValidationError

from workflow_bench.archive import Archive, ROOT, load
from workflow_bench.cli import TASKS, compute_guard
from workflow_bench.contracts import ExecutionTrace, Plan, ScientificClaim, ScientificReport, TaskAcceptanceRules
from workflow_bench.executor import initialize
from workflow_bench.grading import grade
from workflow_bench.rules import assemble, ref
from workflow_bench.tools import Session
from materials_agent.search.journal import digest


@pytest.fixture
def candidate_path():
    return Path(os.environ["WB_V2_VALIDATED"])


def test_method_claim_sequence_cannot_reference_a_tool_claim_list(candidate_path):
    plan=load(candidate_path/"gold/A3/gold/execution/gold_plan.json")
    report=next(x for x in plan["steps"] if x["tool"]=="build_report" and "claims" in x["args"]["report"])
    report["args"]["report"]["claims"]=ref("final1","claims")
    with pytest.raises(ValidationError):
        Plan.model_validate(plan)


def test_engine_preserves_wrong_backend_scalar_even_when_counts_equal(candidate_path,tmp_path):
    # This real Prior trace has the same numerical discovery count in both backends.
    case=tmp_path/"execution"
    rule=TaskAcceptanceRules.model_validate(load(candidate_path/"private/A3.json"))
    public=load(candidate_path/"public/A3.json")
    refs=candidate_path/"gold/A3/gold/resource_descriptors/A3-valid.json"
    clean=load(refs)
    from workflow_bench.archive import source
    scenario={"resources":[{**clean,"sources":[source(refs).model_dump(),clean["historical_identity"]]}]}
    with compute_guard(tmp_path):
        archive=Archive()
        try:
            session=Session(archive,public,scenario,case,"exec_"+digest(str(case))[:20])
            executor=initialize(session)
            data=assemble(session.observation(),rule.expected_request).model_dump(mode="json",exclude_none=True)
            report=next(x["args"]["report"] for x in data["steps"] if x["id"]=="report1")
            report["claims"][0]["value"]["field"]="mattersim_discoveries"
            executor.execute(Plan.model_validate(data))
            assert session.final_receipt.chgnet_discoveries==session.final_receipt.mattersim_discoveries
            assert "claims" not in session.final_receipt.model_dump()
            result=grade(rule,executor.trace(),session.report,dict(session.evidence()),execution_root=case)
            assert next(c.reason_code for c in result.checks if c.check_id=="check_claim_support")=="claim_binding_backend_mismatch"
            audit=load(next((case/"report_bindings").glob("*.json")))
            assert audit["report_spec"]["report"]["claims"][0]["claim_scope"]=="chgnet_prediction"
            assert audit["resolved_report"]["claims"][0]["claim_scope"]=="chgnet_prediction"
            assert any(r["field"]=="mattersim_discoveries" and r["target"]=="/report/claims/0/value"
                       for r in audit["references"])
        finally:
            archive.close()


def test_eos_uncertainty_and_unsupported_assertion(candidate_path):
    case=candidate_path/"gold/B3/gold/execution"
    trace=ExecutionTrace.model_validate(load(case/"trace.json"))
    report=ScientificReport.model_validate(load(case/"report.json"))
    rule=TaskAcceptanceRules.model_validate(load(candidate_path/"private/B3.json"))
    evidence=load(case/"evidence.json")
    assert report.archive_facts.historical_spend.model_dump()=={"generation":64,"chgnet":16,"mattersim":16}
    assert report.candidate_findings[0].stiffness=="unknown"
    assert next(m for m in report.candidate_findings[0].measurements if m.stage=="eos").value is None
    assert (trace.budget.new_generation,trace.budget.new_chgnet,trace.budget.new_mattersim)==(0,0,0)
    finding=report.candidate_findings[0]
    claim=ScientificClaim(predicate="bulk_modulus_above_threshold",claim_scope="mattersim_prediction",
                          subject_refs=[finding.occurrence_id],evidence_refs=finding.evidence_refs,verdict="pass")
    result=grade(rule,trace,report.model_copy(update={"claims":[claim]}),evidence,execution_root=case)
    assert next(c.reason_code for c in result.checks if c.check_id=="check_claim_support")=="claim_verdict_or_backend_mismatch"
