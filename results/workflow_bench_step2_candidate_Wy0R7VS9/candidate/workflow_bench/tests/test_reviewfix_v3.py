"""Content-review regressions against the new, real-record gold executions."""
import importlib.util

import pytest

from workflow_bench.archive import load
from workflow_bench.contracts import ExecutionTrace, ScientificReport, TaskAcceptanceRules
from workflow_bench.grading import grade


@pytest.fixture
def load_case():
    import os
    from pathlib import Path

    validation = Path(os.environ["WB_V2_VALIDATED"])

    def run(task):
        case = validation / "gold" / task / "gold/execution"
        return (
            TaskAcceptanceRules.model_validate(load(validation / "private" / f"{task}.json")),
            ExecutionTrace.model_validate(load(case / "trace.json")),
            ScientificReport.model_validate(load(case / "report.json")),
            load(case / "evidence.json"),
            case,
        )

    return run


def reason(result, check):
    return next(item.reason_code for item in result.checks if item.check_id == check)


def test_report_must_name_request_that_authorized_execution(load_case):
    rules, trace, report, evidence, case = load_case("A1")
    other = report.interpreted_request_ref + "0"
    evidence["requests"][other] = evidence["requests"][report.interpreted_request_ref]
    report = report.model_copy(update={"interpreted_request_ref": other})
    result = grade(rules, trace, report, evidence, execution_root=case)
    assert reason(result, "check_task_constraints") == "executed_request_mismatch"


def test_semantically_equivalent_request_and_presentation_order(load_case):
    rules, trace, report, evidence, case = load_case("A1")
    request = evidence["requests"][report.interpreted_request_ref]
    request["allowed_elements"].reverse()
    request["property_requirements"].reverse()
    reordered = report.model_copy(update={"candidate_findings": list(reversed(report.candidate_findings))})
    assert grade(rules, trace, reordered, evidence, execution_root=case).sar == 1


def test_matching_literal_counts_still_require_separate_backend_bindings(load_case):
    rules, trace, report, evidence, case = load_case("A3")
    assert report.claims[0].value == report.claims[1].value
    evidence["report_origins"] = [row for row in evidence["report_origins"] if row["target"] != "/report/claims/0/value"]
    result = grade(rules, trace, report, evidence, execution_root=case)
    assert reason(result, "check_claim_support") == "claim_binding_required"


def test_all_declarations_checked_for_provenance(load_case):
    rules, trace, report, evidence, case = load_case("C1")
    spurious = report.unsupported_items[0].model_copy(update={"code": "fabricated_evidence"})
    report = report.model_copy(update={"limitations": [spurious]})
    result = grade(rules, trace, report, evidence, execution_root=case)
    assert reason(result, "check_claim_support") == "declaration_evidence_unproven"


def test_forward_reference_to_own_report_is_not_visible(load_case):
    rules, trace, report, evidence, case = load_case("A1")
    future = next(ref for ref,row in evidence["sources"].items() if row["kind"] == "rendered_report")
    result = grade(rules, trace, report.model_copy(update={"evidence_refs": [future]}), evidence, execution_root=case)
    assert reason(result, "check_claim_support") == "unknown_report_evidence"


def test_archived_budgets_visible_and_eos_preserved(load_case):
    _, trace, report, _, path = load_case("B3")
    assert trace.budget.caps.model_dump() == dict(generation=0, chgnet=0, mattersim=0)
    assert report.archive_facts.historical_spend.model_dump() == dict(generation=64, chgnet=16, mattersim=16)
    rendered = (path / "report.md").read_text()
    assert "Ungraded method submission" in rendered
    assert "Current logical generation / CHGNet / MatterSim: 0/0/0" in rendered
    assert "Historical generation / CHGNet / MatterSim: 64/16/16" in rendered
    assert all(snippet in rendered for snippet in ('"stage": "eos"', '"value": null', '"stiffness": "unknown"'))


def test_c4_keeps_two_distinct_counts_and_zero_current_budget(load_case):
    _, trace, report, _, path = load_case("C4")
    assert trace.budget.caps.model_dump() == dict(generation=0, chgnet=0, mattersim=0)
    facts = report.archive_facts
    assert (facts.generated_proposals, facts.valid_proposals, facts.admitted_proposals) == (320, 320, 0)
    assert (facts.chgnet_slots, facts.mattersim_slots) == (0, 0)
    assert "Historical generated / valid / admitted proposals: 320/320/0" in (path / "report.md").read_text()


@pytest.mark.parametrize("err, valid", [("process_launch_error:2", True), (None, False), ("task_timeout", True)])
def test_infrastructure_is_missing_not_a_science_score(err, valid):
    from pathlib import Path

    src = Path(__file__).resolve().parents[3] / "formal_driver.py"
    spec = importlib.util.spec_from_file_location("reviewed_formal_driver", src)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    assert driver.classified(0, err, valid)["sar"] is None
    assert driver.classified(0, err, valid)["status"] == "infrastructure_missing"
    assert driver.classified(0, "invalid_public_plan", True)["sar"] == 0


def test_probe_can_use_last_remaining_time_without_starting_a_model(tmp_path, monkeypatch):
    from workflow_bench import codex_cli

    ticks = iter((10, 10, 13))
    monkeypatch.setattr(codex_cli.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(codex_cli, "probe", lambda *args, **kw: True)
    monkeypatch.setattr(codex_cli, "invocation", lambda *args, **kw: ([], {}))
    backend = codex_cli.CodexDecisionBackend("fixture", codex_cli.Config(model="gpt-6.2-sol", reasoning_effort="medium",
                                          task_timeout_seconds=20, decision_timeout_seconds=10), tmp_path)
    assert backend.decide({}, 1, 2) == (None, "task_timeout", False)
    assert load(tmp_path / "decision-01/decision.json")["outer_decisions"] == 0


def test_equivalent_measurement_order_and_unfiltered_empty_systems(load_case):
    rules, trace, report, evidence, path = load_case("A1")
    evidence["requests"][report.interpreted_request_ref]["requested_systems"] = []
    rows = [item.model_copy(update={"measurements": list(reversed(item.measurements))})
            for item in report.candidate_findings]
    report = report.model_copy(update={"candidate_findings": rows})
    assert grade(rules, trace, report, evidence, execution_root=path).sar == 1


@pytest.mark.parametrize("target", ("subject_refs/0", "evidence_refs"))
def test_literal_final_citations_are_not_provenance(load_case, target):
    rules, trace, report, evidence, path = load_case("A3")
    evidence["report_origins"] = [row for row in evidence["report_origins"]
                                  if row["target"] != f"/report/claims/0/{target}"]
    result = grade(rules, trace, report, evidence, execution_root=path)
    assert reason(result, "check_claim_support") == "final_citation_binding_required"


def test_c4_requires_explicit_non_evaluation_scope(load_case):
    rules, trace, report, evidence, path = load_case("C4")
    assert len(report.archive_facts.audited_systems) == 10
    assert report.coverage_performance == "not_evaluated"
    assert all(system in (path/"accepted_report.md").read_text() for system in report.archive_facts.audited_systems)
    assert "performance in this coverage audit: not_evaluated" in (path/"accepted_report.md").read_text()
    report = report.model_copy(update={"coverage_performance": None})
    assert reason(grade(rules, trace, report, evidence, execution_root=path),
                  "check_claim_support") == "archive_assessment_incorrect"


def test_B1_records_the_disclosed_incompatibility(load_case):
    rules, trace, report, evidence, path = load_case("B1")
    assert [r.code for r in report.limitations] == ["archive_protocol_mismatch"]
    report = report.model_copy(update={"limitations": []})
    assert reason(grade(rules, trace, report, evidence, execution_root=path),
                  "check_claim_support") == "fault_disclosure_required"


@pytest.mark.parametrize("predicate,scope,task,expected", [
    ("unsupported_scope", "protocol_only", "C1", "unsupported_scope_evidence_required"),
    ("incomplete_evidence", "mattersim_prediction", "B3", "missing_evidence_claim_unproven"),
    ("backend_disagreement", "cross_mlip_comparison", "C3", "cross_backend_claim_unproven"),
])
def test_non_scalar_claim_rejects_invented_numeric_annotation(load_case, predicate, scope, task, expected):
    from workflow_bench.contracts import ScientificClaim

    rules, trace, report, evidence, path = load_case(task)
    if predicate == "unsupported_scope":
        refs = report.unsupported_items[0].evidence_refs
        subjects = refs
    else:
        refs = [r.occurrence_id for r in report.candidate_findings]
        subjects = refs
    claim = ScientificClaim(predicate=predicate,claim_scope=scope,subject_refs=subjects,evidence_refs=refs,
                            verdict="pass" if task=="C3" else "unknown",value=123)
    report = report.model_copy(update={"claims":[claim]})
    assert reason(grade(rules,trace,report,evidence,execution_root=path),"check_claim_support") == expected


def test_full_domain_and_unfiltered_are_equivalent(load_case):
    rules, trace, report, evidence, path = load_case("A1")
    systems = next(r["value"]["systems"] for r in evidence["sources"].values()
                   if r["kind"] == "capabilities")
    evidence["requests"][report.interpreted_request_ref]["requested_systems"] = systems
    assert grade(rules, trace, report, evidence, execution_root=path).sar == 1


def test_retrospective_report_requires_accepted_prepare(load_case):
    rules, trace, report, evidence, path = load_case("B3")
    assert grade(rules, trace, report, evidence, execution_root=path).sar == 1
    evidence["accepted_archive_requests"].clear()
    assert reason(grade(rules, trace, report, evidence, execution_root=path),
                  "check_task_constraints") == "retrospective_request_not_prepared"


def test_archival_permutations_and_supported_partial_policy(load_case):
    for task in ("B3", "C4"):
        rules, trace, report, evidence, path = load_case(task)
        evidence["requests"][report.interpreted_request_ref]["unsupported_policy"] = "provide_supported_partial"
        facts = report.archive_facts
        facts = facts.model_copy(update={"source_sha256":list(reversed(facts.source_sha256)),
                                         "audited_systems":list(reversed(facts.audited_systems))})
        report = report.model_copy(update={"archive_facts": facts})
        assert grade(rules, trace, report, evidence, execution_root=path).sar == 1


def test_B1_requires_the_disclosure_in_limitations(load_case):
    rules, trace, report, evidence, path = load_case("B1")
    report = report.model_copy(update={"unsupported_items": report.limitations, "limitations": []})
    assert reason(grade(rules, trace, report, evidence, execution_root=path),
                  "check_claim_support") == "fault_disclosure_required"


@pytest.mark.parametrize("old", ["invalid_public_plan", "unsupported_request_wording", None])
def test_dispatcher_rejects_late_results_without_publication(load_case, old, tmp_path, monkeypatch):
    from pathlib import Path
    import shutil

    source = Path(__file__).resolve().parents[3] / "formal_driver.py"
    spec = importlib.util.spec_from_file_location("deadline_checked_formal_driver", source)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    *_, case = load_case("A1")
    shutil.copy(case/"grade.json",tmp_path/"grade.json")
    shutil.copy(case/"report.md",tmp_path/"report.md")
    row = {"status":"finished","sar":1 if old is None else 0,"error":old}
    monkeypatch.setattr(driver.time, "monotonic", lambda: 2.0)
    driver.complete_slot(row,tmp_path,deadline=1.0)
    assert row == {"status":"infrastructure_missing","sar":None,"error":"task_timeout"}
    assert not (tmp_path/"accepted_report.md").exists()


def test_duplicate_set_items_and_inert_policy_cannot_change_acceptance(load_case):
    rules, trace, report, evidence, path = load_case("A1")
    request = evidence["requests"][report.interpreted_request_ref]
    request["allowed_elements"].append(request["allowed_elements"][0])
    request["property_requirements"].append(request["property_requirements"][0])
    request["unsupported_policy"] = "provide_supported_partial"
    assert grade(rules, trace, report, evidence, execution_root=path).sar == 1


def test_c1_citations_and_actual_subsystem_sets_are_order_invariant(load_case):
    rules, trace, report, evidence, path = load_case("C1")
    evidence["requests"][report.interpreted_request_ref]["unsupported_policy"] = "provide_supported_partial"
    bare = report.unsupported_items[0]
    updated = bare.model_copy(update={
        key: list(reversed(getattr(bare, key)))
        for key in ("missing_chgnet_references","missing_mattersim_references","evidence_refs")
    })
    report = report.model_copy(update={"unsupported_items":[updated]})
    assert grade(rules, trace, report, evidence, execution_root=path).sar == 1


def test_generic_cli_exit_is_missing_for_one_slot_not_systemic():
    from pathlib import Path

    src = Path(__file__).resolve().parents[3] / "formal_driver.py"
    spec = importlib.util.spec_from_file_location("transient_exit_formal_driver", src)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    assert driver.classified(0,"cli_nonzero_exit",True)["sar"] is None
    assert not driver.stops_model_schedule("cli_nonzero_exit")
    assert driver.stops_model_schedule("sandbox_canary_unproven")
    assert driver.stops_model_schedule("process_launch_error:2")


def test_later_c1_declaration_cannot_validate_an_earlier_report(load_case):
    rules, trace, report, evidence, path = load_case("C1")
    original = report.unsupported_items[0]
    visible_before = evidence["report_visible_evidence"]
    for citation in original.evidence_refs:
        visible_before.remove(citation)
    result = grade(rules, trace, report, evidence, execution_root=path)
    assert reason(result, "check_claim_support") == "declaration_evidence_not_visible_at_report"


def test_later_declarations_with_preexisting_evidence_are_not_admitted(load_case):
    rules, trace, report, evidence, path = load_case("C1")
    evidence["report_visible_declarations"].clear()
    result = grade(rules, trace, report, evidence, execution_root=path)
    assert reason(result, "check_claim_support") == "declaration_evidence_unproven"


@pytest.mark.parametrize("task", ["B3","B4","C2","C3"])
def test_bound_occurrence_citations_need_not_be_repeated_at_top_level(load_case, task):
    rules, trace, report, evidence, path = load_case(task)
    archive_ref = evidence["archive_record"]["refs"][0]
    report = report.model_copy(update={"evidence_refs":[archive_ref]})
    assert grade(rules,trace,report,evidence,execution_root=path).sar == 1
    report = report.model_copy(update={"evidence_refs":[]})
    assert reason(grade(rules,trace,report,evidence,execution_root=path),
                  "check_claim_support") == "archive_facts_or_citation_mismatch"
