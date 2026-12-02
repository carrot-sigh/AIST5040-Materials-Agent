"""Archive-bound fault provenance checks against a real B0 trace."""
import json
from pathlib import Path
import shutil

import pytest

from workflow_bench.archive import ROOT, load, sha
from workflow_bench.contracts import ExecutionTrace, ScientificReport, TaskAcceptanceRules
from workflow_bench.grading import grade

BASE = ROOT / "results/workflow_bench_step1a/dev01/verified-final"


def save(path, content):
    path.write_text(json.dumps(content))


@pytest.fixture
def migrated(tmp_path):
    old = BASE / "B0-rules-1"
    case = tmp_path / old.name
    case.mkdir()
    (case / "replay").mkdir()
    shutil.copyfile(old / "replay/run_identity.json", case / "replay/run_identity.json")
    shutil.copyfile(old / "trace.jsonl", case / "trace.jsonl")
    resources = tmp_path / "resource_descriptors"
    resources.mkdir()
    for kind in ("valid", "copy"):
        shutil.copyfile(BASE / f"resource_descriptors/B0-{kind}.json", resources / f"B0-{kind}.json")
    evidence = json.loads((old / "evidence.json").read_text().replace(
        str((BASE / "resource_descriptors").relative_to(ROOT)), str(resources.relative_to(ROOT))))
    fault = evidence["faults"][0]
    save(resources / "B0-fault.json", fault)
    rules = TaskAcceptanceRules.model_validate(load(ROOT / "workflow_bench/tasks/dev/private/B0.json"))
    trace = ExecutionTrace.model_validate(load(old / "trace.json"))
    report = ScientificReport.model_validate(load(old / "report.json"))
    return case, resources, evidence, fault, rules, trace, report


def test_fault_dir_migration_retains_all_scientific_checks(migrated):
    case, _, evidence, _, rules, trace, report = migrated
    before = grade(rules, trace, report, load(BASE / "B0-rules-1/evidence.json"),
                   execution_root=BASE / "B0-rules-1")
    after = grade(rules, trace, report, evidence, execution_root=case)
    assert before == after
    assert after.sar == 1


@pytest.mark.parametrize(("mutation", "reason"), [
    ("unregistered", "fault_registration_mismatch"),
    ("prefix", "fault_path_outside_registration"),
    ("traversal", "fault_path_outside_registration"),
    ("symlink", "fault_path_outside_registration"),
    ("source_hash", "fault_source_hash_mismatch"),
    ("historical_hash", "fault_source_hash_mismatch"),
    ("transform", "fault_transform_not_allowed"),
    ("physical_field", "fault_unregistered_content_changed"),
    ("consumed_file", "fault_consumed_file_mismatch"),
    ("replay_identity", "fault_consumed_file_mismatch"),
    ("execution_owner", "fault_consumption_evidence_missing"),
    ("event_order", "fault_event_order_mismatch"),
    ("event_receipt", "fault_event_order_mismatch"),
    ("missing_registration", "fault_registration_evidence_missing"),
])
def test_fault_provenance_rejects_specific_mutation(migrated, mutation, reason):
    case, resources, evidence, fault, rules, trace, report = migrated
    target = resources / "B0-copy.json"
    if mutation == "unregistered":
        fault["target"] = str((resources / "unregistered.json").relative_to(ROOT))
    elif mutation == "prefix":
        fault["target"] = str(resources.with_name("resource_descriptors-other").relative_to(ROOT) / target.name)
    elif mutation == "traversal":
        fault["target"] = str(resources.relative_to(ROOT) / ".." / resources.name / target.name)
    elif mutation == "symlink":
        target.unlink()
        target.symlink_to(BASE / "resource_descriptors/B0-copy.json")
    elif mutation == "source_hash":
        fault["source_sha256"] = "0" * 64
    elif mutation == "historical_hash":
        fault["historical_source"]["file_sha256"] = "0" * 64
    elif mutation == "transform":
        fault["transform"] = "replace_physical_record"
    elif mutation == "physical_field":
        save(target, {**load(target), "signed_local_hull": 0.0})
        fault["target_sha256"] = sha(target)
    elif mutation == "consumed_file":
        receipt = next(row for row in evidence["sources"].values() if row["kind"] == "identity_mismatch")
        receipt["sources"][0]["relative_path"] = fault["source"]
    elif mutation == "replay_identity":
        save(case / "replay/run_identity.json", {})
    elif mutation == "execution_owner":
        trace = trace.model_copy(update={"execution_id": "exec_other"})
    elif mutation == "event_order":
        path = case / "trace.jsonl"
        lines = path.read_text().splitlines()
        lines[0], lines[1] = lines[1], lines[0]
        path.write_text("\n".join(lines) + "\n")
    elif mutation == "event_receipt":
        path = case / "trace.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        next(event for event in events if event.get("status") == "identity_mismatch")[
            "receipt"]["evidence_refs"] = []
        path.write_text("".join(json.dumps(event) + "\n" for event in events))
    if mutation == "missing_registration":
        (resources / "B0-fault.json").unlink()
    else:
        save(resources / "B0-fault.json", fault)
    result = grade(rules, trace, report, evidence, execution_root=case)
    check = next(row for row in result.checks if row.check_id == "check_fault_provenance")
    assert not check.passed and check.reason_code == reason
