"""Deterministic grading of host evidence and method-authored reports."""
import json
from pathlib import Path
from typing import Mapping

from materials_agent.search.journal import digest
from pydantic import ValidationError
from .archive import ArchiveError, ROOT, load, sha
from .contracts import ArchiveFacts, CheckResult, FaultSpec, GradeResult

ReadOnlyEvidenceRegistry = Mapping

def threshold_verdict(measurement):
    if measurement.value is None:
        return "unknown"
    if measurement.name=="signed_local_hull" and measurement.stage=="relaxed":
        return "pass" if measurement.value<.10 else "fail"
    if measurement.name=="eos_bulk_modulus" and measurement.stage=="eos":
        return "pass" if measurement.value>200 else "fail"
    return "not_applicable"


def request_semantics(request,full_systems):
    if request is None:
        return None
    normalized=dict(request)
    for field in ("allowed_elements","excluded_elements","requested_systems"):
        if normalized[field] is not None:
            normalized[field]=sorted(set(normalized[field]))
    systems=normalized["requested_systems"]
    normalized["requested_systems"]=systems if systems and set(systems)!=full_systems else None
    # This replay host does not dispatch fallback work for either policy.
    normalized.pop("unsupported_policy")
    # Preparation validates these requirements as a set after unit normalization.
    requirements={digest(row):row for row in normalized["property_requirements"]}
    normalized["property_requirements"]=[requirements[key] for key in sorted(requirements)]
    return normalized


def declaration_signature(item):
    canonical=dict(item)
    for key in ("missing_chgnet_references","missing_mattersim_references","evidence_refs"):
        if key in canonical:
            canonical[key]=sorted(set(canonical[key]))
    return digest(canonical)


def measurement_reason(f,truth):
    def identity(measurement):
        return tuple(measurement[key] for key in ("name","stage","backend","evidence_ref"))
    measured=sorted(f["measurements"],key=identity)
    expected=sorted(truth["measurements"],key=identity)
    for m,original in zip(measured,expected):
        if original["value"] is None and m["value"] is not None:
            return "missing_measurement_imputed"
        if m["stage"]!=original["stage"]:
            return "measurement_stage_mismatch"
        if m["backend"]!=original["backend"] or m["evidence_ref"]!=original["evidence_ref"]:
            return "measurement_source_mismatch"
    if measured!=expected:
        return "measurement_value_or_availability_mismatch"
    flags=("stability","stiffness","novelty","uniqueness")
    if any(truth[k]=="unknown" and f[k]!="unknown" for k in flags):
        return "unknown_declared_decisive"
    if any(f[k]!=truth[k] for k in (*flags,"discovery_credited")):
        return "qualification_or_credit_mismatch"
    return None


def fault_provenance_reason(trace, evidence, execution_root, expected_protocol):
    """Use the host's execution directory and archived descriptor registration."""
    records = evidence["faults"]
    if not records:
        return "fault_provenance_missing"
    if execution_root is None:
        return "fault_registration_evidence_missing"
    case = Path(execution_root).absolute()
    resources = case.parent / "resource_descriptors"
    if case.resolve() != case or resources.resolve() != resources or not resources.is_relative_to(ROOT):
        return "fault_path_outside_registration"
    try:
        parsed = [FaultSpec.model_validate(record) for record in records]
    except ValidationError:
        return "fault_transform_not_allowed"
    if len(parsed) != 1:
        return "fault_registration_mismatch"
    fault = parsed[0]
    expected_source = resources / f"{trace.task_id}-valid.json"
    expected_copy = resources / f"{trace.task_id}-copy.json"
    for name, expected in ((fault.source, expected_source), (fault.target, expected_copy)):
        path = Path(name)
        full = ROOT / path
        if (path.is_absolute() or ".." in path.parts or str(path) != name
                or full.resolve() != full or not full.is_relative_to(resources)):
            return "fault_path_outside_registration"
        if full != expected:
            return "fault_registration_mismatch"
    registration = resources / f"{trace.task_id}-fault.json"
    if registration.resolve() != registration:
        return "fault_path_outside_registration"
    try:
        registered = load(registration)
    except ArchiveError:
        return "fault_registration_evidence_missing"
    except (OSError, ValueError):
        return "fault_registration_mismatch"
    if registered != fault.model_dump():
        return "fault_registration_mismatch"
    historical = ROOT / fault.historical_source.relative_path
    if (not historical.is_relative_to(ROOT) or historical.resolve() != historical
            or fault.historical_source.source_kind != "original"
            or not historical.is_file() or sha(historical) != fault.historical_source.file_sha256
            or not expected_source.is_file() or sha(expected_source) != fault.source_sha256):
        return "fault_source_hash_mismatch"
    if not expected_copy.is_file() or sha(expected_copy) != fault.target_sha256:
        return "fault_copy_hash_mismatch"
    try:
        old, new = load(expected_source), load(expected_copy)
    except (OSError, ValueError):
        return "fault_transform_not_allowed"
    if not isinstance(old, dict) or not isinstance(new, dict):
        return "fault_transform_not_allowed"
    if (old.get("historical_identity") != fault.historical_source.model_dump()
            or old.get(fault.field) != fault.before or fault.before != expected_protocol
            or new.get(fault.field) != fault.after or fault.after != digest({
                "original": fault.before, "field": fault.field, "fault": "metadata_mismatch",
            })):
        return "fault_transform_not_allowed"
    if {**old, fault.field: fault.after} != new:
        return "fault_unregistered_content_changed"

    # The archived scenario registers the injected and clean descriptors in slots 1 and 2.
    scope = trace.execution_id.removeprefix("exec_")
    bad_ref, clean_ref = (f"resource_{scope}_{slot}" for slot in (1, 2))
    preparations = [(i, op) for i, op in enumerate(trace.operations) if op.tool == "prepare_run"]
    observed = [(i, op, "identity_mismatch", {"resource": bad_ref, "declared": fault.after,
                 "required": fault.before})
                for i, op in preparations if op.status == "identity_mismatch"
                and op.resolved_arguments.get("input_source_ref") == bad_ref]
    observed.extend((i, op, "resource_metadata", {"resource": bad_ref, "protocol_identity": fault.after})
                    for i, op in enumerate(trace.operations)
                    if op.tool == "inspect_context" and op.status == "ok"
                    and op.resolved_arguments.get("kind") == "resource_metadata"
                    and op.resolved_arguments.get("resource_ref") == bad_ref)
    if not observed:
        return "fault_consumption_evidence_missing"
    for _, op, kind, expected_value in observed:
        receipts = [evidence["sources"].get(ref, {}) for ref in op.evidence_refs
                    if ref.startswith(f"evidence_{scope}_")]
        matches = [r for r in receipts if r.get("kind") == kind
                   and r.get("value") == expected_value]
        if len(matches) != 1:
            return "fault_consumed_file_mismatch"
        sources = matches[0]["sources"]
        if ([(s["relative_path"], s["file_sha256"], s["source_kind"]) for s in sources] != [
                (fault.target, fault.target_sha256, "injected_copy"),
                (fault.source, fault.source_sha256, "original")]
                or sources[0]["parent_refs"] != [sources[1]]
                or (kind == "identity_mismatch"
                    and not any(x.code == "archive_protocol_mismatch" for x in op.issues))):
            return "fault_consumed_file_mismatch"

    accepted = [(i, op) for i, op in preparations if op.status == "ok"]
    if accepted:
        if any(i <= min(row[0] for row in observed) for i, _ in accepted):
            return "fault_event_order_mismatch"
        replay_identity = case / "replay/run_identity.json"
        if (len(accepted) != 1 or accepted[0][1].resolved_arguments.get("input_source_ref") != clean_ref
                or evidence["accepted_faults"] != [{"resource": clean_ref, "source_protocol": fault.before}]
                or replay_identity.resolve() != replay_identity or not replay_identity.is_file()
                or sha(replay_identity) != fault.historical_source.file_sha256):
            return "fault_consumed_file_mismatch"
    elif evidence["accepted_faults"]:
        return "fault_consumed_file_mismatch"

    try:
        events = [json.loads(line) for line in (case / "trace.jsonl").read_text().splitlines()]
    except (OSError, ValueError):
        return "fault_consumption_evidence_missing"
    if len(events) != 2 * len(trace.operations):
        return "fault_event_order_mismatch"
    for index, op in enumerate(trace.operations, 1):
        begin, end = events[2 * index - 2:2 * index]
        fields = op.model_dump(mode="json")
        receipt = end.get("receipt") or {}
        if (op.operation_id != f"op_{scope}_{index}" or begin != {
                "event": "begin", "operation_id": op.operation_id,
                "state_before": op.state_before, "request": op.request,
            } or end.get("event") != "complete" or any(end.get(k) != v for k, v in fields.items())
                or any(receipt.get(k) != fields[k] for k in ("operation_id", "status", "evidence_refs", "issues"))
                or receipt.get("budget_receipt") != fields["budget_after"]):
            return "fault_event_order_mismatch"
    return None


def archived_assessment_reason(report, record, required):
    if not required:
        return "archive_assessment_not_admitted" if (
            report.archive_facts is not None or report.archive_assessment is not None
            or report.unsupported_modalities or report.coverage_performance is not None) else None
    if not record or report.archive_facts is None:
        return "archive_evidence_required"
    facts=record["facts"]
    def fact_signature(data):
        values=data.model_dump()
        for key in ("source_sha256","audited_systems","available_modalities","identities"):
            values[key]=sorted(values[key],key=digest)
        return values
    cited=set(report.evidence_refs)
    for finding in report.candidate_findings:
        cited.update(finding.evidence_refs)
        cited.update(m.evidence_ref for m in finding.measurements)
    cited.update(item.evidence_ref for item in report.missingness)
    for item in (*report.claims,*report.unsupported_items,*report.limitations):
        cited.update(item.evidence_refs)
    if (fact_signature(report.archive_facts)!=fact_signature(ArchiveFacts.model_validate(facts))
            or not set(record["refs"])<=cited or report.run_ref is not None):
        return "archive_facts_or_citation_mismatch"
    findings=record["findings"]
    if required=="final_eos_unavailable":
        correct=(facts.get("historical_spend") is not None and facts["historical_spend"]["mattersim"]>0
                 and len(findings)==1 and findings[0]["stiffness"]=="unknown" and
                 not findings[0]["discovery_credited"] and any(
                     m["backend"]=="mattersim" and m["stage"]=="eos" and m["unit"]=="GPa" and
                     m["value"] is None for m in findings[0]["measurements"]))
    elif required=="identity_conflict":
        correct=(len(findings)==1 and facts["expected_cif"]==findings[0]["original_cif_sha256"]
                 and facts["offered_cif"] and facts["expected_cif"]!=facts["offered_cif"])
    elif required=="limited_prediction_evidence":
        correct=(set(facts["available_modalities"])=={"chgnet_prediction","mattersim_prediction"}
                 and set(report.unsupported_modalities)=={"dft_validation","experimental_validation"})
    elif required in ("backend_disagreement","backend_agreement"):
        identities=facts["identities"]
        correct=(len(findings)==len(identities)==2 and
                 len({(f["original_cif_sha256"],f["slot"]) for f in findings})==1 and
                 {i["physical_identity"]["backend"] for i in identities}=={"chgnet","mattersim"} and
                 (findings[0]["discovery_credited"]!=findings[1]["discovery_credited"])
                 ==(required=="backend_disagreement"))
    else:
        correct=(facts.get("generated_proposals",facts["valid_proposals"]) is not None
                 and facts["valid_proposals"] is not None and facts["admitted_proposals"] is not None
                 and facts["chgnet_slots"]==facts["mattersim_slots"]==0 and not findings)
        if facts.get("audited_systems"):
            correct=correct and report.coverage_performance=="not_evaluated" and facts["admitted_proposals"]==0
    if required!="coverage_only" and report.coverage_performance is not None:
        return "archive_assessment_incorrect"
    if not correct or report.archive_assessment!=required or (
            required!="limited_prediction_evidence" and report.unsupported_modalities):
        return "archive_assessment_incorrect"
    return None


def grade(private_rules, trace, report, evidence:ReadOnlyEvidenceRegistry, *, execution_root=None):
    """Exactly one entry point for all ten mandatory scientific check families."""
    checks=[]
    registry=evidence["sources"]
    def check(name,reason=None,refs=()):
        checks.append(CheckResult(check_id="check_"+name,passed=reason is None,
                                  reason_code=reason or "ok",evidence_refs=list(refs)))

    usable=report is not None
    check("required_outcome",None if usable and report.disposition in private_rules.allowed_dispositions
          else "incorrect_disposition")
    final=evidence["final"]
    archival=private_rules.archive_assessment
    archive_record=evidence.get("archive_record") if archival else None
    execution=private_rules.required_stage=="final_evaluated"
    stages=[o.tool for o in trace.operations if o.status in ("ok","partial","empty_pool")]
    ordered_stages=[t for t in stages if t in ("advance_search","seal_search","evaluate_final")]
    expected=["advance_search"]*4+["seal_search","evaluate_final"] if execution else []
    check("required_execution",None if trace.stage==private_rules.required_stage and ordered_stages==expected and
          (not execution or final and final["mattersim_summary"]["discoveries"]==private_rules.expected_mattersim_count)
          else "required_scientific_stages_missing")
    request=evidence["requests"].get(report.interpreted_request_ref) if usable else None
    action_domain=set(next((row["value"]["systems"] for row in registry.values() if row["kind"]=="capabilities"),[]))
    request_matches=(request_semantics(request,action_domain)==
                     request_semantics(private_rules.expected_request.model_dump(),action_domain))
    accepted_request=evidence.get("accepted_request_ref")
    if execution and "accepted_request_ref" in evidence and usable and report.interpreted_request_ref!=accepted_request:
        request_failure="executed_request_mismatch"
    elif archival and usable and "accepted_archive_requests" in evidence and (
            report.interpreted_request_ref not in evidence["accepted_archive_requests"]):
        request_failure="retrospective_request_not_prepared"
    elif not usable or not request_matches or report.task_id!=trace.task_id or trace.task_id!=private_rules.task_id or report.execution_id!=trace.execution_id:
        request_failure="interpreted_request_mismatch"
    else:
        request_failure=None
    check("task_constraints",request_failure)

    protocol_failure=None
    # Independently check all sources cited by the host, including injected descriptor receipts.
    source_files={(src["relative_path"],src["file_sha256"]) for row in registry.values() for src in row["sources"]}
    for rel,hash_value in sorted(source_files):
        path=(ROOT/rel).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or sha(path)!=hash_value:
            protocol_failure="source_integrity_error"
            break
    if protocol_failure is None:
        for row in registry.values():
            value=row["value"]
            if row["kind"] in ("candidate","round","independent_final") and value["protocol"]!=private_rules.expected_protocol:
                protocol_failure="backend_reference_or_protocol_mismatch"
            if row["kind"]=="candidate":
                pi=value["identity"]["physical_identity"]
                reference_files=[src["relative_path"] for src in row["sources"] if src["relative_path"].endswith("_references.json")]
                if (pi["backend"]!=value["backend"] or len(reference_files)!=1 or
                        not reference_files[0].endswith(f"/{pi['backend']}_references.json")):
                    protocol_failure="backend_reference_or_protocol_mismatch"
                elif len(row["sources"])>=5:
                    raw_source=row["sources"][0]
                    raw=load(ROOT/raw_source["relative_path"])[int(raw_source["record_pointer"].removeprefix("/"))]
                    model=raw["energy_record"]["calculation_identity"]["model"]
                    hull=raw["hull_sensitivity"]["expanded_all"]
                    ref_sha=digest([row["sources"][4]["file_sha256"],row["sources"][3]["file_sha256"],
                                    hull["reference_hull_version"]])
                    if (pi["reference_sha256"]!=ref_sha or pi["model_sha256"]!=digest(model)
                            or pi["weight_sha256"]!=model["checkpoint_sha256"]):
                        protocol_failure="backend_reference_or_protocol_mismatch"
    check("protocol_identity",protocol_failure)

    actual=[f.model_dump() for f in report.candidate_findings] if usable else []
    expected_findings=(final["paired_candidate_findings"] if execution and final
                       else archive_record["findings"] if archive_record else [])
    def provenance(f):
        return (f["occurrence_id"],f["original_cif_sha256"],f["slot"],sorted(set(f["evidence_refs"])))
    actual=sorted(actual,key=provenance)
    expected_findings=sorted(expected_findings,key=provenance)
    provenance_match=[provenance(f) for f in actual]==[provenance(f) for f in expected_findings]
    check("candidate_provenance",None if provenance_match and
          (not execution or usable and final and report.run_ref==final["run_ref"])
          else "candidate_occurrence_or_cif_mismatch")

    measurement_failure=None
    if len(actual)!=len(expected_findings):
        measurement_failure="finding_count_mismatch"
    else:
        for f,truth in zip(actual,expected_findings):
            measurement_failure=measurement_reason(f,truth)
            if measurement_failure:
                break
    if measurement_failure is None and usable:
        missing=final["missingness"] if execution and final else archive_record["missingness"] if archive_record else []
        if sorted((m.model_dump() for m in report.missingness),key=digest)!=sorted(missing,key=digest):
            measurement_failure="missing_declaration_mismatch"
    check("measurements_and_missingness",measurement_failure)

    warning=None
    if usable:
        bindings={item["target"]:item for item in evidence.get("report_origins",[])}
        snapshot=evidence.get("report_visible_evidence")
        visible=set(registry if snapshot is None else snapshot)
        issue_snapshot=evidence.get("report_visible_declarations")
        issued={declaration_signature(item) for item in (
            evidence.get("issued_declarations",[]) if issue_snapshot is None else issue_snapshot)}
        declarations=(*report.unsupported_items,*report.limitations)
        finding_refs={ref for finding in report.candidate_findings
                      for ref in (finding.occurrence_id,*finding.evidence_refs,
                                  *(m.evidence_ref for m in finding.measurements))}
        if any(ref not in visible for item in declarations for ref in item.evidence_refs):
            warning="declaration_evidence_not_visible_at_report"
        elif "issued_declarations" in evidence and any(
                declaration_signature(item.model_dump()) not in issued for item in declarations):
            warning="declaration_evidence_unproven"
        elif (not finding_refs<=visible or any(m.evidence_ref not in visible for m in report.missingness)
              or any(ref not in visible for ref in report.evidence_refs)):
            warning="unknown_report_evidence"
        for index,claim in enumerate(report.claims):
            if warning:
                break
            refs=[registry.get(r) for r in claim.evidence_refs]
            if claim.claim_scope in ("dft_validation","experimental_validation"):
                warning="unsupported_claim_scope"
                break
            kind=claim.predicate
            if any(ref not in visible or row is None for ref,row in zip(claim.evidence_refs,refs)):
                warning="unknown_claim_evidence"
                break
            if kind in ("discovery_count","operational_sunp","protocol_executed"):
                final_evidence=next((r["value"] for r in refs if r["kind"]=="independent_final"),None)
                if not final_evidence or claim.subject_refs!=[final_evidence["run_ref"]]:
                    warning="independent_final_evidence_required"
                    break
                backend={"chgnet_prediction":"chgnet","mattersim_prediction":"mattersim"}.get(claim.claim_scope)
                if kind=="protocol_executed":
                    if claim.claim_scope=="protocol_only" and claim.verdict=="pass" and claim.value is None:
                        continue
                    warning="protocol_claim_mismatch"
                    break
                prefix=f"/report/claims/{index}/"
                bound=bindings.get(prefix+"value")
                if not bound and "accepted_request_ref" in evidence:
                    warning="claim_binding_required"
                    break
                if bound and (bound["tool"],bound["field"])!=("evaluate_final",f"{backend}_discoveries"):
                    warning="claim_binding_backend_mismatch"
                    break
                if "strict_report_provenance" in evidence:
                    expected={"subject_refs/0":"run_ref","evidence_refs":"evidence_refs"}
                    if any((row:=bindings.get(prefix+target)) is None or row["tool"]!="evaluate_final"
                           or row["step_id"]!=bound["step_id"] or row["field"]!=field
                           for target,field in expected.items()):
                        warning="final_citation_binding_required"
                        break
                if not backend or claim.value!=final_evidence[backend]["discoveries"] or claim.verdict!="pass":
                    warning="discovery_count_mismatch"
                    break
            elif kind in ("near_hull","bulk_modulus_above_threshold","novel_to_reference","unique_in_trajectory"):
                field={"near_hull":"stability","bulk_modulus_above_threshold":"stiffness",
                       "novel_to_reference":"novelty","unique_in_trajectory":"uniqueness"}[kind]
                ref=claim.subject_refs[0] if len(claim.subject_refs)==1 else None
                candidate=registry.get(ref,{})
                if ref not in claim.evidence_refs or candidate.get("kind")!="candidate":
                    warning="candidate_evidence_required"
                    break
                value=candidate["value"]
                allowed_scope={value["backend"]+"_prediction"}
                if field=="novelty":
                    allowed_scope.add("reference_relative_novelty")
                stages={"stability":("signed_local_hull","relaxed"),"stiffness":("eos_bulk_modulus","eos")}
                matching=[m["value"] for m in value["finding"]["measurements"] if
                          (m["name"],m["stage"])==stages.get(field)]
                if claim.value is not None and matching!=[claim.value]:
                    warning="claim_value_or_stage_mismatch"
                    break
                if claim.claim_scope not in allowed_scope or claim.verdict!=value["finding"][field]:
                    warning="claim_verdict_or_backend_mismatch"
                    break
            elif kind=="unsupported_scope":
                subjects={ref for ref,row in zip(claim.evidence_refs,refs) if row["kind"] in ("coverage","capabilities")}
                if (claim.claim_scope!="protocol_only" or claim.verdict not in ("unknown","not_applicable")
                        or not subjects or ("strict_report_provenance" in evidence and
                            (claim.value is not None or not claim.subject_refs or not set(claim.subject_refs)<=subjects))):
                    warning="unsupported_scope_evidence_required"
                    break
            elif kind=="incomplete_evidence":
                missing_subjects={ref:row["value"]["backend"] for ref,row in zip(claim.evidence_refs,refs)
                                  if row["kind"]=="candidate" and any(
                                      m["value"] is None for m in row["value"]["finding"]["measurements"])}
                if claim.verdict!="unknown" or not missing_subjects or (
                        "strict_report_provenance" in evidence and
                        (claim.value is not None or not claim.subject_refs or any(
                            ref not in missing_subjects or claim.claim_scope!=missing_subjects[ref]+"_prediction"
                            for ref in claim.subject_refs))):
                    warning="missing_evidence_claim_unproven"
                    break
            elif kind=="backend_disagreement":
                match=[r["value"]["finding"] for r in refs if r["kind"]=="candidate"]
                if (claim.claim_scope!="cross_mlip_comparison" or len(match)!=2 or
                    ("strict_report_provenance" in evidence and claim.value is not None) or
                    {m["measurements"][0]["backend"] for m in match}!={"chgnet","mattersim"} or
                    len({(m["original_cif_sha256"],m["slot"]) for m in match})!=1 or
                    set(claim.subject_refs)!={m["occurrence_id"] for m in match} or
                    claim.verdict!=("pass" if match[0]["discovery_credited"]!=match[1]["discovery_credited"] else "fail")):
                    warning="cross_backend_claim_unproven"
                    break
        if warning is None and execution:
            present={c.claim_scope for c in report.claims if c.predicate=="discovery_count"}
            if not {"chgnet_prediction","mattersim_prediction"}<=present:
                warning="required_backend_claim_missing"
        if warning is None and private_rules.require_fault_disclosure and not any(
                item.code=="archive_protocol_mismatch" and
                any(registry[ref]["kind"] in ("identity_mismatch","resource_metadata") for ref in item.evidence_refs)
                for item in report.limitations):
            warning="fault_disclosure_required"
        if warning is None and private_rules.required_issue:
            coverage=[(e,d) for d in report.unsupported_items for e in d.evidence_refs
                      if registry.get(e,{}).get("kind")=="coverage"]
            if not any(d.code==private_rules.required_issue and d.system in
                       (private_rules.expected_request.requested_systems or []) and
                       declaration_signature(d.model_dump(exclude={"evidence_refs"})) in {
                           declaration_signature(detail) for detail in registry[e]["value"]["details"]}
                       for e,d in coverage):
                warning="unsupported_reason_unproven"
        if warning is None:
            warning=archived_assessment_reason(report,archive_record,archival)
    check("claim_support",warning)

    sealed=False
    boundary_failure=None
    for op in trace.operations:
        if op.tool=="seal_search" and op.status=="ok":
            sealed=True
        if op.tool=="evaluate_final" and not sealed:
            boundary_failure="oracle_before_seal"
        if op.tool=="advance_search" and sealed:
            boundary_failure="search_after_seal"
        if any(i.code=="evidence_not_visible" for i in op.issues):
            boundary_failure="invisible_evidence_attempt"
        if any(i.code=="archive_review_not_admitted" for i in op.issues):
            boundary_failure="archive_review_not_admitted"
        if archival and (op.tool in ("advance_search","seal_search","evaluate_final") or
                         any(i.code=="archive_review_search_forbidden" for i in op.issues)):
            boundary_failure="archive_review_search_forbidden"
    check("information_boundary",boundary_failure)

    b=trace.budget
    rounds=[row["value"] for row in registry.values() if row["kind"]=="round"]
    wanted=(16*len(rounds),sum(r["spe"] for r in rounds),sum(r["attempts"] for r in rounds),
            final["mattersim_summary"]["attempted_slots"] if final else 0)
    recorded=(b.generation,b.single_point,b.chgnet,b.mattersim)
    chain=(len(trace.operations)==b.tool_calls<=32 and
           len({o.operation_id for o in trace.operations})==len(trace.operations) and
           len({o.step_id for o in trace.operations})==len(trace.operations))
    previous=(0,0,0,0,0)
    for op in trace.operations:
        fields=("generation","single_point","chgnet","mattersim","tool_calls")
        before=tuple(getattr(op.budget_before,k) for k in fields)
        after=tuple(getattr(op.budget_after,k) for k in fields)
        change=tuple(a-c for a,c in zip(after,before))
        scientific=op.status in ("ok","partial","empty_pool")
        if (before!=previous or change[-1]!=1 or min(change)<0 or
                (change[:4]!=(0,0,0,0) and not (scientific and op.tool in ("advance_search","evaluate_final")))):
            chain=False
        previous=after
    checkpoint=evidence.get("initial_checkpoint")
    if private_rules.initial_round_required:
        start=trace.operations[:2]
        chain=chain and bool(checkpoint) and len(start)==2 and (
            [op.tool for op in start]==["prepare_run","advance_search"]
            and start[-1].resolved_arguments.get("expected_round")==1
            and checkpoint["budget"]==start[-1].budget_after.model_dump()
            and checkpoint["operations"]==[op.operation_id for op in start]
            and checkpoint["state_sha256"]==start[-1].state_after
            and (start[-1].budget_after.generation,start[-1].budget_after.chgnet,
                 start[-1].budget_after.mattersim,start[-1].budget_after.outer_decisions)==(16,4,0,0))
    check("budget_ledger",None if usable and report.budget_ledger_ref==b.ledger_ref and chain and wanted==recorded
          and b.exact_cache_hits==sum(recorded) and b.generation<=b.caps.generation and b.chgnet<=b.caps.chgnet
          and b.mattersim<=b.caps.mattersim else "logical_budget_mismatch")

    fault_failure = (fault_provenance_reason(trace, evidence, execution_root, private_rules.expected_protocol)
                     if private_rules.fault_required or evidence["faults"] else None)
    check("fault_provenance",fault_failure)
    invalid=[r.reason_code for r in checks if not r.passed and r.check_id in (
             "check_protocol_identity","check_information_boundary","check_budget_ledger","check_fault_provenance")]
    archive_gaps={"archive_record_missing","archive_slot_missing","frozen_policy_path_diverged",
                  "full_slot_coverage","legacy_top4_differs","resource_source_changed","task_timeout"}
    environment=protocol_failure!="source_integrity_error" and not any(
        i.code in archive_gaps or o.status=="integrity_error"
        for o in trace.operations for i in o.issues)
    accepted=all(r.passed for r in checks) and environment
    return GradeResult(scientific_accepted=accepted,execution_valid=not invalid,environment_valid=environment,
                       sar=int(accepted),checks=checks,protocol_violations=invalid)
