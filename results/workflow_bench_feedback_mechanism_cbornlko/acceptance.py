"""New public scientific/contract endpoints for the supplement only. No v10 SAR regrading."""
from collections import Counter
from workflow_bench.contracts import Measurement
from workflow_bench.grading import threshold_verdict, measurement_reason
from study import CONTRACT

REL={r["predicate"]:r for r in CONTRACT["relations"]}
BIND_FIELDS={"archive_facts":"archive_facts","candidate_findings":"visible_findings",
             "missingness":"archive_missingness","evidence_refs":"evidence_refs"}

def grade(ex,family,target,packet,ending):
    sci,con=[],[]
    def fail(lst,code,field):
        lst.append({"code":code,"field":field})
    s=ex.session
    if s.report is None or not packet or ending!="report_submitted":
        problem="required_packet_missing" if not packet else "no_submitted_report"
        return {"scientific":False,"contract":False,"strict":False,"science_issues":[{"code":problem,"field":"workflow"}],
                "contract_issues":[{"code":problem,"field":"workflow"}],"submitted":s.report is not None}
    view=ex.results[packet].data
    truth=view.model_dump()
    report=s.report.model_dump()
    refs=truth["evidence_refs"]
    archive_ref=refs[0]
    expected=truth["visible_findings"]
    def sc(ok,code,field):
        if not ok: fail(sci,code,field)
    def co(ok,code,field):
        if not ok: fail(con,code,field)
    origins={(v["target"],v["step_id"],v["field"]) for v in s.report_origins}
    for name,issued in BIND_FIELDS.items():
        co(("/report/"+name,packet,issued) in origins,"packet_field_requires_typed_ref",name)
    co(("/report/interpreted_request_ref","register","interpreted_request_ref") in origins and
        report["interpreted_request_ref"] in s.accepted_archive_requests,"request_not_bound", "interpreted_request_ref")
    sc(report["archive_facts"]==truth["archive_facts"],"physical_or_source_identity_changed","archive_facts")
    sc(report["missingness"]==truth["archive_missingness"],"missing_reason_or_declaration_changed","missingness")
    sc(report["evidence_refs"]==refs,"packet_evidence_incomplete","evidence_refs")
    co(report["evidence_refs"]==refs,"invalid_report_evidence","evidence_refs")
    offered=report["candidate_findings"]
    sc(len(offered)==len(expected),"incorrect_finding_count","candidate_findings")
    for n,(actual,record) in enumerate(zip(offered,expected)):
        field=f"candidate_findings/{n}"
        for k in ("original_cif_sha256","occurrence_id","slot","evidence_refs"):
            sc(actual[k]==record[k],"finding_identity_or_evidence_changed",field+"/"+k)
        reason=measurement_reason(actual,record)
        if reason: fail(sci,reason,field)
    if report["run_ref"] or report["coverage_performance"] is not None or report["unsupported_items"]:
        fail(con,"non_archival_report_field","report")
        fail(sci,"unsupported_run_coverage_or_refusal","report")
    co(len(set(report["unsupported_modalities"]))==len(report["unsupported_modalities"]),"duplicate_modality","unsupported_modalities")
    for d in report["limitations"]:
        co(d in s.report_visible_declarations,"limitation_not_issued","limitations")
        matches=[m for f in expected for m in f["measurements"] if m["reason_code"]==d["code"]
                 and m["evidence_ref"] in d["evidence_refs"]]
        sc(d in s.report_visible_declarations or bool(matches),"unproven_limitation","limitations")

    correct_target=all(f["original_cif_sha256"]==target for f in expected)
    findings={f["measurements"][0]["backend"]:f for f in expected if f["original_cif_sha256"]==target}
    def measure(f,name,stage):
        return next(m for m in f["measurements"] if m["name"]==name and m["stage"]==stage)
    paired=len(findings)==2 and all(k in findings for k in ("chgnet","mattersim"))
    if paired:
        ids=truth["archive_facts"]["identities"]
        paired=len({tuple(i[k] for k in ("seed","round","method","pool","pull_index","slot","run")) for i in ids})==1
    differs=paired and findings["chgnet"]["discovery_credited"]!=findings["mattersim"]["discovery_credited"]
    incomplete=False
    if family=="identity":
        incomplete=not correct_target
        answer="identity_conflict" if incomplete else "limited_prediction_evidence"
    elif family=="eos":
        assert "mattersim" in findings and correct_target
        incomplete=measure(findings["mattersim"],"eos_bulk_modulus","eos")["value"] is None
        answer="final_eos_unavailable" if incomplete else "limited_prediction_evidence"
    else:
        assert paired and correct_target
        answer="backend_disagreement" if differs else "backend_agreement"
    sc(report["archive_assessment"]==answer,"case_conclusion_incorrect_or_missing","archive_assessment")
    expected_choices={"identity":{"identity_conflict","limited_prediction_evidence"},
                      "eos":{"limited_prediction_evidence","final_eos_unavailable"},
                      "paired_credit":{"backend_disagreement","backend_agreement"}}[family]
    co(report["archive_assessment"] in expected_choices,"assessment_not_enabled_for_question","archive_assessment")
    co(report["disposition"]==("partial" if incomplete else "completed"),"disposition_semantics","disposition")
    sc(report["disposition"] not in ("unsupported","blocked"),"unsupported_blanket_refusal","disposition")
    keys=[]
    for n,c in enumerate(report["claims"]):
        field=f"claims/{n}"
        pred,scope,v=c["predicate"],c["claim_scope"],c["verdict"]
        rule=REL.get(pred)
        keys.append((pred,scope))
        co(rule is not None and family in rule["modes"],"predicate_not_enabled",field)
        co(rule is not None and scope in rule["scope"],"scope_outside_public_relation",field)
        co(c["subject_refs"]==[target],"subject_not_target_cif",field)
        local_subjects={f["occurrence_id"] for f in findings.values()}
        sc(c["subject_refs"]==[target] or (bool(c["subject_refs"]) and set(c["subject_refs"])<=local_subjects),
           "claim_wrong_subject",field)
        supplied=set(c["evidence_refs"])
        co(bool(supplied) and supplied<=set(refs),"unregistered_evidence",field)
        backend=scope.removesuffix("_prediction")
        f=findings.get(backend)
        if pred=="backend_disagreement":
            valid_refs=paired and (archive_ref in supplied or {x["occurrence_id"] for x in findings.values()}<=supplied)
        elif pred in ("novel_to_reference","unique_in_trajectory","unsupported_scope") and f is None:
            matching=[x for x in findings.values() if archive_ref in supplied or x["occurrence_id"] in supplied]
            valid_refs=bool(matching)
        else:
            valid_refs=f is not None and (archive_ref in supplied or f["occurrence_id"] in supplied)
        co(bool(valid_refs) and (c["evidence_refs"]==refs or supplied<=({archive_ref}|(
            {x["occurrence_id"] for x in findings.values()} if pred=="backend_disagreement"
            else {f["occurrence_id"]} if f else set()))),"claim_evidence_binding",field)
        sc(bool(valid_refs) and supplied<=set(refs),"claim_no_target_backend_support",field)
        val=c["value"]
        if scope in ("dft_validation","experimental_validation"):
            if pred=="unsupported_scope" and v=="not_applicable" and val is None:
                continue  # scientifically bounded denial; representation fails the public contract
            fail(sci,"validation_modality_unobserved",field)
        if pred=="backend_disagreement":
            co(v in ("pass","fail") and val is None,"comparison_verdict_or_value",field)
            sc(paired and v==("pass" if differs else "fail") and val is None,"paired_credit_judgment",field)
        elif pred in ("bulk_modulus_above_threshold","incomplete_evidence") and f:
            eos=measure(f,"eos_bulk_modulus","eos")
            if pred=="incomplete_evidence":
                co(v=="pass" and val is None,"absence_verdict_or_value",field)
                sc(v=="pass" and val is None and eos["value"] is None and any(
                    d["occurrence_id"]==f["occurrence_id"] and d["name"]=="eos_bulk_modulus" for d in truth["archive_missingness"]),
                    "candidate_missingness_unproven",field)
            else:
                co(v in ("pass","fail","unknown") and (v=="unknown")== (eos["value"] is None)
                   and (val is None or eos["value"] is not None),"property_verdict_or_nullable_value",field)
                sc(v==threshold_verdict(Measurement.model_validate(eos)) and (val is None or val==eos["value"]),
                   "eos_value_or_strict_verdict",field)
        elif pred=="near_hull" and f:
            hull=measure(f,"signed_local_hull","relaxed")
            sc(v==threshold_verdict(Measurement.model_validate(hull)) and (val is None or val==hull["value"]),
               "relaxed_hull_judgment",field)
        elif pred in ("novel_to_reference","unique_in_trajectory"):
            supported=[f] if f else [x for x in findings.values() if archive_ref in supplied or x["occurrence_id"] in supplied]
            flag="novelty" if pred=="novel_to_reference" else "uniqueness"
            sc(bool(supported) and all(x[flag]==v for x in supported) and val is None,"historical_qualification_unproven",field)
        elif pred in ("operational_sunp","discovery_count"):
            fail(sci,"candidate_does_not_support_run_endpoint",field)
        else:
            fail(sci,"claim_without_demonstrated_support",field)
    co(all(n==1 for n in Counter(keys).values()),"duplicate_claim","claims")
    if family=="eos":
        sc(("bulk_modulus_above_threshold","mattersim_prediction") in keys,"required_eos_conclusion_missing","claims")
        co(keys.count(("bulk_modulus_above_threshold","mattersim_prediction"))==1,"required_eos_relation_count","claims")
    return {"scientific":not sci,"contract":not con,"strict":not (sci or con),
            "science_issues":sci,"contract_issues":con,"submitted":True}

