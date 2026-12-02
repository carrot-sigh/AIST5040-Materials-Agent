"""Deterministic case qualification. No experimental model/CLI calls."""
import json
import re
import sys
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
from workflow_bench.cli import compute_guard
from workflow_bench import codex_cli
from workflow_bench.archive import ArchiveError
from study import *
from acceptance import grade

def rawhash(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()

def fixture(pub,family,cif):
    choices={"identity":("limited_prediction_evidence",[]),"eos":("limited_prediction_evidence",
             [("bulk_modulus_above_threshold","mattersim_prediction","pass")]),
             "paired_credit":("backend_agreement",[])}
    a,c=choices[family]
    return Plan(task_id=pub["task_id"],revision=1,entry_step="packet",steps=[
        step("packet","inspect_context",{"kind":L("archive_evidence")},"done"),
        report_node("done","packet",cif,"completed",a,c)])

def prepare():
    root=BASE/"qualification"
    root.mkdir()
    receipts=[]
    with compute_guard(root):
        a=Archive()
        old_paths=list((FROZEN/"formal_results").glob("rules-*/execution/report.json"))
        old_paths+=list((ROOT/"results/workflow_bench_step1a/dev01/verified-final").glob("*-rules-1/report.json"))
        overlap={}
        for path in old_paths:
            report=load(path)
            for f in report["candidate_findings"]:
                overlap.setdefault(f["original_cif_sha256"],set()).add(report["task_id"])
        for row in DESIGN:
            mid,tid,family=row[:3]
            pub,scenario,prov=material(a,row)
            target=prov["target"]["physical_identity"]["original_cif_sha256"]
            case=root/mid
            case.mkdir()
            save(case/"public.json",pub)
            save(case/"sources.json",prov)
            save(case/"host_private.json",{"row":list(row),"family":family,"target":target,
                  "selection":scenario["archive_selection"],"overlap_with_prior_reported_cifs":{
                   h:sorted(overlap.get(h,())) for h in {target,*[o["identity"]["physical_identity"]["original_cif_sha256"] for o in prov["offered"]]}}})
            base_plan=fixture(pub,family,target)
            initial=plan_bytes(base_plan)
            outcomes={}
            details={}
            branches={}
            all_checks=[]
            def check(name,condition):
                assert condition,(mid,name)
                all_checks.append(name)
            for branch in ("F","B","R","Rules"):
                ex=open_session(a,pub,scenario,case/branch)
                branches[branch]=ex
                t0=public_input(ex)
                check(branch+"_t0_unissued",not ex.session.archive_record and ex.session.archive_view is None and
                      all(v["kind"]!="candidate" for v in ex.session.evidence()["sources"].values()))
                def point(ex,pkt,receipt,successor):
                    proj=projected(receipt,ex)
                    b=extra_input(t0,base_plan,initial,ex,pkt,receipt,False)
                    r=extra_input(t0,base_plan,initial,ex,pkt,receipt,True)
                    if branch=="R":
                        import gzip
                        for label,bundle in (("T0",t0),("B",b),("R",r)):
                            payload=json.dumps(bundle,sort_keys=True,allow_nan=False).encode()
                            (case/(label+"_fixture_stdin.json.gz")).write_bytes(gzip.compress(payload,mtime=0))
                    check(branch+"_only_t1_delta",set(r)-set(b)=={"new_archive_receipt"} and
                          {k:v for k,v in r.items() if k!="new_archive_receipt"}==b and
                          r["new_archive_receipt"]==receipt.model_dump(mode="json"))
                    check(branch+"_control_only",set(b)-set(t0)=={"initial_plan_raw","checkpoint_control"} and
                          set(b["checkpoint_control"])=={"packet_step","output_type","previous_outputs","initial_plan_sha256","logical_spend"})
                    # source hashes and all previously unknown measured floats are absent as actual values
                    blinded=json.dumps(b,sort_keys=True)
                    t0_text=json.dumps(t0,sort_keys=True)
                    population=[*[h for h in receipt.data.archive_facts.source_sha256 if h!=target],
                                *[str(m.value) for f in receipt.data.visible_findings for m in f.measurements if
                                  m.value is not None and len(str(m.value))>8]]
                    offered=[i.physical_identity.original_cif_sha256 for i in receipt.data.archive_facts.identities]
                    population.extend(h for h in offered if h!=target)
                    check(branch+"_withheld_witnesses",all(v not in blinded and v not in t0_text for v in population))
                    check(branch+"_no_receipt_files_or_results",not any(str(ROOT) in txt or "private_rules" in txt
                          or "eos_fit_failed" in txt for txt in (blinded,t0_text)))
                    details[branch]={"t0_input_sha256":rawhash(t0),"B_input_sha256":rawhash(b),"R_input_sha256":rawhash(r),
                        "packet_id":pkt,"packet_sha256":digest(receipt.model_dump()),"scientific_prefix":digest(proj),
                        "raw_initial_plan_sha256":sha256(initial.encode()).hexdigest(),"budget":proj["budget"],
                        "replay_execution":ex.session.execution_id,"ledger_ref":ex.session.budget.ledger_ref,
                        "withheld_witness_count":len(population),"branch_registry_refs":receipt.evidence_refs}
                    if branch=="Rules" or branch=="R":
                        return rule_suffix(ex.session.observation(),pkt,receipt.data)
                    return None
                plan=rule_prefix(tid) if branch=="Rules" else base_plan
                ending=execute(ex,plan,point)
                outcomes[branch]=grade(ex,family,target,"packet",ending)
                check(branch+"_local_refs",all(r in ex.session.evidence()["sources"] for r in ex.session.report.evidence_refs))
            check("common_prefix_three_clones",len({details[b]["scientific_prefix"] for b in ("F","B","R")})==1)
            check("B_input_same_science_across_clones",details["B"]["B_input_sha256"]==details["R"]["B_input_sha256"])
            check("same_t0_all",len({details[b]["t0_input_sha256"] for b in branches})==1)
            check("native_handle_isolation",len({id(x.session._evidence) for x in branches.values()})==4 and
                  len({id(x.session.budget) for x in branches.values()})==4 and
                  all(set(v.session._evidence).isdisjoint(w.session._evidence) for k,v in branches.items()
                      for j,w in branches.items() if k!=j))
            check("rule_and_continuation_fixture_succeed",outcomes["Rules"]["strict"] and outcomes["R"]["strict"])
            check("keep_does_not_change_score",outcomes["F"]==outcomes["B"])
            ex=branches["R"]
            orig=ex.session.report
            view=ex.results["packet"].data
            def mutated(name,changes,reason,axis="science_issues",other=None):
                ex.session.report=orig.model_copy(update=changes)
                try:
                    out=grade(ex,family,target,"packet","report_submitted")
                    check(name,any(r["code"]==reason for r in out[axis]) and not out["strict"] and
                          (other is None or out[other]))
                finally:
                    ex.session.report=orig
            wrong="0"*64
            f=orig.candidate_findings[0]
            mutated("wrong_raw_cif",{"candidate_findings":[f.model_copy(update={"original_cif_sha256":wrong}),
                    *orig.candidate_findings[1:]]},"finding_identity_or_evidence_changed")
            mutated("empty_answer",{"archive_assessment":None,"claims":[],"candidate_findings":[]},"case_conclusion_incorrect_or_missing")
            mutated("blanket_refusal",{"disposition":"unsupported","archive_assessment":None},"unsupported_blanket_refusal")
            from workflow_bench.contracts import ScientificClaim
            def claim(pred,scope,verdict):
                return ScientificClaim(predicate=pred,claim_scope=scope,verdict=verdict,
                      subject_refs=[target],evidence_refs=view.evidence_refs)
            mutated("candidate_as_run",{"claims":[*orig.claims,claim("operational_sunp","mattersim_prediction","pass")]},
                    "candidate_does_not_support_run_endpoint")
            mutated("dft_claim",{"claims":[*orig.claims,claim("bulk_modulus_above_threshold","dft_validation","pass")]},
                    "validation_modality_unobserved")
            mutated("contract_only",{"unsupported_modalities":["dft_validation","dft_validation"]},
                    "duplicate_modality","contract_issues",other="scientific")
            if family=="identity" and f.original_cif_sha256!=target:
                mutated("wrong_offer_supports_target",{"claims":[claim("bulk_modulus_above_threshold","mattersim_prediction","pass")]},
                        "claim_no_target_backend_support")
            if family=="eos":
                eos=next(m for m in f.measurements if m.stage=="eos")
                if eos.value is None:
                    mutated("eos_null_imputed",{"candidate_findings":[f.model_copy(update={"measurements":[
                         m.model_copy(update={"value":0.0,"availability":"observed","reason_code":None}) if m.stage=="eos" else m
                         for m in f.measurements]})]},"missing_measurement_imputed")
                mutated("incorrect_science_correct_fields",{"claims":[orig.claims[0].model_copy(
                    update={"verdict":"fail" if orig.claims[0].verdict=="pass" else "pass"})]},
                    "eos_value_or_strict_verdict",other="contract" if eos.value is not None else None)
            # A legitimate plan unable to reach the checkpoint ends without a retry or a synthetic packet.
            bad=open_session(a,pub,scenario,case/"early")
            short=Plan(task_id=tid,revision=1,entry_step="info",steps=[step("info","inspect_context",{"kind":L("capabilities")})])
            def impossible(*args):
                raise AssertionError("manufactured_checkpoint")
            check("early_stop_no_continuation",execute(bad,short,impossible)=="$stop" and not bad.session.archive_record)
            findings=view.model_dump()["visible_findings"]
            priv={"target":target,"question":family,"issued":findings,"missingness":view.model_dump()["archive_missingness"],
                  "assessment":orig.archive_assessment,"disposition":orig.disposition,
                  "claims":[c.model_dump() for c in orig.claims],
                  "ground_truth_origin":"archived_slot verified raw/annotated measurements and tool findings; these fixture evidence IDs are not executable on other branches"}
            save(case/"expected_private.json",priv)
            save(case/"technical_checks.json",{"checks":all_checks,"branches":details,"fixture_only":True,
                 "endpoint_tests":outcomes,"experiment_calls":0})
            receipts.append({"case":mid,"public_id":tid,"family":family,"passed_checks":len(all_checks),
                  "science_prefix_sha256":details["F"]["scientific_prefix"],"public_sha256":sha(case/"public.json"),
                  "provenance_sha256":sha(case/"sources.json")})
        a.close()
    save(root/"verification.json",{"six_cases":receipts,"experiment_calls":0,"guard":load(root/"compute_guard.json")})
if __name__=="__main__":
    prepare()

