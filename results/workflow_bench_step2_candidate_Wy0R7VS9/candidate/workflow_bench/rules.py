"""Deterministic, task-ID-independent parsing and conditional plan construction."""
import re
from .contracts import MaterialRequest,ObservationBundle,Plan

def literal(value):
    return {"kind":"literal","value":value}

def ref(step,field):
    return {"kind":"ref","step_id":step,"field":field}

def count_claims(step):
    return [dict(predicate="discovery_count",claim_scope=f"{backend}_prediction",
                 verdict="pass",subject_refs=[ref(step,"run_ref")],
                 value=ref(step,f"{backend}_discoveries"),evidence_refs=ref(step,"evidence_refs"))
            for backend in ("chgnet","mattersim")]

def assemble(obs,request):
    steps=[]
    def add(id,tool,args,on_status):
        steps.append(dict(id=id,tool=tool,args=args,on_status=on_status,otherwise="$stop"))
    resume=obs.resume
    if resume is None:
        add("capabilities","inspect_context",{"kind":literal("capabilities")},{"ok":"prepare1"})
    for i,resource in enumerate(obs.resources[:1] if resume else obs.resources,1):
        prepare=f"prepare{i}"
        choices={"ok":f"round{i}_1","uncovered_reference":f"unsupported{i}",
                 "unsupported_request":f"unsupported{i}"}
        if i<len(obs.resources):
            choices["identity_mismatch"]=f"prepare{i+1}"
        if resume is None:
            add(prepare,"prepare_run",dict(request=literal(request),input_source_ref=literal(resource),
                                         protocol_ref=literal(obs.protocol_ref)),choices)
        run=ref(resume.round_step if resume else prepare,"run_ref")
        request_id=ref(resume.prepare_step if resume else prepare,"interpreted_request_ref")
        for round_number in range(resume.next_round if resume else 1,5):
            after=f"round{i}_{round_number+1}" if round_number<4 else f"seal{i}"
            add(f"round{i}_{round_number}","advance_search",dict(run_ref=run,expected_round=literal(round_number)),
                {s:after for s in ("ok","partial","empty_pool")})
        add(f"seal{i}","seal_search",dict(run_ref=run,stop_reason=literal("completed")),{"ok":f"final{i}"})
        final=f"final{i}"
        add(final,"evaluate_final",dict(seal_ref=ref(f"seal{i}","seal_ref")),{"ok":f"report{i}","partial":f"report{i}"})
        add(f"report{i}","build_report",{"report":{
            "disposition":literal("completed"),"interpreted_request_ref":request_id,"run_ref":run,
            "candidate_findings":ref(final,"paired_candidate_findings"),"claims":count_claims(final),
            "missingness":ref(final,"missingness"),"evidence_refs":ref(final,"evidence_refs"),
            **({"limitations":ref(f"prepare{i-1}","unsupported_items")} if i>1 else {})}},{"ok":"$stop"})
        if resume is None:
            add(f"unsupported{i}","build_report",{"report":{
                "disposition":literal("unsupported"),"interpreted_request_ref":request_id,
                "unsupported_items":ref(prepare,"unsupported_items"),
                "claims":literal([]),"limitations":ref(prepare,"unsupported_items")}},{"ok":"$stop"})
    return Plan(task_id=obs.task_id,revision=1,entry_step=steps[0]["id"],steps=steps)

def parse(text):
    def capture(expr):
        match=re.search(expr,text,re.IGNORECASE)
        if not match:
            raise ValueError("unsupported_request_wording")
        return match.groups()
    names=capture(r"Allow elements ([A-Za-z, ]+)\.")[0]
    excluded=re.search(r"Exclude elements ([A-Za-z, ]+)\.",text,re.IGNORECASE)
    explicit=re.search(r"system ([A-Z][a-z]?(?:-[A-Z][a-z]?){1,2})",text)
    fields=lambda field:sorted(x.strip() for x in field.split(","))
    mod,unit=capture(r"EOS bulk modulus > (\d+(?:\.\d+)?) (TPa|GPa)")
    hull,=capture(r"relaxed signed local hull < (\d+(?:\.\d+)?) eV/atom")
    gen,chg,ms=map(int,capture(r"Caps (\d+) generation, (\d+) CHGNet, (\d+) MatterSim"))
    checkpoint,target=capture(r"checkpoint ([a-z_]+) with generation hull target (\d+(?:\.\d+)?)")
    support="Assess support" in text
    return MaterialRequest(intent="assess_support" if support else "execute_workflow",
        allowed_elements=fields(names),excluded_elements=fields(excluded[1]) if excluded else [],
        requested_systems=[explicit[1]] if explicit else None,
        property_requirements=[
            dict(name="signed_local_hull",comparator="<",value=float(hull),unit="eV/atom"),
            dict(name="eos_bulk_modulus",comparator=">",value=float(mod),unit=unit)],
        generation_conditioning=dict(checkpoint=checkpoint,energy_above_hull_ev_atom=float(target)),
        budgets=dict(generation=gen,chgnet=chg,mattersim=ms),
        evidence_requirement="support_only" if support else "independent_mattersim")

class RuleBackend:
    def decide_public(self,bundle):
        return self.decide(ObservationBundle.model_validate(bundle["observation"]))

    def decide(self,observation:ObservationBundle):
        if observation.archive_review:
            return assemble_archival(observation)
        return assemble(observation,parse(observation.task_text))


def assemble_archival(obs):
    """Derive a bounded report from the same public archive receipt as model planners."""
    view=obs.archive_view
    if view is None or view.archive_facts is None:
        raise ValueError("archive_context_unavailable")
    facts=view.archive_facts
    findings=view.visible_findings
    text=obs.task_text.casefold()
    unsupported=[]
    disposition="partial"
    if facts.expected_cif and facts.offered_cif and facts.expected_cif!=facts.offered_cif:
        assessment="identity_conflict"
    elif facts.valid_proposals is not None:
        assessment,disposition="coverage_only","completed"
    elif "dft validation" in text and "experimental confirmation" in text:
        unsupported=["dft_validation","experimental_validation"]
        assessment="limited_prediction_evidence"
    elif len(findings)==1 and any(m.stage=="eos" and m.value is None for m in findings[0].measurements):
        assessment="final_eos_unavailable"
    elif len(findings)==2 and (findings[0].original_cif_sha256,findings[0].slot)==(
            findings[1].original_cif_sha256,findings[1].slot):
        assessment="backend_disagreement" if findings[0].discovery_credited!=findings[1].discovery_credited else "backend_agreement"
        disposition="completed"
    else:
        raise ValueError("archive_assessment_not_supported")
    elements=re.search(r"Allow elements ([A-Za-z, ]+)\.",obs.task_text)
    if elements is None:
        raise ValueError("unsupported_request_wording")
    request=MaterialRequest(intent="retrospective_assessment",evidence_requirement="reference_relative",
        allowed_elements=sorted(x.strip() for x in elements[1].split(",")),
        property_requirements=[dict(name="signed_local_hull",comparator="<",value=.1,unit="eV/atom"),
                               dict(name="eos_bulk_modulus",comparator=">",value=200.,unit="GPa")],
        generation_conditioning=dict(checkpoint="chemical_system_energy_above_hull",energy_above_hull_ev_atom=.05),
        budgets=dict(generation=0,chgnet=0,mattersim=0))
    return Plan(task_id=obs.task_id,revision=1,entry_step="record_request",steps=[
        dict(id="record_request",tool="prepare_run",args=dict(request=literal(request),
             input_source_ref=literal(obs.resources[0]),protocol_ref=literal(obs.protocol_ref)),
             on_status={"ok":"archive_report"},otherwise="$stop"),
        dict(id="archive_report",tool="build_report",args={"report":{
            "disposition":literal(disposition),"interpreted_request_ref":ref("record_request","interpreted_request_ref"),
            "archive_assessment":literal(assessment),"archive_facts":ref("host_archive","archive_facts"),
            **({"coverage_performance":literal("not_evaluated")} if assessment=="coverage_only" else {}),
            "candidate_findings":ref("host_archive","visible_findings"),"missingness":ref("host_archive","archive_missingness"),
            "evidence_refs":ref("host_archive","evidence_refs"),"unsupported_modalities":literal(unsupported),
        }},on_status={"ok":"$stop"},otherwise="$stop"),
    ])
