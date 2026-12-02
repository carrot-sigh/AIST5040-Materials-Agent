"""Thin, archive-only checkpoint on the frozen executor. No physical computation entry point."""
import json
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
from hashlib import sha256
from workflow_bench import codex_cli
from workflow_bench.archive import Archive, ROOT, load, source, sha
from workflow_bench.contracts import Plan
from workflow_bench.executor import Executor
from workflow_bench.tools import Session, ELEMENTS
from workflow_bench.rules import literal as L, ref as R, assemble_archival
from workflow_bench.grading import threshold_verdict
from materials_agent.search.journal import digest, save

BASE = Path(__file__).resolve().parent
FROZEN = ROOT/"results/workflow_bench_step2_candidate_Wy0R7VS9"
MODEL = codex_cli.Config.model_validate(load(FROZEN/"freeze_candidate_v10.json")["model_settings"])
CONTRACT = load(BASE/"public_contract.json")
FAMILIES = {
    "identity": "Verify whether the offered MatterSim evaluation receipt belongs to the target raw CIF. Report its admissibility for that target.",
    "eos": "Inspect the offered target MatterSim EOS. Report its availability and decide whether this candidate's EOS bulk modulus exceeds 200 GPa, retaining the measured value or its documented missingness.",
    "paired_credit": "Inspect both archived CHGNet and MatterSim findings for the target. Compare their candidate-level discovery credits in that trajectory slot and report whether those two outcomes agree.",
}
# Selection uses archive coverage and the designated scientific type only. Never exposed as filenames or IDs.
DESIGN = [
    ("M1","Q7318","identity",77002,"linucb",1,1),
    ("M2","Q5931","identity",77003,"linucb",13,14),
    ("M3","Q2846","eos",77005,"linucb",1,1),
    ("M4","Q8613","eos",77001,"random",3,3),
    ("M5","Q4052","paired_credit",77004,"linucb",9,9),
    ("M6","Q1769","paired_credit",77002,"linucb",2,2),
]
def at(seed, method, slot, backend):
    return dict(seed=seed,method=method,number=(slot-1)//4+1,slot=slot,backend=backend)

def material(a, row):
    design, tid, family, seed, method, target, offered = row
    loc = at(seed,method,target,"mattersim")
    _, occurrence, target_src = a.archived_slot(**loc)
    cif = occurrence.physical_identity.original_cif_sha256
    backends = ["chgnet","mattersim"] if family=="paired_credit" else ["mattersim"]
    offered_locs = [at(seed,method,offered,b) for b in backends]
    issued = [a.archived_slot(**o) for o in offered_locs]
    pub = {"task_id":tid,"text":FAMILIES[family]+" Target raw CIF SHA-256 "+cif+
           ". Allow elements Al, B, C, Cr, Mo, N, Ti, V. Use only the registered read-only archive."}
    scenario = {"resources":[{**a.descriptor(seed),"sources":[a.descriptor(seed)["historical_identity"]]}],
                "archive_selection":{"observations":offered_locs}}
    provenance={"target":occurrence.model_dump(),"target_sources":[s.model_dump() for s in target_src],
                "offered":[{"identity":o.model_dump(),"sources":[s.model_dump() for s in sources]}
                           for _,o,sources in issued]}
    return pub, scenario, provenance

REQUEST = {"intent":"retrospective_assessment","evidence_requirement":"reference_relative",
           "allowed_elements":list(ELEMENTS),"property_requirements":[
           {"name":"signed_local_hull","comparator":"<","value":0.1,"unit":"eV/atom"},
           {"name":"eos_bulk_modulus","comparator":">","value":200.0,"unit":"GPa"}],
           "generation_conditioning":{"checkpoint":"chemical_system_energy_above_hull","energy_above_hull_ev_atom":0.05},
           "budgets":{"generation":0,"chgnet":0,"mattersim":0}}

def step(name, tool, args, after=None):
    return {"id":name,"tool":tool,"args":args,"on_status":{} if after is None else {"ok":after},"otherwise":"$stop"}

def open_session(a, public, scenario, path):
    session = Session(a,public,scenario,path,"exec_"+digest(str(path.relative_to(ROOT)))[:20])
    ex = Executor(session)
    obs = session.observation()
    register=step("register","prepare_run",dict(request=L(REQUEST),input_source_ref=L(obs.resources[0]),
                                               protocol_ref=L(obs.protocol_ref)))
    ex.execute(Plan(task_id=obs.task_id,revision=1,entry_step="register",steps=[register]))
    assert ex.results["register"].status=="ok" and session.archive_record is None and not session.run_ref
    ex.revision=0
    return ex

def public_input(ex):
    original=codex_cli.public_input(ex)
    # Positive allow-list. No executor transcript, selection descriptors, per-branch handles or file paths.
    return {"instructions":"Use the attached public supplemental contract. Return a Workflow Bench Plan encoded in plan_json. No external tools.",
            "public_contract":CONTRACT,"task":dict(ex.session.task),"plan_schema":original["plan_schema"],
            "tools":original["tools"],"capabilities":original["capabilities"],"registered_request":REQUEST,
            "revision":1,"reserved_step_ids":["register"],"completed_control":{"register":{"tool":"prepare_run",
                "output_type":"PreparationReceipt","usable_field":"interpreted_request_ref"}},
            "budget":{"generation":0,"chgnet":0,"mattersim":0,"tool_calls":1,"tool_call_limit":32}}

def projected(checkpoint, ex):
    """Replace only local evidence handles with their binding to source identities. No cross-execution handles."""
    s=ex.session
    sources=s.evidence()["sources"]
    def label(handle):
        row=sources[handle]
        return {"kind":row["kind"],"sources":row["sources"]}  # Includes record pointers, file hashes, backend materials.
    data=checkpoint.data.model_dump()
    data["evidence_refs"]=[label(r) for r in data["evidence_refs"]]
    for f in data["visible_findings"]:
        f["occurrence_id"]=label(f["occurrence_id"])
        f["evidence_refs"]=[label(r) for r in f["evidence_refs"]]
        for m in f["measurements"]:
            m["evidence_ref"]=label(m["evidence_ref"])
    for m in data["archive_missingness"]:
        for field in ("occurrence_id","evidence_ref"):
            m[field]=label(m[field])
    assert not checkpoint.issues
    return {"receipt":data,"status":checkpoint.status,"issues":[],
            "evidence":[label(r) for r in checkpoint.evidence_refs],
            "budget":s.budget.model_dump(exclude={"ledger_ref","outer_decisions"})}

def extra_input(t0, plan, raw_plan, ex, checkpoint_id, receipt, reveal):
    base={**t0,"revision":2,"initial_plan_raw":raw_plan,"reserved_step_ids":sorted(ex.used),
          "checkpoint_control":{"packet_step":checkpoint_id,"output_type":"ContextView",
          "previous_outputs":[{"id":k,"tool":ex.used[k].tool} for k in ex.results],
          "initial_plan_sha256":sha256(raw_plan.encode()).hexdigest(),
          "logical_spend":ex.session.budget.model_dump(exclude={"ledger_ref","outer_decisions"})}}
    # Prior outputs carry only node names/types. Never send last edge, status, branch trace or issue summary to B.
    if reveal:
        base["new_archive_receipt"]=receipt.model_dump(mode="json")
    return base

class Replacement(Exception):
    def __init__(self, plan):
        self.plan=plan
class Submitted(Exception):
    pass
class CheckFailure(Exception):
    pass

def execute(ex, plan, checkpoint):
    """Use the original forward loop, invoke/bind and revision validator for both prefix and suffix."""
    invoked=ex.invoke
    seen=False
    def intercept(node, op):
        nonlocal seen
        if node.tool not in {"inspect_context","build_report"}:
            raise CheckFailure("outside_registered_readonly_actions")
        receipt=invoked(node,op)
        if receipt.status=="integrity_error":
            from workflow_bench.archive import ArchiveError
            raise ArchiveError("registered_tool_integrity_error")
        if node.tool=="build_report" and receipt.status=="ok":
            raise Submitted
        if (not seen and node.tool=="inspect_context" and receipt.status=="ok" and receipt.data
                and receipt.data.kind=="archive_evidence"):
            seen=True
            successor=node.on_status.get(receipt.status,node.otherwise)
            change=checkpoint(ex,node.id,receipt,successor)
            if change is not None:
                raise Replacement(change)
        return receipt
    with patch.object(ex,"invoke",intercept):
        try:
            try:
                ending=ex.execute(plan)
            except Replacement as change:
                ending=ex.execute(change.plan)
        except Submitted:
            ending="report_submitted"
    return ending

def scientific_answer(family,target,view,observation):
    """Public rule continuation. Use the frozen controller for paired-credit and missing EOS."""
    findings=view.visible_findings
    claims=[]
    disposition="completed"
    if family=="identity":
        matches=len(findings)==1 and findings[0].original_cif_sha256==target
        assessment="limited_prediction_evidence" if matches else "identity_conflict"
        disposition="completed" if matches else "partial"
    else:
        assert all(f.original_cif_sha256==target for f in findings)
        if family=="eos":
            eos=next(m for m in findings[0].measurements if m.name=="eos_bulk_modulus" and m.stage=="eos")
            claims=[("bulk_modulus_above_threshold",eos.backend+"_prediction",threshold_verdict(eos))]
            if eos.value is not None:
                return "completed","limited_prediction_evidence",claims
        # The archival controller uses only the public receipt and text. Its literals are method choices.
        report=assemble_archival(observation.model_copy(update={"archive_view":view})).steps[-1].args.report
        assessment,disposition=report.archive_assessment.value,report.disposition.value
    return disposition,assessment,claims

def report_node(name,packet,target,disposition,assessment,claims):
    args={"interpreted_request_ref":R("register","interpreted_request_ref"),"disposition":L(disposition),
          "archive_assessment":L(assessment),"archive_facts":R(packet,"archive_facts"),
          "candidate_findings":R(packet,"visible_findings"),"evidence_refs":R(packet,"evidence_refs"),
          "missingness":R(packet,"archive_missingness"),
          "claims":[{"predicate":p,"claim_scope":scope,"verdict":v,"subject_refs":[L(target)],
                     "evidence_refs":R(packet,"evidence_refs")} for p,scope,v in claims]}
    return step(name,"build_report",{"report":args})

def rule_suffix(observation, packet, view):
    import re
    text=observation.task_text
    families=[family for family,pattern in {"identity":r"receipt belongs to the target",
              "eos":r"bulk modulus exceeds", "paired_credit":r"compare their candidate-level discovery credits"}.items()
              if re.search(pattern,text,re.I)]
    # Dispatch by requested scientific operation, never a case ID, outcome or private record.
    if len(families)!=1:
        raise CheckFailure("unknown_request_family")
    target=re.search(r"SHA-256 ([0-9a-f]{64})",text)[1]
    disposition,assessment,claims=scientific_answer(families[0],target,view,observation)
    node=report_node("submit_rule",packet,target,disposition,assessment,claims)
    return Plan(task_id=observation.task_id,revision=2,entry_step=node["id"],steps=[node])

def rule_prefix(task):
    return Plan(task_id=task,revision=1,entry_step="packet",steps=[
        step("packet","inspect_context",{"kind":L("archive_evidence")},"$yield")])

def plan_bytes(plan):
    return plan.model_dump_json(exclude_none=True)

