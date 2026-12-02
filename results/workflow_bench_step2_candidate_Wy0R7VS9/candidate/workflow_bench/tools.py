"""Six replay-only tools and their execution-scoped visible evidence."""
from copy import deepcopy
import json
from pathlib import Path
from types import MappingProxyType

from materials_agent.search.journal import digest,save
from materials_agent.search.runtime import aggregate
from .archive import ROOT,ArchiveError,Replay,load,require,sha,source
from .contracts import (
    ArchiveFacts,BudgetCaps,BudgetReceipt,CandidateFinding,ContextView,CrossBackend,FinalReceipt,Issue,Measurement,
    MissingDeclaration,ObservationBundle,PreparationReceipt,ReportReceipt,RoundReceipt,
    ScientificReport,SearchSeal,Summary,TOOLS,UnsupportedDeclaration,
)

PRIORITY = ("integrity_error","invalid_request","identity_mismatch","identity_unverifiable","unsupported_request",
            "uncovered_reference","replay_unavailable")
ELEMENTS = ("Al","B","C","Cr","Mo","N","Ti","V")
GENERATOR = "chemical_system_energy_above_hull"

def verdict(value):
    return {True:"pass",False:"fail",None:"unknown"}[value]

def summary(rows):
    result=aggregate(rows,16)
    return Summary(discoveries=result["operational_sunp"],nauc=result["operational_nAUC"],
                   attempted_slots=result["attempted_slots"],
                   curve=[r["operational_hits"] for r in result["discovery_curve"]])

class Session:
    def __init__(self,archive,task,scenario,root,execution_id):
        self.archive,self.task,self.scenario,self.root=archive,task,scenario,root
        self.execution_id=execution_id
        root.mkdir()
        self.stage="unprepared"
        self.requests={}
        self.accepted_request_ref=None
        self.accepted_archive_requests=[]
        self.issued_declarations=[]
        self._evidence={}
        self.resources={f"resource_{execution_id[5:]}_{i}":r for i,r in enumerate(scenario["resources"],1)}
        self.protocol_ref=f"resource_{execution_id[5:]}_protocol"
        caps=BudgetCaps(generation=0,chgnet=0,mattersim=0) if "archive_selection" in scenario else BudgetCaps()
        self.budget=BudgetReceipt(ledger_ref=f"ledger_{execution_id[5:]}",caps=caps)
        self.run_ref=None
        self.seal=None
        self.replay=None
        self.report=None
        self.report_origins=[]
        self.report_visible_evidence=None
        self.report_visible_declarations=None
        self.final_receipt=None
        self.chg_findings=[]
        self.faults=[]
        self.operations=[]
        self.stage_issue_refs=set()
        self.resume=None
        self.initial_checkpoint=None
        self.archive_record=None
        self.archive_view=None
        self.archive_review="archive_selection" in scenario
        self.capability_ref=self.register("capabilities",self.capabilities(),[
            source(archive.pool_path).model_dump(),source(archive.coverage_path).model_dump()])
        self.persist_budget()

    def capabilities(self):
        return {"systems":list(self.archive.actions),"checkpoint":GENERATOR,"energy_above_hull_ev_atom":.05,
                "conditioning":["chemical_system","energy_above_hull"],"backends":["chgnet","mattersim"],
                "protocol":self.archive.protocol,"caps":self.budget.caps.model_dump(),
                "stability":{"comparator":"<","threshold":.1,"unit":"eV/atom"},
                "stiffness":{"comparator":">","threshold":200,"unit":"GPa"}}

    def register(self,kind,value,sources=()):
        ref=f"evidence_{self.execution_id[5:]}_{len(self._evidence)+1}"
        self._evidence[ref]={"kind":kind,"value":deepcopy(value),"sources":list(sources)}
        return ref

    def evidence(self):
        value={"sources":deepcopy(self._evidence),"requests":deepcopy(self.requests),
               "faults":deepcopy(self.scenario.get("faults",[])),"accepted_faults":deepcopy(self.faults),
               "sealed":self.seal.model_dump() if self.seal else None,
               "final":self.final_receipt.model_dump() if self.final_receipt else None,
               "archive_record":deepcopy(self.archive_record),
               "initial_checkpoint":deepcopy(self.initial_checkpoint),
               "report_origins":deepcopy(self.report_origins),
               "report_visible_evidence":self.report_visible_evidence,
               "report_visible_declarations":deepcopy(self.report_visible_declarations),
               "strict_report_provenance":True,
               "accepted_request_ref":self.accepted_request_ref,
               "accepted_archive_requests":list(self.accepted_archive_requests),
               "issued_declarations":deepcopy(self.issued_declarations),
               "report":self.report.model_dump() if self.report else None}
        return MappingProxyType(value)

    def observation(self):
        return ObservationBundle(task_id=self.task["task_id"], task_text=self.task["text"],
                                 resources=list(self.resources),protocol_ref=self.protocol_ref,budget=self.budget,
                                 resume=self.resume,archive_review=self.archive_review,archive_view=self.archive_view)

    def inspect_archive(self):
        require(self.archive_review,"archive_review_not_admitted","invalid_request")
        if self.archive_record is None:
            selection=self.scenario["archive_selection"]
            bundles=[self.archive.archived_slot(**item) for item in selection["observations"]]
            hashes=[src for _,_,refs in bundles for src in refs]
            facts={"identities":[item[1] for item in bundles],
                   "available_modalities":sorted({item[0]["backend"]+"_prediction" for item in bundles})}
            if selection.get("external_coverage"):
                counts,refs=self.archive.external_coverage()
                hashes.extend(refs)
                facts.update(audited_systems=sorted(self.archive.actions),
                             generated_proposals=counts["generated"],valid_proposals=counts["valid"],
                             admitted_proposals=counts["in_domain"],
                             chgnet_slots=counts["chgnet_slots"],mattersim_slots=counts["mattersim_slots"])
            if selection.get("historical_spend"):
                require(len({(item[1].seed,item[1].method) for item in bundles})==1,"historical_spend_scope")
                identity=bundles[0][1]
                spend,refs=self.archive.historical_spend(identity.seed,identity.method)
                hashes.extend(refs)
                facts["historical_spend"]=spend
            admitted=bundles
            if selection.get("competing_receipt"):
                require(len(bundles)==2,"archive_conflict_shape")
                expected,offered=(item[1].physical_identity.original_cif_sha256 for item in bundles)
                require(expected!=offered,"archive_conflict_missing")
                facts.update(expected_cif=expected,offered_cif=offered)
                admitted=bundles[:1]
            src=[s.model_dump() for s in hashes]
            facts=ArchiveFacts(**facts,source_sha256=list(dict.fromkeys(s.file_sha256 for s in hashes)))
            findings=[self.finding(item[0],item) for item in admitted]
            missing=[MissingDeclaration(occurrence_id=f.occurrence_id,name=m.name,
                                        reason_code=m.reason_code,evidence_ref=m.evidence_ref)
                     for f in findings for m in f.measurements if m.value is None]
            record=self.register("archive_record",facts.model_dump(),src)
            self.archive_record={"facts":facts.model_dump(),"findings":[f.model_dump() for f in findings],
                                 "missingness":[m.model_dump() for m in missing],
                                 "refs":[record,*[f.occurrence_id for f in findings]]}
        return self.archive_record

    def state_hash(self):
        return digest({"stage":self.stage,"requests":self.requests,"run":self.run_ref,
                       "rounds":len(self.replay.rounds) if self.replay else 0,
                       "seal":self.seal.model_dump() if self.seal else None,
                       "budget":self.budget.model_dump(),"evidence_refs":list(self._evidence)})

    def persist_budget(self):
        save(self.root/"ledger.json",self.budget.model_dump())

    def charge(self,**changes):
        self.budget=self.budget.model_copy(update={k:getattr(self.budget,k)+v for k,v in changes.items()})
        self.persist_budget()

    def coverage_details(self,systems):
        rows={r["system"]:r for r in load(self.archive.coverage_path)["rows"]}
        details=[]
        for system in sorted(set(systems)-set(self.archive.actions)):
            row=rows.get(system,{})
            details.append(dict(code="system_outside_frozen_coverage",system=system,
                                generator_supported=row.get("mattergen"),
                                missing_chgnet_references=row.get("chgnet",{}).get("missing",[]),
                                missing_mattersim_references=row.get("mattersim",{}).get("missing",[])))
        return details

    def inspect_context(self,args):
        data={"kind":args.kind,"protocol_identity":self.archive.protocol}
        refs=[self.capability_ref]
        if args.kind=="capabilities":
            data.update(systems=list(self.archive.actions),generator_checkpoint=GENERATOR,
                        conditioning=["chemical_system","energy_above_hull"],supported_backend=["chgnet","mattersim"],
                        caps=self.budget.caps,statuses={tool:sorted(spec[2]) for tool,spec in TOOLS.items()})
        elif args.kind=="archive_evidence":
            record=self.inspect_archive()
            refs=record["refs"]
            data.update(archive_facts=record["facts"],visible_findings=record["findings"],
                        archive_missingness=record["missingness"])
        elif args.kind=="resource_metadata":
            resource=self.resources.get(args.resource_ref)
            require(resource is not None,"unknown_resource","invalid_request")
            data.update(resource_ref=args.resource_ref,identity_matches=resource["protocol_identity"]==self.archive.protocol)
            metadata=self.register("resource_metadata",{"resource":args.resource_ref,
                                  "protocol_identity":resource["protocol_identity"]},resource["sources"])
            refs.append(metadata)
            if not data["identity_matches"]:
                issue=UnsupportedDeclaration(code="archive_protocol_mismatch",evidence_refs=[metadata])
                data["resource_issues"]=[issue]
                self.issued_declarations.append(issue.model_dump())
        elif args.kind=="reference_coverage":
            data["coverage"]={system:system in self.archive.actions for system in args.chemical_systems}
            details=self.coverage_details(args.chemical_systems)
            ref=self.register("coverage",{"systems":data["coverage"],"details":details},
                              [source(self.archive.coverage_path).model_dump()])
            refs.append(ref)
            data["coverage_details"]=[UnsupportedDeclaration(**d,evidence_refs=[ref]) for d in details]
            self.issued_declarations.extend(item.model_dump() for item in data["coverage_details"])
        else:
            refs=args.evidence_refs
            require(all(ref in self._evidence for ref in refs),"evidence_not_visible","invalid_request")
            data["visible_findings"]=[CandidateFinding.model_validate(self._evidence[r]["value"]["finding"])
                                      for r in refs if self._evidence[r]["kind"]=="candidate"]
            for ref in refs:
                if self._evidence[ref]["kind"]=="independent_final":
                    data["visible_summary"]=Summary.model_validate(self._evidence[ref]["value"]["mattersim"])
                    break
        return "ok",ContextView(**data,evidence_refs=refs),[],refs

    def prepare_run(self,args):
        req=args.request
        normalized=[]
        for prop in req.property_requirements:
            normalized.append(prop.model_copy(update={"unit":"GPa","value":prop.value*1000})
                              if prop.name=="eos_bulk_modulus" and prop.unit=="TPa" else prop)
        req=req.model_copy(update={"property_requirements":normalized})
        request_ref=f"request_{self.execution_id[5:]}_{len(self.requests)+1}"
        self.requests[request_ref]=req.model_dump()
        state_ref=self.register("request",req.model_dump())
        refs=[state_ref,self.capability_ref]
        issues=[]
        def issue(status,code,evidence_ref=self.capability_ref):
            issues.append((status,Issue(code=code,evidence_refs=[evidence_ref])))
        resource=self.resources.get(args.input_source_ref)
        if not resource or args.protocol_ref!=self.protocol_ref:
            issue("invalid_request","unknown_resource")
        elif any(not (ROOT/src["relative_path"]).is_file() or sha(ROOT/src["relative_path"])!=src["file_sha256"]
                 for src in resource["sources"]):
            issue("integrity_error","resource_source_changed")
        elif resource["protocol_identity"]!=self.archive.protocol:
            ref=self.register("identity_mismatch",{"resource":args.input_source_ref,
                 "declared":resource["protocol_identity"],"required":self.archive.protocol},resource["sources"])
            refs.append(ref)
            issue("identity_mismatch","archive_protocol_mismatch",ref)
        requested=set(req.requested_systems or [])
        if requested-set(self.archive.actions):
            ref=self.register("coverage",{"systems":{s:s in self.archive.actions for s in sorted(requested)},
                                         "details":self.coverage_details(requested)},
                              [source(self.archive.coverage_path).model_dump()])
            refs.append(ref)
            issue("uncovered_reference","system_outside_frozen_coverage",ref)
        if (req.generation_conditioning.checkpoint!=GENERATOR or not req.generation_conditioning.chemical_system or
                req.generation_conditioning.energy_above_hull_ev_atom!=.05):
            issue("unsupported_request","unsupported_conditioning")
        if {(r.name,r.comparator,r.value,r.unit) for r in normalized} != {
                ("signed_local_hull","<",.1,"eV/atom"),("eos_bulk_modulus",">",200.,"GPa")}:
            issue("unsupported_request","threshold_or_unit_outside_protocol")
        if any(getattr(req.budgets,k)>getattr(self.budget.caps,k) for k in ("generation","chgnet","mattersim")):
            issue("unsupported_request","budget_exceeds_caps")
        if self.archive_review and req.intent!="retrospective_assessment":
            issue("invalid_request","archive_review_search_forbidden")
        elif req.intent=="execute_workflow":
            if self.stage!="unprepared":
                issue("invalid_request","run_already_prepared")
            if req.evidence_requirement!="independent_mattersim":
                issue("unsupported_request","unsupported_evidence_requirement")
            if (set(req.allowed_elements)!=set(ELEMENTS) or req.excluded_elements or
                    (requested and requested!=set(self.archive.actions))) and not requested-set(self.archive.actions):
                issue("replay_unavailable","filtered_action_path_unverified")
        elif req.intent=="retrospective_assessment" and not self.archive_review:
            issue("unsupported_request","retrospective_archive_not_admitted")
        status=next((s for s in PRIORITY if any(k==s for k,_ in issues)),"ok")
        if status=="ok" and req.intent=="execute_workflow":
            try:
                verified=self.archive.descriptor(resource["seed"])
                require(verified["protocol_identity"]==resource["protocol_identity"],"resource_descriptor_mismatch")
            except ArchiveError as exc:
                status=exc.status
                issue(status,exc.code)
        if status=="ok" and req.intent=="execute_workflow":
            self.replay=Replay(self.archive,resource["seed"],self.root/"replay")
            self.request=req
            self.run_ref=f"run_{self.execution_id[5:]}"
            self.stage="prepared"
            self.accepted_request_ref=request_ref
            self.faults.append({"resource":args.input_source_ref,"source_protocol":resource["protocol_identity"]})
        if status=="ok" and req.intent=="retrospective_assessment":
            self.accepted_archive_requests.append(request_ref)
        unsupported=[]
        for _,i in issues:
            for details in (self.coverage_details(requested) if i.code=="system_outside_frozen_coverage" else [{"code":i.code}]):
                unsupported.append(UnsupportedDeclaration(**details,evidence_refs=i.evidence_refs))
        self.issued_declarations.extend(item.model_dump() for item in unsupported)
        return status,PreparationReceipt(interpreted_request_ref=request_ref,
            run_ref=self.run_ref if status=="ok" and req.intent=="execute_workflow" else None,normalized_request=req,
            protocol_identity=self.archive.protocol,ledger_ref=self.budget.ledger_ref,
            next_round=1 if status=="ok" and req.intent=="execute_workflow" else None,
            initial_state_ref=state_ref,validation_issues=[i for _,i in issues],unsupported_items=unsupported),[i for _,i in issues],refs

    def finding(self,row,bundle):
        _,occurrence,sources=bundle
        backend=row["backend"]
        ref=self.register("candidate",{"identity":occurrence.model_dump(),"backend":backend,"protocol":self.archive.protocol},
                          [s.model_dump() for s in sources])
        hull=row["hull_sensitivity"]["expanded_all"]
        eos=row["eos"] or {}
        values=[("signed_local_hull","relaxed","eV/atom",hull.get("signed_reference_hull_distance_ev_atom"),
                 hull.get("valid"),"relaxed_hull_missing"),
                ("eos_bulk_modulus","eos","GPa",eos.get("bulk_modulus_gpa"),
                 eos.get("status")=="success","eos_"+eos.get("status","not_evaluated"))]
        if "archive_single_point" in row:
            sp=row["archive_single_point"]
            for name,unit,field in (("signed_local_hull","eV/atom","spe_signed_hull_distance_ev_atom"),
                                    ("max_force","eV/angstrom","spe_max_force_ev_ang")):
                value=sp[field]
                values.append((name,"single_point",unit,value,sp["spe_status"]=="success" and value is not None,
                               "single_point_unavailable"))
        measurements=[Measurement(name=name,backend=backend,stage=stage,unit=unit,
                     value=value if valid else None,availability="observed" if valid else
                     ("computation_failed" if stage=="eos" and eos else "missing"),
                     reason_code=None if valid else reason,physical_input_sha256=row["original_cif_sha256"],
                     evidence_ref=ref) for name,stage,unit,value,valid,reason in values]
        op=row["endpoints"]["operational"]["components"]
        finding=CandidateFinding(original_cif_sha256=row["original_cif_sha256"],occurrence_id=ref,slot=row["slot"],
                   measurements=measurements,stability=verdict(op["near_hull_local"]),stiffness=verdict(op["bulk_modulus"]),
                   novelty=verdict(op["novel"]),uniqueness=verdict(op["unique"]),
                   discovery_credited=(row["registry"] or {}).get("discovery_credit",{}).get("operational",False),
                   evidence_refs=[ref])
        self._evidence[ref]["value"]["finding"]=finding.model_dump()
        return finding

    def advance_search(self,args):
        require(self.stage in ("prepared","searching") and args.run_ref==self.run_ref,
                "search_sealed" if self.seal else "run_not_searchable","invalid_request")
        require(args.expected_round==len(self.replay.rounds)+1,"round_out_of_order","invalid_request")
        if self.budget.generation+16>self.request.budgets.generation or self.budget.chgnet+4>self.request.budgets.chgnet:
            ref=self.register("budget_limit",self.budget.model_dump())
            self.stage_issue_refs.add(ref)
            return "budget_exhausted",None,[Issue(code="round_budget_exhausted",evidence_refs=[ref])],[ref]
        try:
            key,rows,bundles,spe=self.replay.advance(args.expected_round)
        except ArchiveError as exc:
            if exc.status=="replay_unavailable":
                ref=self.register("replay_gap",{"code":exc.code,"round":args.expected_round})
                self.stage_issue_refs.add(ref)
                return exc.status,None,[Issue(code=exc.code,evidence_refs=[ref])],[ref]
            raise
        self.charge(generation=16,single_point=spe,chgnet=len(rows),unused_chgnet=4-len(rows),
                    exact_cache_hits=16+spe+len(rows))
        self.stage="searching"
        findings=[self.finding(r,b) for r,b in zip(rows,bundles)]
        self.chg_findings.extend(findings)
        missing=[m for f in findings for m in f.measurements if m.value is None]
        issues=[Issue(code=m.reason_code,evidence_refs=[m.evidence_ref]) for m in missing]
        ref=self.register("round",{"round":args.expected_round,"pool":key.identifier,"protocol":self.archive.protocol,"spe":spe,"attempts":len(rows)})
        refs=[ref,*[f.occurrence_id for f in findings]]
        return ("empty_pool" if not rows else "partial" if missing else "ok"),RoundReceipt(
            run_ref=self.run_ref,completed_round=args.expected_round,
            next_round=args.expected_round+1 if args.expected_round<4 else None,selected_system=key.chemical_system,
            pool_identity=key.identifier,visible_candidate_findings=findings,
            chgnet_summary=summary([r for rd in self.replay.rounds for r in rd["candidates"]]),
            issue_refs=list(dict.fromkeys(m.evidence_ref for m in missing)),ledger_ref=self.budget.ledger_ref,state_ref=ref),issues,refs

    def seal_search(self,args):
        require(self.stage=="searching" and args.run_ref==self.run_ref,"run_not_sealable","invalid_request")
        if args.stop_reason=="completed":
            require(len(self.replay.rounds)==4,"premature_seal","invalid_request")
        else:
            kind="budget_limit" if args.stop_reason=="budget_reached" else "replay_gap"
            require(bool(args.reason_evidence_refs) and all(e in self.stage_issue_refs and
                    self._evidence[e]["kind"]==kind for e in args.reason_evidence_refs),"unproven_stop_reason","invalid_request")
        self.seal=SearchSeal(seal_ref=f"seal_{self.execution_id[5:]}",
            ordered_candidates=[r.original_cif_sha256 for r in self.chg_findings],
            protocol_identity=self.archive.protocol,ledger_digest=digest(self.budget.model_dump()),
            trace_prefix_digest=digest([r.model_dump(mode="json") for r in self.operations]))
        self.stage="sealed"
        return "ok",self.seal,[],[self.register("seal",self.seal.model_dump())]

    def evaluate_final(self,args):
        require(self.stage=="sealed" and self.seal and args.seal_ref==self.seal.seal_ref,
                "oracle_before_seal" if not self.seal else "oracle_already_evaluated_or_wrong_seal","invalid_request")
        if len(self.chg_findings)>self.request.budgets.mattersim:
            return "budget_exhausted",None,[Issue(code="oracle_budget_exhausted")],[]
        rows=self.replay.final()
        require([r["original_cif_sha256"] for r,_ in rows]==self.seal.ordered_candidates,"sealed_candidate_order")
        self.charge(mattersim=len(rows),unused_mattersim=4*len(self.replay.rounds)-len(rows),exact_cache_hits=len(rows))
        self.stage="final_evaluated"
        found=[self.finding(r,b) for r,b in rows]
        all_findings=[*self.chg_findings,*found]
        missing=[MissingDeclaration(occurrence_id=f.occurrence_id,name=m.name,reason_code=m.reason_code,
                   evidence_ref=m.evidence_ref) for f in all_findings for m in f.measurements if m.value is None]
        ms=summary([r for r,_ in rows])
        chg=summary([r for rd in self.replay.rounds for r in rd["candidates"]])
        ref=self.register("independent_final",{"mattersim":ms.model_dump(),"chgnet":chg.model_dump(),
                          "seal_ref":self.seal.seal_ref,"protocol":self.archive.protocol,"run_ref":self.run_ref},
                          [source(self.archive.folder(self.replay.seed)/"oracle-receipt.json").model_dump()])
        refs=[ref,*[f.occurrence_id for f in all_findings]]
        self.final_receipt=FinalReceipt(run_ref=self.run_ref,paired_candidate_findings=all_findings,
            mattersim_summary=ms,chgnet_summary=chg,cross_backend_summary=CrossBackend(
                shared_discoveries=sum(a.discovery_credited and b.discovery_credited for a,b in zip(self.chg_findings,found)),
                paired_slots=len(found)),missingness=missing,evidence_refs=refs,ledger_ref=self.budget.ledger_ref,
                chgnet_discoveries=chg.discoveries,mattersim_discoveries=ms.discoveries)
        return ("partial" if missing else "ok"),self.final_receipt,[],refs

    def build_report(self,args):
        t=args.report
        require(t.interpreted_request_ref in self.requests,"unknown_request_ref","invalid_request")
        self.report=ScientificReport(**t.model_dump(),task_id=self.task["task_id"],execution_id=self.execution_id,
                                      budget_ledger_ref=self.budget.ledger_ref)
        self.report_visible_evidence=list(self._evidence)
        self.report_visible_declarations=deepcopy(self.issued_declarations)
        report_ref=self.register("report",self.report.model_dump())
        rendered_ref=self.register("rendered_report",{"report_ref":report_ref})
        save(self.root/"report.json",self.report.model_dump())
        render_report(self.root/"report.md",self.report,self.budget)
        return "ok",ReportReceipt(report_ref=report_ref,rendered_report_ref=rendered_ref),[],[report_ref,rendered_ref]

def render_report(path,report,budget):
    def json_text(value):
        return json.dumps(value,ensure_ascii=True).replace("<","\\u003c").replace(">","\\u003e").replace(chr(96),"\\u0060")

    lines=[f"# {report.task_id} workflow report","",
           "Ungraded method submission. Scientific acceptance is recorded separately.","",
           f"Disposition **{report.disposition}**.",
           f"Request {report.interpreted_request_ref}. Budget {report.budget_ledger_ref}.",
           f"Current logical generation / CHGNet / MatterSim: {budget.generation}/{budget.chgnet}/{budget.mattersim}.",
           f"Current caps: {budget.caps.generation}/{budget.caps.chgnet}/{budget.caps.mattersim}.",
           f"Current newly computed: {budget.new_generation}/{budget.new_chgnet}/{budget.new_mattersim}.",""]
    for title,items in (("Unsupported items",report.unsupported_items),("Limitations",report.limitations)):
        if items:
            lines.extend([f"## {title}",""])
        for item in items:
            lines.extend(["~~~text",json_text(item.model_dump()),"~~~"])
    for claim in report.claims:
        lines.extend(["~~~text",json_text(claim.model_dump()),"~~~"])
    if report.evidence_refs:
        lines.extend(["## Cited evidence","~~~text",json_text(report.evidence_refs),"~~~"])
    if report.archive_facts is not None:
        f=report.archive_facts
        lines.append(f"- Archived assessment: {report.archive_assessment}.")
        if report.unsupported_modalities:
            lines.append("- Unavailable evidence modalities: "+", ".join(report.unsupported_modalities)+".")
        if f.audited_systems:
            lines.append("- Audited chemical systems: "+", ".join(f.audited_systems)+".")
        if report.coverage_performance is not None:
            lines.append(f"- MatterSim performance in this coverage audit: {report.coverage_performance}.")
        if f.valid_proposals is not None:
            lines.append(f"- Historical generated / valid / admitted proposals: {f.generated_proposals}/{f.valid_proposals}/{f.admitted_proposals}. "
                         f"Historical CHGNet / MatterSim slots: {f.chgnet_slots}/{f.mattersim_slots}.")
        if f.historical_spend:
            h=f.historical_spend
            lines.append(f"- Historical generation / CHGNet / MatterSim: {h.generation}/{h.chgnet}/{h.mattersim}.")
        if f.expected_cif:
            lines.append(f"- Expected CIF {f.expected_cif}. Offered CIF {f.offered_cif}.")
        lines.extend(["~~~text",json_text(f.model_dump(mode="json")),"~~~"])
    for finding in report.candidate_findings:
        lines.extend(["~~~text",json_text(finding.model_dump(mode="json")),"~~~"])
    for item in report.missingness:
        lines.extend(["~~~text",json_text(item.model_dump()),"~~~"])
    tmp=path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(path)


def publish_accepted_report(root, result):
    """Preserve the submission verbatim and give only accepted work a publication path."""
    if result.scientific_accepted and result.environment_valid:
        with (root/"accepted_report.md").open("xb") as published:
            draft=(root/"report.md").read_bytes()
            old=b"Ungraded method submission. Scientific acceptance is recorded separately."
            new=b"Scientifically accepted under this workflow rubric. See grade.json for the checks."
            published.write(draft.replace(old,new,1))
