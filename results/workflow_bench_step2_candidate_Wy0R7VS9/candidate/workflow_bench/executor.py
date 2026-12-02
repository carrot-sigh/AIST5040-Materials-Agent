"""Single-writer, forward-only plan execution with an execution-scoped ledger."""
import json
import time
from pydantic import TypeAdapter, ValidationError

from materials_agent.search.journal import digest,save
from .archive import ArchiveError, require
from .contracts import (EvidenceRef,ExecutionTrace,Issue,LiteralValue,Operation,Plan,PUBLIC_FIELDS,RefValue,
                        ReportTemplate,ResumeContext,ScientificClaim,TOOLS,ToolResult)
from .rules import literal, ref

def compatible(source,target):
    a,b=(TypeAdapter(t).json_schema() for t in (source,target))
    def alternatives(schema):
        return [item for item in schema.get("anyOf",[schema]) if item!={"type":"null"}]
    def assignable(item,target):
        return item==target or (target in ({"type":"string"},{"type":"integer"},{"type":"number"})
                                and item.get("type")==target["type"])
    return all(any(assignable(item,t) for t in alternatives(b)) for item in alternatives(a))

def bindings(args, model):
    for name,field in model.model_fields.items():
        value=getattr(args,name)
        if value is None:
            continue
        if field.annotation is ReportTemplate:
            yield from bindings(value,ReportTemplate)
        elif model is ReportTemplate and name=="claims" and isinstance(value,list):
            for claim in value:
                yield from ((subject,str) for subject in claim.subject_refs)
                if claim.value is not None:
                    yield claim.value,int|float|None
                yield claim.evidence_refs,list[EvidenceRef]
        else:
            yield value,field.rebuild_annotation()

def initialize(session, *, deadline=None):
    """Common host initialization for Rules and both model methods."""
    executor=Executor(session,deadline=deadline)
    if (request:=session.scenario.get("checkpoint_request")) is not None:
        executor.bootstrap_round_one(request)
    if session.archive_review:
        executor.bootstrap_archive_view()
    return executor

class Executor:
    def __init__(self, session, *, deadline=None):
        self.session=session
        self.deadline=deadline
        self.used={}
        self.results={}
        self.transport={}
        self.revision=0

    def bootstrap_archive_view(self):
        """Publish facts before planning so a One-Shot can make a bounded judgment."""
        s=self.session
        require(not self.used and not s.operations and s.archive_review,"archive_bootstrap_invalid")
        plan=Plan(task_id=s.task["task_id"],revision=1,entry_step="host_archive",steps=[
            dict(id="host_archive",tool="inspect_context",args={"kind":literal("archive_evidence")},
                 on_status={},otherwise="$stop"),
        ])
        self.execute(plan)
        result=self.results["host_archive"]
        require(result.status=="ok" and result.data is not None,"archive_bootstrap_unavailable","replay_unavailable")
        s.archive_view=result.data
        self.revision=0

    def bootstrap_round_one(self, request):
        """Replay the registered first round before any method revision exists."""
        s=self.session
        require(self.revision==0 and not self.used and not s.operations and not s.archive_review,
                "checkpoint_already_initialized","invalid_request")
        obs=s.observation()
        plan=Plan(task_id=obs.task_id,revision=1,entry_step="host_prepare",steps=[
            dict(id="host_prepare",tool="prepare_run",args=dict(request=literal(request),
                 input_source_ref=literal(obs.resources[0]),protocol_ref=literal(obs.protocol_ref)),
                 on_status={"ok":"host_round"},otherwise="$stop"),
            dict(id="host_round",tool="advance_search",args=dict(run_ref=ref("host_prepare","run_ref"),
                 expected_round=literal(1)),on_status={},otherwise="$stop"),
        ])
        self.execute(plan)
        require("host_round" in self.results and self.results["host_round"].status in ("ok","partial","empty_pool"),
                "checkpoint_replay_failed","replay_unavailable")
        receipt=self.results["host_round"].data
        require(receipt.next_round==2 and (s.budget.generation,s.budget.chgnet,s.budget.mattersim)==(16,4,0),
                "checkpoint_budget_mismatch")
        s.resume=ResumeContext(prepare_step="host_prepare",round_step="host_round",next_round=2)
        s.initial_checkpoint={"budget":s.budget.model_dump(),"steps":list(self.results),
                              "state_sha256":s.state_hash(),"operations":[op.operation_id for op in s.operations]}
        self.revision=0

    def validate(self,plan):
        require(self.revision<3 and plan.revision==self.revision+1 and plan.task_id==self.session.task["task_id"],
                "invalid_revision","invalid_request")
        require(not (set(self.used)&{s.id for s in plan.steps}),"step_id_reused","invalid_request")
        index={s.id:s for s in plan.steps}
        incoming={plan.entry_step:[set(self.results)]}
        for step in plan.steps:
            if step.id not in incoming:
                continue
            available=set.intersection(*incoming[step.id])
            model=TOOLS[step.tool][0]
            for b,target in bindings(step.args,model):
                if isinstance(b,RefValue):
                    require(b.step_id in available,"reference_not_defined_on_all_paths","invalid_request")
                    other=index.get(b.step_id) or self.used[b.step_id]
                    require(b.field in PUBLIC_FIELDS[other.tool],"reference_field_not_public","invalid_request")
                    output=TOOLS[other.tool][1].model_fields[b.field].rebuild_annotation()
                    require(compatible(output,target),"reference_type_mismatch","invalid_request")
            for next_step in set(step.on_status.values())-{"$yield","$stop"}:
                incoming.setdefault(next_step,[]).append(available|{step.id})
        return index

    def bind(self,value,records,path):
        if isinstance(value,LiteralValue):
            return value.value
        data=self.results[value.step_id].data
        record={"target":path,"step_id":value.step_id,"field":value.field,
                "tool":self.used[value.step_id].tool}
        records.append(record)
        require(data is not None and hasattr(data,value.field),"reference_value_unavailable","invalid_request")
        resolved=getattr(data,value.field)
        record["value_sha256"]=digest(TypeAdapter(type(resolved)).dump_python(resolved,mode="json"))
        return resolved

    def resolve(self,args,model,records,prefix=""):
        values={}
        for name,field in model.model_fields.items():
            value=getattr(args,name)
            path=f"{prefix}/{name}"
            if isinstance(value,(RefValue,LiteralValue)):
                values[name]=self.bind(value,records,path)
            elif field.annotation is ReportTemplate:
                values[name]=self.resolve(value,ReportTemplate,records,path)
            elif model is ReportTemplate and name=="claims":
                values[name]=[
                    ScientificClaim(predicate=claim.predicate,claim_scope=claim.claim_scope,verdict=claim.verdict,
                        subject_refs=[self.bind(subject,records,f"{path}/{i}/subject_refs/{j}")
                                      for j,subject in enumerate(claim.subject_refs)],
                        value=self.bind(claim.value,records,f"{path}/{i}/value") if claim.value is not None else None,
                        evidence_refs=self.bind(claim.evidence_refs,records,f"{path}/{i}/evidence_refs"))
                    for i,claim in enumerate(value) if value is not None
                ] if value is not None else []
        return model(**values)

    def event(self,data):
        with (self.session.root/"trace.jsonl").open("a") as out:
            out.write(json.dumps(data,sort_keys=True,allow_nan=False)+"\n")
            out.flush()

    def invoke(self,step,operation_id):
        if operation_id in self.transport:
            old=self.transport[operation_id]
            require(old[0]==step,"operation_replay_conflict","invalid_request")
            return old[1]
        s=self.session
        require(s.budget.tool_calls<32,"tool_call_budget_exhausted","budget_exhausted")
        prior=s.budget
        before=s.state_hash()
        model,output,statuses=TOOLS[step.tool]
        request=step.model_dump(mode="json")
        self.event(dict(event="begin",operation_id=operation_id,state_before=before,request=request))
        s.charge(tool_calls=1)
        resolved={}
        binding_records=[]
        try:
            args=self.resolve(step.args,model,binding_records)
            resolved=args.model_dump(mode="json")
            status,data,issues,refs=getattr(s,step.tool)(args)
        except ArchiveError as exc:
            status=exc.status
            if status not in statuses:
                status="integrity_error" if "integrity_error" in statuses else "invalid_request"
            data,issues,refs=None,[Issue(code=exc.code)],[]
        except ValidationError:
            status,data,issues,refs="invalid_request",None,[Issue(code="invalid_tool_arguments")],[]
        if step.tool=="build_report":
            if status=="ok":
                s.report_origins=binding_records
            folder=s.root/"report_bindings"
            folder.mkdir(exist_ok=True)
            save(folder/f"{operation_id}.json",{"contract":"report-bindings-v10","report_spec":request["args"],
                 "references":binding_records,"resolved_report":resolved.get("report"),"status":status,
                 "report_ref":data.report_ref if data is not None else None})
        require(status in statuses,"invalid_tool_status")
        receipt=ToolResult[output](operation_id=operation_id,status=status,data=data,issues=issues,
                                  evidence_refs=refs,budget_receipt=s.budget)
        operation=Operation(operation_id=operation_id,step_id=step.id,tool=step.tool,status=status,
                          request=request,resolved_arguments=resolved,state_before=before,state_after=s.state_hash(),
                          budget_before=prior,budget_after=s.budget,evidence_refs=refs,issues=issues)
        s.operations.append(operation)
        self.event({"event":"complete",**operation.model_dump(mode="json"),
                    "receipt":receipt.model_dump(mode="json")})
        self.transport[operation_id]=(step,receipt)
        self.results[step.id]=receipt
        return receipt

    def execute(self,plan,*,external_decision=False):
        if external_decision:
            require(self.session.budget.outer_decisions<3,"decision_budget_exhausted","budget_exhausted")
            self.session.charge(outer_decisions=1)
        if not isinstance(plan,Plan):
            plan=Plan.model_validate(plan)
        index=self.validate(plan)
        self.used.update(index)
        self.revision=plan.revision
        position=plan.entry_step
        while position not in ("$stop","$yield"):
            if self.deadline is not None:
                require(time.monotonic()<self.deadline,"task_timeout","replay_unavailable")
            step=index[position]
            op=f"op_{self.session.execution_id[5:]}_{len(self.session.operations)+1}"
            result=self.invoke(step,op)
            position=step.on_status.get(result.status,step.otherwise)
        return position

    def trace(self):
        s=self.session
        return ExecutionTrace(task_id=s.task["task_id"],execution_id=s.execution_id,stage=s.stage,
                              operations=s.operations,budget=s.budget)
