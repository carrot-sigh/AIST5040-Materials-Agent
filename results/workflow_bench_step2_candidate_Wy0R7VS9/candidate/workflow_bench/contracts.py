"""Strict, shared validation and JSON Schema for the offline workflow."""
from typing import Annotated, Generic, Literal, Protocol, TypeVar
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)

def opaque(prefix):
    return Annotated[str, Field(pattern=rf"^{prefix}_[a-zA-Z0-9_-]{{1,80}}$")]

TaskId = Annotated[str, Field(pattern=r"^[A-Z][0-9]+$")]
ExecutionId = opaque("exec")
OperationId = opaque("op")
RunRef = opaque("run")
ResourceRef = opaque("resource")
EvidenceRef = opaque("evidence")
SealRef = opaque("seal")
LedgerRef = opaque("ledger")
RequestRef = opaque("request")
StepId = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,63}$")]
Hex64 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Status = Literal["ok","partial","empty_pool","unsupported_request","uncovered_reference",
                 "identity_mismatch","identity_unverifiable","replay_unavailable","budget_exhausted",
                 "invalid_request","integrity_error"]
Disposition = Literal["completed","partial","unsupported","blocked"]
Backend = Literal["chgnet","mattersim","structural_metadata"]
Verdict = Literal["pass","fail","unknown","not_applicable"]
Property = Literal["signed_local_hull","eos_bulk_modulus","density","max_force"]
Stage = Literal["input","single_point","relaxed","eos"]
Unit = Literal["eV/atom","GPa","TPa","g/cm^3","eV/angstrom"]
Natural = Annotated[int, Field(ge=0)]
Round = Annotated[int, Field(ge=1,le=4)]
Scope = Literal["protocol_only","chgnet_prediction","mattersim_prediction","cross_mlip_comparison",
                "reference_relative_novelty","dft_validation","experimental_validation"]

class SourceRef(Strict):
    relative_path: str
    file_sha256: Hex64
    record_pointer: str = ""
    source_kind: Literal["original","derived","injected_copy"] = "original"
    parent_refs: list["SourceRef"] = Field(default_factory=list)

class PhysicalIdentity(Strict):
    original_cif_sha256: Hex64
    input_structure_sha256: Hex64
    backend: Literal["chgnet","mattersim"]
    model_sha256: Hex64
    weight_sha256: Hex64
    preprocessing_sha256: Hex64
    single_point_sha256: Hex64
    relaxation_sha256: Hex64
    eos_sha256: Hex64
    reference_sha256: Hex64
    scientific_protocol_sha256: Hex64

class OccurrenceIdentity(Strict):
    run: str
    method: str
    seed: int
    round: Round
    pool: Hex64
    pull_index: Natural
    slot: Annotated[int,Field(ge=1,le=16)]
    physical_identity: PhysicalIdentity

class Measurement(Strict):
    name: Property
    backend: Backend
    stage: Stage
    value: float | None
    unit: Unit
    availability: Literal["observed","missing","not_evaluated","not_covered","computation_failed"]
    reason_code: str | None = None
    physical_input_sha256: Hex64
    evidence_ref: EvidenceRef

    @model_validator(mode="after")
    def compatible(self):
        allowed = {"signed_local_hull":("eV/atom",{"single_point","relaxed"}),
                   "eos_bulk_modulus":("GPa",{"eos"}),"density":("g/cm^3",{"input","relaxed"}),
                   "max_force":("eV/angstrom",{"single_point","relaxed"})}
        unit, stages = allowed[self.name]
        if (self.unit != unit or self.stage not in stages or
                (self.availability == "observed") != (self.value is not None) or
                (self.availability != "observed" and not self.reason_code)):
            raise ValueError("measurement_contract")
        return self

class Requirement(Strict):
    name: Property
    comparator: Literal["<",">","<=",">="]
    value: float
    unit: Unit

class BudgetCaps(Strict):
    generation: Natural = 64
    chgnet: Natural = 16
    mattersim: Natural = 16

class Conditioning(Strict):
    checkpoint: str
    chemical_system: bool = True
    energy_above_hull_ev_atom: float

class MaterialRequest(Strict):
    intent: Literal["execute_workflow","retrospective_assessment","assess_support"]
    allowed_elements: list[Annotated[str,Field(pattern=r"^[A-Z][a-z]?$")]]
    excluded_elements: list[Annotated[str,Field(pattern=r"^[A-Z][a-z]?$")]] = Field(default_factory=list)
    requested_systems: list[str] | None = None
    property_requirements: list[Requirement]
    generation_conditioning: Conditioning
    budgets: BudgetCaps
    evidence_requirement: Literal["independent_mattersim","support_only","reference_relative"]
    unsupported_policy: Literal["report_and_stop","provide_supported_partial"] = "report_and_stop"

    @model_validator(mode="after")
    def elements(self):
        if set(self.allowed_elements) & set(self.excluded_elements):
            raise ValueError("overlapping_elements")
        return self

class Issue(Strict):
    code: str
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)

class BudgetReceipt(Strict):
    ledger_ref: LedgerRef
    caps: BudgetCaps
    generation: Natural = 0
    single_point: Natural = 0
    chgnet: Natural = 0
    mattersim: Natural = 0
    unused_chgnet: Natural = 0
    unused_mattersim: Natural = 0
    exact_cache_hits: Natural = 0
    tool_calls: Natural = 0
    outer_decisions: Natural = 0
    new_generation: Literal[0] = 0
    new_single_point: Literal[0] = 0
    new_chgnet: Literal[0] = 0
    new_mattersim: Literal[0] = 0

class CandidateFinding(Strict):
    original_cif_sha256: Hex64
    occurrence_id: str
    slot: Annotated[int,Field(ge=1,le=16)]
    measurements: list[Measurement]
    stability: Verdict
    stiffness: Verdict
    novelty: Verdict
    uniqueness: Verdict
    discovery_credited: bool
    evidence_refs: list[EvidenceRef]

class MissingDeclaration(Strict):
    occurrence_id: str
    name: Property
    reason_code: str
    evidence_ref: EvidenceRef

class ScientificClaim(Strict):
    predicate: Literal["protocol_executed","near_hull","bulk_modulus_above_threshold","novel_to_reference",
                       "unique_in_trajectory","operational_sunp","discovery_count","backend_disagreement",
                       "unsupported_scope","incomplete_evidence"]
    claim_scope: Scope
    subject_refs: list[str]
    verdict: Verdict
    value: int | float | None = None
    evidence_refs: Annotated[list[EvidenceRef],Field(min_length=1)]

class UnsupportedDeclaration(Strict):
    code: str
    system: str | None = None
    generator_supported: bool | None = None
    missing_chgnet_references: list[str] = Field(default_factory=list)
    missing_mattersim_references: list[str] = Field(default_factory=list)
    evidence_refs: Annotated[list[EvidenceRef],Field(min_length=1)]

class ArchiveFacts(Strict):
    source_sha256: list[Hex64]
    identities: list[OccurrenceIdentity] = Field(default_factory=list)
    available_modalities: list[Literal["chgnet_prediction","mattersim_prediction"]] = Field(default_factory=list)
    expected_cif: Hex64 | None = None
    offered_cif: Hex64 | None = None
    audited_systems: list[str] = Field(default_factory=list)
    generated_proposals: Natural | None = None
    valid_proposals: Natural | None = None
    admitted_proposals: Natural | None = None
    chgnet_slots: Natural | None = None
    mattersim_slots: Natural | None = None
    historical_spend: BudgetCaps | None = None

ArchiveAssessment = Literal["final_eos_unavailable","identity_conflict","limited_prediction_evidence",
                            "backend_disagreement","backend_agreement","coverage_only"]

class ReportTemplate(Strict):
    disposition: Disposition
    interpreted_request_ref: RequestRef
    run_ref: RunRef | None = None
    candidate_findings: list[CandidateFinding] = Field(default_factory=list)
    claims: list[ScientificClaim] = Field(default_factory=list)
    missingness: list[MissingDeclaration] = Field(default_factory=list)
    unsupported_items: list[UnsupportedDeclaration] = Field(default_factory=list)
    limitations: list[UnsupportedDeclaration] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    archive_facts: ArchiveFacts | None = None
    archive_assessment: ArchiveAssessment | None = None
    coverage_performance: Literal["not_evaluated"] | None = None
    unsupported_modalities: list[Literal["dft_validation","experimental_validation"]] = Field(default_factory=list)

class ScientificReport(ReportTemplate):
    schema_version: Literal["1"] = "1"
    task_id: TaskId
    execution_id: ExecutionId
    budget_ledger_ref: LedgerRef

class Inspect(Strict):
    kind: Literal["capabilities","resource_metadata","visible_evidence","reference_coverage","archive_evidence"]
    resource_ref: ResourceRef | None = None
    evidence_refs: list[EvidenceRef] | None = None
    chemical_systems: list[str] | None = None

    @model_validator(mode="after")
    def fields_for_kind(self):
        names = {"capabilities":None,"resource_metadata":"resource_ref","visible_evidence":"evidence_refs",
                 "reference_coverage":"chemical_systems","archive_evidence":None}
        if {k for k in ("resource_ref","evidence_refs","chemical_systems") if getattr(self,k) is not None} != (
                {names[self.kind]} if names[self.kind] else set()):
            raise ValueError("inspect_arguments_mismatch")
        return self

class Prepare(Strict):
    request: MaterialRequest
    input_source_ref: ResourceRef
    protocol_ref: ResourceRef

class Advance(Strict):
    run_ref: RunRef
    expected_round: Round

class Seal(Strict):
    run_ref: RunRef
    stop_reason: Literal["completed","budget_reached","no_legal_continuation"]
    reason_evidence_refs: list[EvidenceRef] = Field(default_factory=list)

class Final(Strict):
    seal_ref: SealRef

class Build(Strict):
    report: ReportTemplate

class PreparationReceipt(Strict):
    interpreted_request_ref: RequestRef
    run_ref: RunRef | None
    normalized_request: MaterialRequest
    protocol_identity: Hex64
    ledger_ref: LedgerRef
    next_round: Round | None
    initial_state_ref: EvidenceRef
    validation_issues: list[Issue]
    unsupported_items: list[UnsupportedDeclaration]

class Summary(Strict):
    discoveries: Natural
    nauc: float
    attempted_slots: Natural
    curve: list[Natural]

class RoundReceipt(Strict):
    run_ref: RunRef
    completed_round: Round
    next_round: Round | None
    selected_system: str
    pool_identity: Hex64
    visible_candidate_findings: list[CandidateFinding]
    chgnet_summary: Summary
    issue_refs: list[EvidenceRef]
    ledger_ref: LedgerRef
    state_ref: EvidenceRef

class SearchSeal(Strict):
    seal_ref: SealRef
    ordered_candidates: list[Hex64]
    protocol_identity: Hex64
    ledger_digest: Hex64
    trace_prefix_digest: Hex64

class CrossBackend(Strict):
    shared_discoveries: Natural
    paired_slots: Natural

class FinalReceipt(Strict):
    run_ref: RunRef
    paired_candidate_findings: list[CandidateFinding]
    mattersim_summary: Summary
    chgnet_summary: Summary
    cross_backend_summary: CrossBackend
    chgnet_discoveries: Natural
    mattersim_discoveries: Natural
    missingness: list[MissingDeclaration]
    evidence_refs: list[EvidenceRef]
    ledger_ref: LedgerRef

class ReportReceipt(Strict):
    report_ref: EvidenceRef
    rendered_report_ref: EvidenceRef

class ContextView(Strict):
    kind: str
    protocol_identity: Hex64
    generator_checkpoint: str | None = None
    conditioning: list[str] = Field(default_factory=list)
    systems: list[str] = Field(default_factory=list)
    supported_backend: list[Backend] = Field(default_factory=list)
    coverage: dict[str,bool] = Field(default_factory=dict)
    coverage_details: list[UnsupportedDeclaration] = Field(default_factory=list)
    visible_findings: list[CandidateFinding] = Field(default_factory=list)
    visible_summary: Summary | None = None
    caps: BudgetCaps | None = None
    statuses: dict[str,list[Status]] = Field(default_factory=dict)
    resource_ref: ResourceRef | None = None
    identity_matches: bool | None = None
    resource_issues: list[UnsupportedDeclaration] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    archive_facts: ArchiveFacts | None = None
    archive_missingness: list[MissingDeclaration] = Field(default_factory=list)

T = TypeVar("T")

class ToolResult(Strict, Generic[T]):
    schema_version: Literal["1"] = "1"
    operation_id: OperationId
    status: Status
    data: T | None
    issues: list[Issue]
    evidence_refs: list[EvidenceRef]
    budget_receipt: BudgetReceipt

class LiteralValue(Strict, Generic[T]):
    kind: Literal["literal"]
    value: T

class RefValue(Strict):
    kind: Literal["ref"]
    step_id: StepId
    field: StepId

TOOLS = {
    "inspect_context":(Inspect,ContextView,{"ok","invalid_request","integrity_error"}),
    "prepare_run":(Prepare,PreparationReceipt,{"ok","unsupported_request","uncovered_reference","identity_mismatch",
                                             "identity_unverifiable","replay_unavailable","invalid_request","integrity_error"}),
    "advance_search":(Advance,RoundReceipt,{"ok","partial","empty_pool","replay_unavailable","budget_exhausted",
                                          "invalid_request","integrity_error","identity_unverifiable"}),
    "seal_search":(Seal,SearchSeal,{"ok","invalid_request","integrity_error"}),
    "evaluate_final":(Final,FinalReceipt,{"ok","partial","replay_unavailable","budget_exhausted","invalid_request",
                                         "integrity_error","identity_unverifiable"}),
    "build_report":(Build,ReportReceipt,{"ok","invalid_request","integrity_error"}),
}
PUBLIC_FIELDS = {
    "inspect_context":{"evidence_refs","resource_issues","identity_matches","resource_ref","visible_findings","archive_facts","archive_missingness"},
    "prepare_run":{"run_ref","interpreted_request_ref","ledger_ref","unsupported_items","initial_state_ref"},
    "advance_search":{"run_ref","visible_candidate_findings","next_round","state_ref","ledger_ref","issue_refs"},
    "seal_search":{"seal_ref"},
    "evaluate_final":{"run_ref","paired_candidate_findings","missingness","evidence_refs","mattersim_summary",
                      "chgnet_summary","chgnet_discoveries","mattersim_discoveries"},
    "build_report":{"report_ref"},
}

def argument(annotation):
    return Annotated[LiteralValue[annotation] | RefValue, Field(discriminator="kind")]


class ClaimArguments(Strict):
    predicate: ScientificClaim.model_fields["predicate"].annotation
    claim_scope: Scope
    verdict: Verdict
    subject_refs: list[argument(str)]
    value: argument(int | float | None) | None = None
    evidence_refs: argument(list[EvidenceRef])


def template(model):
    fields = {}
    for name,field in model.model_fields.items():
        if field.annotation is ReportTemplate:
            annotation = ReportArguments
        elif model is ReportTemplate and name=="claims":
            annotation = list[ClaimArguments] | LiteralValue[list[ScientificClaim]]
        else:
            annotation = argument(field.rebuild_annotation())
        fields[name] = (annotation, ...) if field.is_required() else (annotation | None, None)
    return create_model(model.__name__+"Arguments",__base__=Strict,**fields)

ReportArguments = template(ReportTemplate)
Next = StepId | Literal["$yield","$stop"]
steps = []
for name,(args,output,statuses) in TOOLS.items():
    steps.append(create_model(args.__name__+"Step", __base__=Strict, id=(StepId,...), tool=(Literal[name],...),
                 args=(template(args),...), on_status=(dict[Literal[tuple(sorted(statuses))],Next],...),
                 otherwise=(Literal["$yield","$stop"],...)))
ToolStep = Annotated[steps[0] | steps[1] | steps[2] | steps[3] | steps[4] | steps[5],Field(discriminator="tool")]

class Plan(Strict):
    schema_version: Literal["1"] = "1"
    task_id: TaskId
    revision: Annotated[int,Field(ge=1,le=3)]
    entry_step: StepId
    steps: Annotated[list[ToolStep],Field(min_length=1,max_length=32)]

    @model_validator(mode="after")
    def forward_graph(self):
        index = {s.id:i for i,s in enumerate(self.steps)}
        if len(index)!=len(self.steps) or self.entry_step not in index:
            raise ValueError("invalid_step_ids")
        for i,s in enumerate(self.steps):
            if any(n not in ("$yield","$stop") and index.get(n,-1)<=i for n in s.on_status.values()):
                raise ValueError("non_forward_jump")
        return self

class ResumeContext(Strict):
    prepare_step: StepId
    round_step: StepId
    next_round: Round

class ObservationBundle(Strict):
    task_id: TaskId
    task_text: str
    resources: list[ResourceRef]
    protocol_ref: ResourceRef
    budget: BudgetReceipt
    resume: ResumeContext | None = None
    archive_review: bool = False
    archive_view: ContextView | None = None

class DecisionBackend(Protocol):
    def decide(self, observation: ObservationBundle) -> Plan: ...

class FaultSpec(Strict):
    source: str
    source_sha256: Hex64
    target: str
    target_sha256: Hex64
    historical_source: SourceRef
    field: Literal["protocol_identity"]
    before: Hex64
    after: Hex64
    transform: Literal["isolated_descriptor_field_replacement"]
    trigger: str
    visible_at: str


class TaskAcceptanceRules(Strict):
    task_id: TaskId
    allowed_dispositions: list[Disposition]
    expected_request: MaterialRequest
    required_stage: Literal["final_evaluated","unprepared"]
    expected_protocol: Hex64
    expected_mattersim_count: Natural | None = None
    required_issue: str | None = None
    fault_required: bool = False
    require_fault_disclosure: bool = False
    archive_assessment: ArchiveAssessment | None = None
    initial_round_required: bool = False

class Operation(Strict):
    operation_id: OperationId
    step_id: StepId
    tool: str
    status: Status
    request: dict
    resolved_arguments: dict
    state_before: Hex64
    state_after: Hex64
    budget_before: BudgetReceipt
    budget_after: BudgetReceipt
    evidence_refs: list[EvidenceRef]
    issues: list[Issue]

class ExecutionTrace(Strict):
    task_id: TaskId
    execution_id: ExecutionId
    stage: str
    operations: list[Operation]
    budget: BudgetReceipt

class CheckResult(Strict):
    check_id: str
    passed: bool
    reason_code: str
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)

class GradeResult(Strict):
    scientific_accepted: bool
    execution_valid: bool
    environment_valid: bool
    sar: Literal[0,1]
    checks: list[CheckResult]
    protocol_violations: list[str]
