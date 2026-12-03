"""MCP input schemas and the shared scientific response envelope."""
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

Identifier = Annotated[str, Field(min_length=1, max_length=160, pattern=r"^[a-zA-Z0-9_-]+$")]
class Capabilities(Model):
    pass

class Run(Model):
    run_id: Identifier

class Generate(Run):
    chemical_system: Identifier
    generation_config_ref: Identifier

class Pool(Run):
    pool_id: Identifier

class Evaluate(Pool):
    candidate_refs: Annotated[list[Identifier], Field(max_length=4)]

class Evidence(Run):
    evidence_ref: Identifier | None = None
    view: Literal["history", "generation", "screening", "chgnet", "mattersim"]
    pool_id: Identifier | None = None

class Seal(Run):
    stop_reason: Literal["objective_assessed", "budget_reached", "insufficient_evidence", "no_legal_action"]

class Ledger(Model):
    generation: int = 0
    single_point: int = 0
    chgnet: int = 0
    mattersim: int = 0

class PropertyValue(Model):
    value: float | None
    unit: Literal["eV/atom", "GPa"]
    stage: Literal["relaxed", "eos"]
    availability: Literal["observed", "missing"]
    reason: str | None

    @model_validator(mode="after")
    def consistent(self):
        if ((self.stage == "eos") != (self.unit == "GPa")
                or (self.value is None) != (self.availability == "missing")
                or (self.value is None) != (self.reason is not None)):
            raise ValueError("inconsistent scientific measurement")
        return self


class CandidateFinding(Model):
    candidate_ref: Identifier
    cif_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    formula: str
    slot: Annotated[int, Field(ge=1, le=16)]
    backend: Literal["chgnet", "mattersim"]
    relaxed_hull: PropertyValue
    bulk_modulus: PropertyValue
    criteria: dict[str, Literal["pass","fail","unknown"]]
    discovery_credited: bool
    evidence_ref: Identifier


class Receipt(Model):
    run_id: str
    mode: Literal["live", "replay"]
    status: Literal["ok", "invalid_request", "budget_exhausted", "replay_unavailable", "integrity_error", "execution_failed"]
    stage: Literal["ready","generated","screened","generating","screening","evaluating","sealed","final","blocked"]
    reason: str | None = None
    logical: Ledger
    data: dict[str, JsonValue] = Field(default_factory=dict)

TOOLS = {
    "inspect_capabilities": (Capabilities, "Open or inspect this run. Read allowed systems, available next actions, conditioning and budgets."),
    "generate_candidates": (Generate, "Open one covered system's next raw 16-CIF generation pool. Supply the issued generation_config_ref."),
    "screen_candidates": (Pool, "Run the frozen CHGNet single-point filter/ranking on the current raw pool. Returns exact admitted refs in order."),
    "evaluate_candidates": (Evaluate, "Evaluate exactly the current ordered admitted refs with CHGNet relaxation and EOS. Consume attempts including failures."),
    "inspect_evidence": (Evidence, "Read published session evidence by view and optional pool; history summarizes tool events. Independent results require final validation."),
    "seal_and_validate": (Seal, "Irreversibly seal completed search rounds and independently evaluate their original CIFs with MatterSim. Ends search."),
}
