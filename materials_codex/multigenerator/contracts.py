from typing import Annotated,Literal
from pydantic import Field,model_validator
from materials_codex.contracts import Model
from pymatgen.core import Composition,Element
from itertools import product
from materials_agent.search.journal import digest

Positive=Annotated[int,Field(ge=1,le=64)]
Count=Annotated[int,Field(ge=0,le=64)]
Generator=Literal["mattergen","chemeleon"]
class Limits(Model):
    generation:Count=64
    spe:Count=64
    chgnet:Count=16
    mattersim:Count=16
    decisions:Count=1

class Objective(Model):
    systems:list[str]
    include:list[str]=[]
    exclude:list[str]=[]
    exact_formula:str|None=None
    min_gpa:float=200.
    max_hull:float=.1
    limits:Limits
    @model_validator(mode="after")
    def coherent(self):
        if not self.systems or set(self.include)&set(self.exclude) or self.min_gpa<200 or self.max_hull>.1:
            raise ValueError("inconsistent objective or weaker discovery gates")
        for arm in self.systems:
            parts=arm.split("-")
            if parts!=sorted(set(parts)) or not all(Element.is_valid_symbol(x) for x in parts) or not set(self.include)<=set(parts) or set(self.exclude)&set(parts):
                raise ValueError("invalid allowed chemical system")
        if self.exact_formula and system_of(Composition(self.exact_formula)) not in self.systems:raise ValueError("composition outside objective")
        return self

def system_of(composition):
    return "-".join(sorted(e.symbol for e in composition.elements))

class Generation(Model):
    generator_id:Generator
    mode:Literal["chemical_system","exact_composition","navigate"]
    system:str
    formula:str|None=None
    num_attempts:Positive
    n_samples:Positive=1
    max_factor:Annotated[int,Field(ge=1,le=13)]=1
    max_natoms:Annotated[int,Field(ge=1,le=40)]=40
    max_stoich:Annotated[int,Field(ge=1,le=8)]=1
    target_hull:Annotated[float,Field(ge=0,le=1)]|None=None

def generation_plan(q,objective):
    if q.system not in objective.systems:raise ValueError("system_out_of_scope")
    if q.generator_id=="mattergen":
        if q.mode!="chemical_system" or q.formula is not None or q.max_factor!=1 or q.n_samples!=1 or q.max_stoich!=1 or q.max_natoms!=40:raise ValueError("unsupported_joint_condition")
        return [(q.system,None,q.num_attempts)]
    if q.target_hull is not None or q.mode=="chemical_system":raise ValueError("unsupported_chemeleon_condition")
    if q.mode=="exact_composition":
        if not q.formula or q.max_stoich!=1:raise ValueError("missing_or_unexpected_formula_condition")
        comp=Composition(q.formula,strict=True)
        if system_of(comp)!=q.system or any(v!=int(v) or v<=0 for v in comp.values()):raise ValueError("formula_scope")
        if objective.exact_formula and comp.reduced_composition!=Composition(objective.exact_formula).reduced_composition:raise ValueError("wrong_formula")
        comps=[comp.reduced_composition]
    else:
        if q.formula is not None:raise ValueError("unexpected_formula")
        from smact.screening import smact_validity
        elems=q.system.split("-")
        if (q.max_stoich+1)**len(elems)>4096:raise ValueError("navigation_enumeration_bound")
        # Hard exact system: upstream includes subsystems; exclude them before invocation.
        comps=sorted({Composition(dict(zip(elems,amounts))).reduced_composition for amounts in product(range(1,q.max_stoich+1),repeat=len(elems))},key=lambda x:x.alphabetical_formula)
        comps=[c for c in comps if smact_validity(c) and (not objective.exact_formula or c==Composition(objective.exact_formula).reduced_composition)]
    jobs=[(c.alphabetical_formula,int(c.num_atoms)*f,q.n_samples) for c in comps for f in range(1,q.max_factor+1) if c.num_atoms*f<=q.max_natoms]
    if not jobs:raise ValueError("no_admissible_composition")
    if sum(j[2] for j in jobs)!=q.num_attempts:raise ValueError("submitted_attempt_count_mismatch")
    return jobs

def derived_seed(method,episode,q,access):
    return int(digest([method,episode,q.generator_id,q.model_dump(),access])[:8],16)%(2**31-1)

