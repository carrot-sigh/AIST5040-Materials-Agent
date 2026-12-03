"""Host-only creation of frozen live sessions. Sessions cannot supply a path or seed."""
from pathlib import Path
import json,os
from materials_agent.search.crn_pool import sha
from workflow_bench.archive import ROOT
from materials_codex.multigenerator.contracts import Limits,Objective
from .session import StudyBuffer
PILOT=ROOT/"results/codex_materials_multigenerator/run_sh8n4MNC"
def read(p):
    return json.loads(Path(p).read_text())
def verify(run):
    freeze=read(run/"protocol_frozen.json")
    if any(sha(ROOT/k)!=v for k,v in freeze["files"].items()):
        raise RuntimeError("frozen_identity_changed")
    return freeze
def make(run,label):
    protocol=verify(run)
    ids=protocol["allocations"]
    if label not in ids:
        raise ValueError("unfrozen_allocation")
    m,seed=ids[label]
    gens={"M1":["mattergen"],"M2":["chemeleon"]}.get(m,["mattergen","chemeleon"])
    obj=Objective(systems=protocol["systems"],limits=Limits(**protocol["limits"],decisions=int(m in ("M4","M5"))))
    os.chdir(ROOT)
    return StudyBuffer(run/"episodes"/label,"live",seed,m,obj,PILOT,gens,cache=run/"physical_cache")

