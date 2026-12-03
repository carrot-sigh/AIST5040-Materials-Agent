"""New allocation sizes and host-side receipt checks; all science goes through StudyBuffer."""
from collections import Counter
from pathlib import Path
from .config import OLD,RANDOM,ROOT,limits,read,sha,atomic

class Integrity(ValueError):
    pass

def require(value, code):
    if not value:
        raise Integrity(code)

def reference_check():
    refs=read(OLD/"gpu_preflight.json")["reference_coverage"]
    for arm in refs.values():
        for backend in arm.values():
            src=backend["source"]
            require(sha(ROOT/src["relative_path"])==src["file_sha256"],"REFERENCE_IDENTITY")
    return refs

def finalize(home,b,m,seed):
    from materials_agent.search.runtime import aggregate
    from materials_agent.search.journal import digest
    refs=reference_check()
    s=read(home/"state.json")
    ident=s["identity"]
    expected={**limits(b),"decisions":int(m in ("M4","M5","M7","M8"))}
    require(ident["method"]==m and ident["episode"]==seed and ident["mode"]=="live" and
            ident["objective"]["limits"]==expected and ident["objective"]["systems"]==read(OLD/"protocol_frozen.json")["systems"]
            and ident["objective"]["max_hull"]==.1 and ident["objective"]["min_gpa"]==200,"ALLOCATION_IDENTITY")
    ledger=Counter()
    ops=s["operations"]
    for index,op in enumerate(ops,1):
        key=op["action"]
        component={"generate":"generation","decision":"decisions"}.get(key,key)
        charge=op["params"]["num_attempts"] if key=="generate" else 1
        require(op["index"]==index and component in expected and type(charge)==int and charge>0 and
                op["charged"]=={component:charge},"LEDGER_INTEGRITY")
        ledger.update(op["charged"])
        require(ledger[component]<=expected[component],"LEDGER_INTEGRITY")
    require(set(s["ledger"])==set(expected) and all(ledger[k]==s["ledger"][k] for k in expected),"LEDGER_INTEGRITY")
    if s["stage"]!="validated" or any(op["status"]=="started" for op in ops):
        raise ValueError("INCOMPLETE_NEEDS_RECONCILIATION")
    order=s["order"]; seal=read(home/"seal.json"); by=s["candidates"]
    expected_protocol=read(RANDOM/"method_configs.json")["science"]["protocol"]
    require(seal["protocol"]==expected_protocol,"REFERENCE_IDENTITY")
    require(seal["order"]==[[cid,by[cid]["original_cif_hash"]] for cid in order]
            and len(set(order))==len(order),"CIF_IDENTITY")
    for backend in ("chgnet","mattersim"):
        require([op["params"]["candidate_id"] for op in ops if op["action"]==backend]==order,"LEDGER_INTEGRITY")
    require(not order or all(o["action"]=="mattersim" for o in ops[-len(order):]),"SEAL_ORDER")
    require(seal["ledger"]=={**s["ledger"],"mattersim":0},"LEDGER_INTEGRITY")
    rows=[];evidence=[]
    for slot,cid in enumerate(order,1):
        c=by[cid]; h=c["original_cif_hash"]
        require(sha(home/"cifs"/(h+".cif"))==h,"CIF_IDENTITY")
        item={"slot":slot,"candidate":cid,"original_cif_sha256":h}
        for backend in ("chgnet","mattersim"):
            finding=c.get(backend) or {}
            if not c.get("raw_"+backend):
                raise ValueError("MISSING_PURCHASED_EVIDENCE")
            path=home/"evidence"/backend/(cid+".json")
            require(path.resolve()==Path(c["raw_"+backend]).resolve() and sha(path)==finding["evidence_ref"],"EVIDENCE_IDENTITY")
            receipt=read(path); raw=receipt["row"]; proof=receipt["proof"]; ref=refs[c["chemical_system"]][backend]
            require(backend==raw["backend"] and raw["slot"]==slot and raw["physical_candidate_id"]==cid
                    and raw["candidate_id"]==f"multi:r{slot}:{cid}" and finding["slot"]==slot
                    and h==finding["cif_sha256"]==raw["original_cif_sha256"]==proof["original_cif"],"CIF_IDENTITY")
            require(proof["protocol"]==expected_protocol and proof["reference_sha256"]==ref["identity"]
                    and proof["weight_sha256"]==ref["model"]["checkpoint_sha256"]
                    and raw["energy_record"]["calculation_identity"]["model"]==ref["model"],"REFERENCE_IDENTITY")
            orig=Path(raw["original_cif"])
            require(sha(orig)==h and sha(orig.parents[2]/(backend+"_candidate_results.json"))==proof["raw_sha256"],"RAW_EVIDENCE_IDENTITY")
            if finding["bulk_modulus"]["value"] is None:
                require(finding["criteria"]["bulk_modulus"]=="unknown","EOS_MISSINGNESS")
            item[backend]=finding["evidence_ref"]
            if backend=="mattersim":
                rows.append(raw)
        evidence.append(item)
    metrics=aggregate(rows,b)
    return {"sunp":metrics["operational_sunp"],"nauc":metrics["operational_nAUC"],"logical":s["ledger"],
            "dispatched":{**s["actual"],"generation":0 if m.startswith("R-") else s["actual"]["generation"]},
            "seal_sha256":sha(home/"seal.json"),"state_sha256":sha(home/"state.json"),"evidence":evidence}

def objective(b,m):
    from typing import Annotated
    from pydantic import Field
    from materials_codex.multigenerator.contracts import Limits,Objective
    class ExtendedLimits(Limits):
        generation:Annotated[int,Field(ge=0,le=200)]=200
        spe:Annotated[int,Field(ge=0,le=200)]=200
    class ExtendedObjective(Objective):
        limits:ExtendedLimits
    return ExtendedObjective(systems=read(OLD/"protocol_frozen.json")["systems"],
            limits=ExtendedLimits(**limits(b),decisions=int(m in ("M4","M5","M7","M8"))))

def phase2_inputs(root,method,seed):
    from materials_codex.baselines.random_selectors.matched import MatchedInputs,METHODS
    from materials_codex.baselines.random_selectors.audit import gather_batch
    from materials_codex.made_plus_v2.planner import route
    from materials_codex.multigenerator.contracts import Generation,derived_seed,generation_plan
    from materials_agent.search.journal import digest
    # Reuse MatchedInputs' bounded resolver and complete source verification.
    from types import SimpleNamespace
    class Inputs(SimpleNamespace):
        source=MatchedInputs.source
        verify_sources=MatchedInputs.verify_sources
    baseline,gen=METHODS[method]
    upstream=root/"budget50"/f"{baseline}-{seed}"
    if not (upstream/"verified.json").is_file():
        raise ValueError("MATCHED_SOURCE_UNAVAILABLE")
    verified=read(upstream/"verified.json")
    source=upstream/"science"
    require(sha(source/"state.json")==verified["state_sha256"],"GENERATION_SOURCE_IDENTITY")
    require(sha(source/"generation_index.json")==verified["generation_index_sha256"],"GENERATION_SOURCE_IDENTITY")
    conf=read(RANDOM/"method_configs.json")
    obj=objective(50,method); access=Counter(); schedule=[]; batches={}
    rawops=[o for o in read(source/"state.json")["operations"] if o["action"]=="generate"]
    require(len(rawops)==25,"MATCHED_SOURCE_UNAVAILABLE")
    for stage,op in enumerate(rawops):
        q=Generation.model_validate(route(stage,baseline,obj.systems,{}, {},[],seed)[0]); k=digest(q.model_dump())
        spec={"stage":stage,"request":q.model_dump(),"access":access[k],"seed":derived_seed("matched-v2",seed,q,access[k]),
              "jobs":[list(x) for x in generation_plan(q,obj)]}
        require(op["status"]=="completed" and spec["request"]==op["params"],"GENERATION_SOURCE_IDENTITY")
        batch=gather_batch(source/"generated"/str(op["index"]),spec,gen,conf["methods"][method])
        batches[k,access[k]]=batch; access[k]+=1; schedule.append(spec)
    inp=Inputs(obj=obj,source_root=source/"generated",generator=gen,config=conf["methods"][method],science=conf["science"],
               batches=batches,schedule=schedule)
    sealed_index=read(source/"generation_index.json")
    require({k:v for batch in batches.values() for k,v in batch["receipts"].items()}==sealed_index,"GENERATION_SOURCE_IDENTITY")
    return inp

def generation_index(home):
    files=("generation_metadata.json","candidate_manifest.json","jobs.json","generated.json")
    entries={str(p.relative_to(home/"generated")):sha(p) for name in files for p in (home/"generated").glob("*/"+name)}
    atomic(home/"generation_index.json",entries)
    return sha(home/"generation_index.json")

def session(root,b,m,seed):
    from materials_codex.made_plus_v2.study import StudyBuffer,PILOT,verify
    from materials_codex.baselines.random_selectors.matched import MatchedBuffer,MatchedInputs,science_identity
    from .config import jobpath
    verify(OLD)
    home=jobpath(root,b,m,seed)/"science"
    if m.startswith("R-"):
        inp=MatchedInputs(RANDOM,m,seed) if b==16 else phase2_inputs(root,m,seed)
        inp.verify_sources()
        instance=MatchedBuffer(home,m,seed,inp)
        instance.verify_science(inp.science)
        return guarded(instance),inp.schedule
    generators={"M1":["mattergen"],"M2":["chemeleon"]}.get(m,["mattergen","chemeleon"])
    instance=StudyBuffer(home,"live",seed,m,objective(b,m),PILOT,generators,cache=root/f"budget{b}"/"physical_cache")
    require(science_identity(instance.engine.a,instance.obj.systems)==read(RANDOM/"method_configs.json")["science"],"REFERENCE_IDENTITY")
    return guarded(instance),None

def guarded(instance):
    """Persist fatal evidence errors even if the original MCP/DSPy layer catches the exception."""
    original=instance.call
    measure=instance.measure
    flag=instance.root/"integrity_stop.json"
    markers=("identity","integrity","_digest","_changed","wrong_physical_cif","live_input_reference","ambiguous_prior_operation")
    def guarded_measure(cid,backend):
        try:
            return measure(cid,backend)
        except (ValueError,RuntimeError) as exc:
            if any(marker in str(exc) for marker in markers):
                atomic(flag,{"action":backend,"candidate":cid,"reason":str(exc)})
                # Buffer.seal tolerates ordinary RuntimeError for a failed evaluation.
                # Integrity (ValueError) unwinds the terminal loop before the next purchase.
                raise Integrity("SCIENTIFIC_INTEGRITY_STOP") from exc
            raise
    instance.measure=guarded_measure
    def checked(name,args):
        if flag.exists():
            raise Integrity("SCIENTIFIC_INTEGRITY_STOP")
        if name in ("screen","evaluate","seal"):
            try:
                reference_check()
            except (OSError,Integrity) as exc:
                atomic(flag,{"action":name,"reason":"REFERENCE_IDENTITY"})
                raise Integrity("REFERENCE_IDENTITY") from exc
        result=original(name,args)
        reason=result.get("reason","")
        if any(marker in reason for marker in markers):
            atomic(flag,{"action":name,"reason":reason})
            raise Integrity("SCIENTIFIC_INTEGRITY_STOP")
        return result
    instance.call=checked
    return instance

def fixed(instance,m,seed,b):
    from materials_codex.made_plus_v2.planner import fixed as frozen,route
    if b==16:
        return frozen(instance,m,seed)
    # Same 8-draw / two-purchase cadence extended from 8 to 25 batches.
    log=[]
    for stage in range(25):
        with instance.lock():
            q,parent=route(stage,m,instance.obj.systems,instance.s["candidates"],instance.features(),[e["request"] for e in log],seed)
        instance.checked("generate",q)
        for c in instance.checked("buffer",{})["candidates"]:
            if c["status"]=="eligible" and c["spe"] is None:
                instance.checked("screen",{"candidate_id":c["candidate_id"]})
        purchases=[]
        for _ in range(2):
            ranking=instance.checked("buffer",{})["acquisition"]["pareto"]
            if ranking:
                purchases.append(instance.checked("evaluate",{"candidate_id":ranking[0]}).get("evidence_ref"))
        log.append(dict(request=q,parent=parent,purchases=purchases))
        atomic(instance.root/"routing.json",log)
    return instance.checked("seal",{})

