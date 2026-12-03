"""One common action space and Pareto selector; only the deterministic routing rule varies."""
from pymatgen.core import Composition
from .acquisition import rank

def route(stage, method, systems, candidates, features, previous, seed):
    """Inputs exclude independent evidence. Existing full results may nominate a composition."""
    arm=systems[(stage+(seed%len(systems)))%len(systems)]
    broad=dict(generator_id="mattergen",mode="chemical_system",system=arm,num_attempts=8,target_hull=.05)
    if method=="M1":
        return broad,None
    def target(arm,formula):
        return dict(generator_id="chemeleon",mode="exact_composition",system=arm,formula=formula,num_attempts=8,n_samples=8,max_factor=1)
    if method in ("M2","flat"):
        if method=="flat" and stage%2==0:
            return broad,None
        return target(arm,"".join(arm.split("-"))),None
    if method!="M3":
        raise ValueError("unknown_router")
    if stage<2 or (previous and previous[-1]["generator_id"]=="chemeleon"):
        return broad,None
    parents=[]
    for cid,f in features.items():
        c=candidates[cid]
        full=c.get("chgnet") or {}
        h=(full.get("relaxed_hull") or {}).get("value")
        k=(full.get("bulk_modulus") or {}).get("value")
        if c["generator_id"]!="mattergen" or h is None or k is None:
            continue
        if Composition(f.formula).reduced_composition.num_atoms>40:
            continue
        # A single passed scientific gate warrants exploration of another structure at this ratio.
        passes=int(h<.10)+int(k>200.)
        if passes:
            repeats=sum(p.get("formula")==f.formula for p in previous)
            parents.append((-passes,repeats,max(0,h-.10)/.10+max(0,200-k)/200,cid))
    if not parents:
        return broad,None
    cid=min(parents)[-1]
    return target(features[cid].system,features[cid].formula),cid

def fixed(session,method,seed):
    from materials_agent.search.journal import save
    log=[]
    for stage in range(8):
        with session.lock():
            candidates=session.s["candidates"]
            features=session.features()
            q,parent=route(stage,method,session.obj.systems,candidates,features,[r["request"] for r in log],seed)
        session.checked("generate",q)
        new=session.checked("buffer",{})
        for c in new["candidates"]:
            if c["status"]=="eligible" and c["spe"] is None:
                session.checked("screen",{"candidate_id":c["candidate_id"]})
        picks=[]
        for _ in range(2):
            board=session.checked("buffer",{})["acquisition"]["pareto"]
            if board:
                result=session.checked("evaluate",{"candidate_id":board[0]})
                picks.append({"id":board[0],"evidence":result.get("evidence_ref")})
        log.append({"stage":stage,"request":q,"target_parent":parent,"purchases":picks})
        save(session.root/"routing.json",log)
    return session.checked("seal",{})

