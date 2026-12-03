"""Read sealed source pairs; no historical observations enter a live session."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,json,sys
from scipy.stats import spearmanr
from pymatgen.core import Structure
from materials_agent.search.crn_pool import sha,verify_pool,PoolKey
from materials_agent.search.journal import save,digest
from workflow_bench.archive import Archive,ROOT
from .acquisition import Feature,geometry,rank
from .planner import route

PILOT=ROOT/"results/codex_materials_multigenerator/run_sh8n4MNC"
def read(p):return json.loads(Path(p).read_text())

class Witness(Archive):
    def folder(self,seed,method=None):
        if self.base.name not in ("v36_crn_dev","v36_crn_formal5") or (seed not in (76001,76002) and not 77001<=seed<=77005):
            raise ValueError("historical_source_scope")
        return self.base/f"seed{seed}"/method

def physical(r):
    h=r["hull_sensitivity"]["expanded_all"]
    eos=r["eos"] or {}
    hv=h.get("signed_reference_hull_distance_ev_atom") if h["valid"] else None
    kv=eos.get("bulk_modulus_gpa") if eos.get("status")=="success" else None
    stable=None if hv is None else hv<.10
    stiff=None if kv is None else kv>200
    joint=False if False in (stable,stiff) else None if None in (stable,stiff) else True
    return {"h":hv,"k":kv,"stable":stable,"stiff":stiff,"joint":joint,"eos":eos.get("status"),"failed_refs":h.get("failed_or_missing_references")}

def pilot_rows(a):
    result=[]
    for label in ("smoke","M1","M2","M3","M4","M5"):
        folder=PILOT/"episodes"/label
        s=read(folder/"state.json")
        assert s["stage"]=="validated" and read(folder/"seal.json")["order"]==[[k,s["candidates"][k]["original_cif_hash"]] for k in s["order"]]
        for cid in s["order"]:
            c=s["candidates"][cid];h=c["original_cif_hash"];assert sha(folder/"cifs"/(h+".cif"))==h
            r={"source":"pilot_smoke" if label=="smoke" else "pilot_formal","seed":s["identity"]["episode"],"method":label,"system":c["chemical_system"],"hash":h,
               "pool":str(c["batch"]),"candidate":cid,"spe_hull":(c["spe"] or {}).get("spe_signed_hull_distance_ev_atom"),"spe_force":(c["spe"] or {}).get("spe_max_force_ev_ang"),
               "packing":geometry(folder/"cifs"/(h+".cif"),h)[0]}
            for b in ("chgnet","mattersim"):
                path=Path(c["raw_"+b]); e=read(path);raw=e["row"];pr=e["proof"]
                model,version,ref,_=a.reference(c["chemical_system"],b)
                assert sha(path)==c[b]["evidence_ref"] and pr["original_cif"]==h==raw["original_cif_sha256"] and pr["protocol"]==a.protocol
                assert pr["reference_sha256"]==ref and pr["weight_sha256"]==model["checkpoint_sha256"]
                assert raw["backend"]==b and raw["hull_sensitivity"]["expanded_all"]["reference_hull_version"]==version
                assert sha(folder/"measurements"/b/cid/(b+"_candidate_results.json"))==pr["raw_sha256"]
                r.update({b+"_"+k:v for k,v in physical(raw).items()})
                r.update({b+"_source":str(path.relative_to(ROOT)),b+"_ref":ref,b+"_weight":model["checkpoint_sha256"],b+"_credit":c[b]["discovery_credited"]})
            result.append(r)
    return result

def rate(rows,key):
    vals=[r[key] for r in rows if r.get(key) is not None]
    return {"pass":sum(vals),"known":len(vals),"missing":len(rows)-len(vals)}

def main(out):
    a=Witness();rows=pilot_rows(a);excluded=Counter();ab=[];routes=[];sets={};distinct_views=defaultdict(dict)
    design=read(out/"design.json")
    for name in ("v36_crn_dev","v36_crn_formal5"):
        a.base=ROOT/"results"/name
        for path in sorted(a.base.glob("seed*/*/trajectories/*/round-*.json")):
            folder=path.parents[2];method=folder.name;seed=int(folder.parent.name[4:]);n=int(path.stem.split("-")[-1])
            if read(path)["chemical_system"] in design["systems"]:
                excluded[name]+=1;continue
            rec=read(path);key=PoolKey(**rec["generation"]["crn"]["crn_pool_key"]);rd=folder/"physical"/key.identifier
            seal=read(folder/"seals"/(method+".json"))
            assert digest(rec)==seal["files"][str(path.relative_to(folder))] and digest(seal["files"])==seal["trajectory_sha256"]
            assert key.seed==seed and key.generator_config_hash==a.identity["generator_config_hash"]
            mh,manifest=verify_pool(rd/"generation",key)
            assert mh==rec["generation"]["crn"]["pool_manifest_sha256"]
            members={x["candidate_id"]:x["cif_sha256"] for x in manifest["candidates"]}
            assert all(members[s["candidate_id"]]==s["cif_sha256"] for s in rec["screening"]["selected"])
            pairs=[a.physical_rows(seed,n,b,rec,key,rd,method) for b in ("chgnet","mattersim")]
            board={};domain=key.chemical_system
            for sp,(c,ci,cr),(m,mi,mr) in zip(rec["screening"]["selected"],*pairs):
                h=sp["cif_sha256"];cid=sp["candidate_id"];cif=rd/"generation/candidate_pool"/sp["cif_path"]
                assert h==c["original_cif_sha256"]==m["original_cif_sha256"]
                f=Feature.from_candidate(dict(candidate_id=cid,formula=c["formula"],chemical_system=domain,spe=sp,canonical_composition=Structure.from_file(cif).composition.get_el_amt_dict()),geometry(cif,h))
                r={"source":name,"seed":seed,"method":method,"pool":key.identifier,"system":domain,"hash":h,"candidate":cid,
                      "spe_hull":f.hull,"spe_force":f.force,"packing":f.packing}
                for b,raw,occ,refs in (("chgnet",c,ci,cr),("mattersim",m,mi,mr)):
                    r.update({b+"_"+k:v for k,v in physical(raw).items()})
                    ident=occ.physical_identity.model_dump(); model,_,ref,_=a.reference(domain,b)
                    r.update({b+"_source":refs[0].relative_path+"#"+refs[0].record_pointer,b+"_ref":ref,b+"_weight":model["checkpoint_sha256"]})
                rows.append(r);board[cid]=(f,r)
            if name=="v36_crn_dev":
                # Same labeled opportunity set for all rankers; one vote per distinct observed pool and subset.
                signature=(key.identifier,tuple(sorted(x[1]["hash"] for x in board.values())))
                if signature in sets:continue
                sets[signature]=True
                for pol in ("original","stability","pareto"):
                    f=rank([t[0] for t in board.values()],pol)[0]
                    r=board[f.cid][1];ab.append(dict(seed=seed,pool=key.identifier,system=domain,policy=pol,choice=r["hash"],joint=r["mattersim_joint"],stable=r["mattersim_stable"],stiff=r["mattersim_stiff"]))
                features={k:v[0] for k,v in board.items()}
                candidates={k:{"generator_id":"mattergen","chgnet":{"relaxed_hull":{"value":r["chgnet_h"]},"bulk_modulus":{"value":r["chgnet_k"]}}} for k,(_,r) in board.items()}
                for router in ("flat","M3"):
                    request,parent=route(3,router,[domain],candidates,features,[{"generator_id":"mattergen"}],seed)
                    routes.append(dict(seed=seed,pool=key.identifier,router=router,request=request,parent=parent,independent_counterfactual=None))
    a.close()
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with (out/"historical_physics_diagnostics.csv").open("w") as f:
        wr=csv.DictWriter(f,fields);wr.writeheader();wr.writerows(rows)
    stats={}
    for name in sorted({r["source"] for r in rows}):
        obs=[r for r in rows if r["source"]==name]
        grouped=defaultdict(list)
        for r in obs:
            grouped[(r["hash"],r["chgnet_ref"],r["mattersim_ref"],r["chgnet_weight"],r["mattersim_weight"])].append(r)
        unique=[];conflicts=Counter()
        for g in grouped.values():
            c=dict(g[0])
            for k in ("spe_hull","spe_force","packing",*(b+"_"+v for b in ("chgnet","mattersim") for v in ("stable","stiff","joint"))):
                values={r[k] for r in g}
                if len(values)>1:c[k]=None;conflicts[k]+=1
            unique.append(c)
        def measures(obs):
            metrics={b+"_"+v:rate(obs,b+"_"+v) for b in ("chgnet","mattersim") for v in ("stable","stiff","joint")}
            for v in ("stable","stiff","joint"):
                paired=[(r["chgnet_"+v],r["mattersim_"+v]) for r in obs if None not in (r["chgnet_"+v],r["mattersim_"+v])]
                metrics["agreement_"+v]={"equal":sum(x==y for x,y in paired),"paired":len(paired)}
            return metrics
        assoc={}
        for k in ("spe_hull","spe_force","packing"):
            for v in ("stable","stiff","joint"):
                vals=[(r[k],r["mattersim_"+v]) for r in unique if r[k] is not None and r["mattersim_"+v] is not None]
                rho=None
                if len({v[1] for v in vals})>1 and len({v[0] for v in vals})>1:rho=float(spearmanr(*zip(*vals)).statistic)
                assoc[k+"_"+v]={"n":len(vals),"spearman":rho}
        stats[name]={"events":len(obs),"physical_inputs":len(unique),"occurrence_metrics":measures(obs),"physical_metrics":measures(unique),
                     "repeat_disagreement_fields":dict(conflicts),"association_on_unique_known":assoc,
                     "seeds":sorted({r["seed"] for r in obs}),"systems":sorted({r["system"] for r in obs})}
    save(out/"p0_validation.json",{"historical":stats,"omitted_P2_system_rounds":dict(excluded),"ablation_A":ab,"ablation_B":routes,
         "calibrated":False,"reason":"Only two eligible development seeds. Three disjoint seed partitions with adequate positives and negatives are unavailable. Historical formal labels reserved for descriptive diagnostics.",
         "selection":"only purchased, already labeled inputs; within-pool comparisons conditioned on old full-selection policy; different repeated values retained at occurrence level"})
if __name__=="__main__":main(Path(sys.argv[1]))

