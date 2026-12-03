"""Stage-local V2 view over the existing persistent ledger, pipeline, registry and embargo."""
import json
from copy import deepcopy
from pathlib import Path
from materials_agent.search.crn_pool import sha
from materials_agent.search.journal import digest,save
from materials_codex.multigenerator.buffer import Buffer
from materials_codex.multigenerator.backend import Provider
from .acquisition import Feature,geometry,rank
from materials_codex.multigenerator.contracts import derived_seed

class CachedProvider(Provider):
    """Save unannotated physical rows. Registry credit is always recomputed by Buffer.measure."""
    def generate(self,q,jobs,seed,access,dest):
        effective=derived_seed("matched-v2",self.episode,q,access) if self.mode=="live" else seed
        return super().generate(q,jobs,effective,access,dest)

    def identity(self,c,b):
        model,ref_version,ref_id,_=self.a.reference(c["chemical_system"],b)
        return dict(original=c["original_cif_hash"],backend=b,protocol=self.a.protocol,model=model,
                    reference_version=ref_version,reference=ref_id,physical_config=digest(self.a.config))

    def cached(self,c,path,b,calculate):
        self.hit=False
        if self.mode!="live":
            return calculate()
        ident=self.identity(c,"chgnet" if b=="spe" else b)
        ident["stage"]=b
        folder=self.cache/digest(ident)
        record=folder/"receipt.json"
        if record.exists():
            saved=json.loads(record.read_text())
            if saved["identity"]!=ident or sha(path)!=ident["original"] or digest(saved["value"])!=saved["value_digest"]:
                raise RuntimeError("physical_cache_integrity")
            for ref,h in saved["source_hashes"].items():
                if sha(Path(ref))!=h:
                    raise RuntimeError("physical_cache_source_integrity")
            self.hit=True
            return saved["value"]
        value=calculate()
        sources={}
        if b!="spe":
            r,proof=value
            source=self.root/"measurements"/b/c["candidate_id"]/(b+"_candidate_results.json")
            if r is None or r["energy_record"]["status"]!="success":
                return value
            relaxed=Path(r["energy_record"]["relaxed_cif"])
            sources={str(relaxed):r["energy_record"]["relaxed_cif_sha256"],str(source):proof["raw_sha256"]}
        elif value.get("spe_status")!="success":
            return value
        save(record,dict(identity=ident,value=value,value_digest=digest(value),source_hashes=sources))
        return value

    def screen(self,c,path):
        return self.cached(c,path,"spe",lambda:super(CachedProvider,self).screen(c,path))

    def physics(self,c,path,b):
        return self.cached(c,path,b,lambda:super(CachedProvider,self).physics(c,path,b))

class StudyBuffer(Buffer):
    def __init__(self,*args,cache,**kwargs):
        super().__init__(*args,**kwargs)
        # Initialize the provider once with the same archive/paths as the protected adapter.
        old=self.engine
        self.engine=CachedProvider(self.root,self.ident["mode"],self.ident["episode"],old.assets)
        old.close()
        self.engine.episode=self.ident['episode']
        self.engine.cache=Path(cache)
        self.engine.hit=False

    def features(self):
        return {k:Feature.from_candidate(c,geometry(self.root/"cifs"/(c["original_cif_hash"]+".cif"),c["original_cif_hash"]))
                for k,c in self.s["candidates"].items() if c["status"]=="eligible"}

    def generate(self,q):
        if q.num_attempts>16:
            raise ValueError("maximum_16_draws_per_batch")
        result=super().generate(q)
        if self.ident["mode"]=="live":
            for item in result["candidates"]:
                c=self.s["candidates"][item["candidate_id"]]
                c["dispatch_seed"]=item["dispatch_seed"]=c["seed"]
            self.s["operations"][-1]["result_digest"]=digest(result)
            self.save()
        return result

    def measure(self,cid,b):
        self.engine.hit=False
        result=super().measure(cid,b)
        if self.engine.hit:
            self.s["replay_hits"]+=1
            self.s["actual"][b]-=1
            self.s["operations"][-1]["exact_cache_hit"]=True
            self.save()
        return result

    def checked(self,name,args):
        r=self.call(name,args)
        if r["status"]!="ok":
            raise RuntimeError(r.get("reason",r["status"]))
        return r["data"]

    def call(self,name,args):
        if name=="screen" and "candidate_ids" in args:
            ids=args["candidate_ids"]
            with self.lock():
                if self.s["stage"]!="open" or not 1<=len(ids)<=8 or len(set(ids))!=len(ids) or len(ids)+self.s["ledger"]["spe"]>self.obj.limits.spe:
                    return {"status":"rejected","reason":"batch_preconditions"}
                if any(i not in self.s["candidates"] or self.s["candidates"][i]["status"]!="eligible" or self.s["candidates"][i]["spe"] is not None for i in ids):
                    return {"status":"rejected","reason":"invalid_batch_member"}
                results=[]
                for cid in ids:
                    try:
                        results.append({"candidate_id":cid,"spe":self.measure(cid,"spe")})
                    except RuntimeError as exc:
                        return {"status":"rejected","reason":str(exc),"completed":results,"ledger":self.s["ledger"]}
                return {"status":"ok","data":results,"ledger":self.s["ledger"]}
        result=super().call(name,args)
        if result["status"]!="ok":
            return result
        if name=="capabilities":
            result["data"]["maximum_draws_per_request"]=16
            result["data"]["acquisition"]={"original":"existing SPE hull-plus-force score","stability":"signed SPE hull, force tie-break",
                "pareto":"low hull, low force, high atoms per volume; composition and geometry separation from prior purchases break ties",
                "screen":"accepts one candidate_id or up to eight explicit candidate_ids"}
        if name=="buffer":
            with self.lock():
                feats=self.features()
                used=[feats[k] for k in self.s["order"]]
                open_features=[f for k,f in feats.items() if k not in self.s["order"]]
                result["data"]["acquisition"]={p:[f.cid for f in rank(open_features,p,used)] for p in ("original","stability","pareto")}
                for c in result["data"]["candidates"]:
                    k=c["candidate_id"]
                    if k in feats:
                        c["atoms_per_angstrom3"]=feats[k].packing
                        c["shape_descriptor"]=feats[k].shape
        return result

