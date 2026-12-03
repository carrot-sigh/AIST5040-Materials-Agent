"""One durable experiment reservation per action; the model sees only purchased measurements."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from contextlib import contextmanager
import json,time,shutil,fcntl
from pymatgen.core import Structure,Composition
from pymatgen.analysis.structure_matcher import StructureMatcher
from materials_agent.search.journal import save,digest
from materials_agent.search.crn_pool import sha
from materials_agent.search.runtime import ExperimentRunner,aggregate
from materials_agent.evaluation.v3.constraints import check_elements,ElementConstraintConfig
from materials_codex.session import finding
from .backend import Provider,read,ROOT
from .contracts import Objective,Generation,generation_plan,system_of,derived_seed

class Buffer:
    def __init__(self,root,mode,episode,method,objective,assets,allowed_generators):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.obj=objective;self.path=self.root/"state.json"
        self.ident=dict(mode=mode,episode=episode,method=method,objective=objective.model_dump(),generators=allowed_generators)
        self.engine=Provider(self.root,mode,episode,assets)
        self.matcher=StructureMatcher(**self.engine.a.config["matcher"])
        if any(s not in self.engine.a.actions for s in objective.systems):raise ValueError("uncovered_local_reference")
        self.element_config=ElementConstraintConfig.from_mapping(read(ROOT/self.engine.a.config["element_config"]))
        with self.lock():
            if not self.path.exists():
                self.s={"identity":self.ident,"stage":"open","ledger":dict.fromkeys(objective.limits.model_dump(),0),
                        "actual":dict.fromkeys(("generation","spe","chgnet","mattersim"),0),"replay_hits":0,
                        "candidates":{},"operations":[],"access":{},"order":[]}
                self.save()
            elif self.s["identity"]!=self.ident:raise ValueError("session_identity_mismatch")
    @contextmanager
    def lock(self):
        with (self.root/"session.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            if self.path.exists():self.s=read(self.path)
            yield
    def save(self):save(self.path,self.s)
    def reserve(self,key,n,name,params):
        if self.s["ledger"][key]+n>getattr(self.obj.limits,key):raise ValueError("budget_exhausted:"+key)
        if any(o["status"]=="started" for o in self.s["operations"]):raise ValueError("ambiguous_prior_operation")
        self.s["ledger"][key]+=n
        op={"index":len(self.s["operations"])+1,"action":name,"charged":{key:n},"params":params,"status":"started","start":time.time()}
        self.s["operations"].append(op);self.save();return op
    def end(self,op,status,data):
        op.update(status=status,finished=time.time(),result_digest=digest(data));self.save();return data
    def public(self,c):
        return {k:v for k,v in c.items() if k not in ("origin","raw_chgnet","raw_mattersim") and (k!="mattersim" or self.s["stage"]=="validated")}
    def call(self,name,args):
        with self.lock():
            try:
                if self.s["stage"]!="open" and name in ("generate","screen","evaluate","decision"):raise ValueError("search_is_sealed")
                if name=="capabilities":
                    caps=self.engine.capabilities()
                    return {"status":"ok","data":{"generators":{k:v for k,v in caps.items() if k in self.ident["generators"]},
                     "objective":self.obj.model_dump(),"reference_protocol":self.engine.a.protocol,"ledger":self.s["ledger"],"mode":self.ident["mode"]}}
                if name=="buffer":
                    if args.get("backend")=="mattersim" and self.s["stage"]!="validated":raise ValueError("independent_evidence_embargo")
                    return {"status":"ok","data":{"stage":self.s["stage"],"ledger":self.s["ledger"],"candidates":[self.public(c) for c in self.s["candidates"].values()]}}
                if name=="generate":data=self.generate(Generation.model_validate(args))
                elif name=="screen":data=self.measure(args["candidate_id"],"spe")
                elif name=="evaluate":data=self.measure(args["candidate_id"],"chgnet")
                elif name=="seal":data=self.seal()
                elif name=="decision":
                    op=self.reserve("decisions",1,"decision",{});data=self.end(op,"completed",{"charged":1})
                else:raise ValueError("unsupported_action")
                r={"status":"ok","data":data}
            except (ValueError,KeyError,RuntimeError,OSError) as e:r={"status":"unavailable" if "not_covered" in str(e) or "unavailable" in str(e) else "rejected","reason":str(e)}
            return {**r,"ledger":self.s["ledger"]}
    def generate(self,q):
        if q.generator_id not in self.ident["generators"] or not self.engine.capabilities()[q.generator_id]["available"]:raise ValueError("generator_unavailable")
        jobs=generation_plan(q,self.obj);key=digest([q.generator_id,q.system] if self.engine.replay else q.model_dump());idx=self.s["access"].get(key,0)
        if self.engine.replay and idx>=len(self.engine.replay.routes.get(q.system,[])):raise ValueError("replay_unavailable")
        rnd=derived_seed(self.ident["method"],self.ident["episode"],q,idx)
        op=self.reserve("generation",q.num_attempts,"generate",q.model_dump());self.s["access"][key]=idx+1
        batch=op["index"];dest=self.root/"generated"/str(batch);dest.parent.mkdir(exist_ok=True)
        if not self.engine.replay:self.s["actual"]["generation"]+=q.num_attempts
        self.save()
        try:
            rows=self.engine.generate(q,jobs,rnd,idx,dest)
            if len(rows)!=q.num_attempts:raise ValueError("generator_count_mismatch")
            out=[]
            checkpoint=self.engine.capabilities()[q.generator_id]
            ck=checkpoint.get("checkpoint") or checkpoint["composition_checkpoint_files"]["chemeleon-composition"]["sha256"]
            for i,src in enumerate(rows):
                cid=f"c{batch:03}_{i:03}"
                c={"candidate_id":cid,"generator_id":q.generator_id,"checkpoint":ck,"mode":q.mode,"conditions":q.model_dump(),"batch":batch,"attempt":i+1,"seed":src.get("actual_seed",rnd),"dispatch_seed":rnd,"origin":src,"status":"generation_failed","original_cif_hash":None,"duplicate_of":None,"spe":None,"chgnet":None,"mattersim":None}
                self.s["candidates"][cid]=c
                if src.get("path"):
                    path=Path(src["path"]);h=sha(path)
                    if h!=src["expected_sha"]:raise ValueError("generated_cif_identity")
                    target=self.root/"cifs"/(h+".cif");target.parent.mkdir(exist_ok=True)
                    if not target.exists():shutil.copyfile(path,target)
                    if sha(target)!=h:raise ValueError("buffer_copy_identity")
                    c["original_cif_hash"]=h
                    c["content_ref"]="sha256:"+h
                    try:st=Structure.from_file(target)
                    except (ValueError,TypeError):out.append(self.public(c));continue
                    comp=st.composition;arm=system_of(comp)
                    c.update(formula=comp.reduced_formula,canonical_composition=comp.get_el_amt_dict(),chemical_system=arm)
                    prev=self.duplicate(st,h,cid)
                    valid=(st.is_ordered and st.volume>0 and st.is_valid(tol=.8) and arm==q.system and
                           check_elements(set(arm.split("-")),self.element_config)["elemental_constraint_pass"] and
                           (not self.obj.exact_formula or comp.reduced_composition==Composition(self.obj.exact_formula).reduced_composition)
                           and src.get("dimension_ok",True) and src.get("composition_matches",True))
                    c["duplicate_of"]=prev["candidate_id"] if prev else None
                    c["status"]="out_of_domain" if not valid else "duplicate" if prev else "eligible"
                    if self.engine.replay:self.s["replay_hits"]+=1
                else:c["error"]=src.get("failure")
                out.append(self.public(c))
            return self.end(op,"completed",{"batch":batch,"candidates":out})
        except Exception as e:
            self.end(op,"failed",{"error":str(e)});raise RuntimeError("generation_failed:"+str(e)) from e
    def duplicate(self,structure,content_hash,candidate_id):
        for old in self.s["candidates"].values():
            if old["candidate_id"]==candidate_id or old["status"]!="eligible" or old["formula"]!=structure.composition.reduced_formula:continue
            if old["original_cif_hash"]==content_hash:return old
            path=self.root/"cifs"/(old["original_cif_hash"]+".cif")
            if sha(path)!=old["original_cif_hash"]:raise ValueError("buffer_representative_changed")
            if self.matcher.fit(structure,Structure.from_file(path)):return old
        return None

    def measure(self,cid,b):
        c=self.s["candidates"][cid]
        if c["status"]!="eligible" or c[b] is not None:raise ValueError("ineligible_or_already_purchased")
        if b=="chgnet" and len(self.s["order"])>=self.obj.limits.mattersim:raise ValueError("independent_slots_reserved")
        path=self.root/"cifs"/(c["original_cif_hash"]+".cif")
        if sha(path)!=c["original_cif_hash"]:raise ValueError("original_cif_changed")
        op=self.reserve(b,1,b,{"candidate_id":cid,"cif_sha256":sha(path)})
        if b=="chgnet":self.s["order"].append(cid)
        if not self.engine.replay:self.s["actual"][b]+=1
        self.save()
        try:
            if b=="spe":value=self.engine.screen(c,path)
            else:
                raw,proof=self.engine.physics(c,path,b)
                if raw is None:value={"availability":"not_covered",**proof}
                else:
                    if raw["original_cif_sha256"]!=c["original_cif_hash"]:raise ValueError("wrong_physical_cif")
                    slot=self.s["order"].index(cid)+1
                    raw["candidate_id"]=cid
                    ctx=SimpleNamespace(root=self.root,config={"physical":self.engine.a.config},evaluation_slots=1)
                    raw=ExperimentRunner.annotate(ctx,[raw],"multi",slot,b)[0]
                    store=self.root/"evidence"/b/(cid+".json");save(store,{"row":raw,"proof":proof})
                    value=finding(raw,sha(store));value["availability"]="evaluated";c["raw_"+b]=str(store)
            c[b]=value
            if self.engine.replay and value.get("availability")!="not_covered":self.s["replay_hits"]+=1
            return self.end(op,"completed",value)
        except Exception as e:
            c[b]={"availability":"failed","reason":str(e)};self.end(op,"failed",c[b]);raise RuntimeError(b+"_error:"+str(e)) from e
    def seal(self):
        if self.s["stage"]!="open":raise ValueError("already_sealed")
        if any(o["status"]=="started" for o in self.s["operations"]):raise ValueError("ambiguous_prior_operation")
        self.s["stage"]="sealed"
        save(self.root/"seal.json",{"order":[[cid,self.s["candidates"][cid]["original_cif_hash"]] for cid in self.s["order"]],"ledger":self.s["ledger"],"protocol":self.engine.a.protocol})
        self.save()
        for cid in self.s["order"]:
            try:self.measure(cid,"mattersim")
            except RuntimeError:
                if (self.s["candidates"][cid].get("mattersim") or {}).get("availability")!="failed":raise
        self.s["stage"]="validated";self.save()
        rows=[read(c["raw_mattersim"])["row"] for c in self.s["candidates"].values() if c.get("raw_mattersim")]
        missing=any(self.s["candidates"][cid]["mattersim"].get("availability") in ("not_covered","failed") for cid in self.s["order"])
        results=aggregate(rows,self.obj.limits.mattersim) if self.obj.limits.mattersim and not missing else None
        return {"seal":sha(self.root/"seal.json"),"metrics":results,"candidates":[self.public(c) for c in self.s["candidates"].values() if c["mattersim"]]}

