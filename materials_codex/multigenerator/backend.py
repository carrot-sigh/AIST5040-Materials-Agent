"""Explicit replay/live backends. Original CIFs and one-backend local references are immutable."""
import json,os,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
from pymatgen.core import Structure
from pymatgen.analysis.phase_diagram import PDEntry,PhaseDiagram
from materials_agent.search.journal import Journal,digest,save
from materials_agent.search.crn_pool import PoolKey,sha
from materials_agent.search.v3_funnel import V3PhysicalPipeline
from materials_agent.tools.mattergen_conditioned import generate_conditioned,ConditionedGenerationConfig,CHECKPOINT_SHA256
from materials_codex.adapters import ReplayAdapter
from workflow_bench.archive import Archive,ROOT,require

def read(p):return json.loads(Path(p).read_text())

class Provider:
    def __init__(self,root,mode,episode,assets):
        self.root,self.mode,self.assets=root,mode,assets
        self.a=Archive();self.pipes={};self.replay=None
        if mode=="replay":self.replay=ReplayAdapter(self.a,episode,root)
        elif mode!="live":raise ValueError("unknown_mode")
        self.checkpoint=Path(self.a.benchmark["paths"]["mattergen"])
    def capabilities(self):
        weights={}
        for k in ("chemeleon-composition","clip-composition","text-encoder"):
            path=self.assets/"weights"/(k+".json")
            if path.exists():weights[k]=read(path)
        installed=len(weights)==3
        return {"mattergen":{"generator_version":self.a.identity["generator_config_hash"],"checkpoint":CHECKPOINT_SHA256,
            "modes":["chemical_system"],"condition_keys":["chemical_system","energy_above_hull"],"exact_composition":False,"symmetry":False,"text":False,
            "available":self.mode=="replay" or (self.checkpoint/"checkpoints/last.ckpt").is_file(),"runtime":self.mode},
            "chemeleon":{"generator_version":"df4c67449265f5dfad66b1300ba438b35b9fcb7c","upstream_modes":["exact_composition","navigate","general_text"],
            "modes":["exact_composition","navigate"] if installed and self.mode=="live" else [],
            "composition_checkpoint_files":weights,"exact_composition":"target verified on output","condition_keys":["composition","n_atoms"],"symmetry":False,"text":False,
            "available":installed and self.mode=="live","runtime":self.mode,"smoke":(self.assets/"verified_chemeleon.json").is_file(),
            "limits":{"max_natoms":40,"max_factor":13,"max_stoich":8,"max_combinations":4096},
            "unavailable_reason":None if installed and self.mode=="live" else "no_registered_chemeleon_replay" if self.mode=="replay" else "composition_checkpoint_incomplete"}}
    def generate(self,q,jobs,seed,access,dest):
        if self.mode=="replay":
            if q.generator_id!="mattergen" or (q.target_hull if q.target_hull is not None else .05)!=self.a.plan["generator"]["target_hull_ev_atom"]:raise ValueError("replay_unavailable")
            if access>=len(self.replay.routes.get(q.system,[])):raise ValueError("replay_unavailable")
            rd=self.replay.generate(PoolKey(self.replay.seed,q.system,access,self.a.identity["generator_config_hash"]))
            raw=read(rd.directory/"generation/candidate_manifest.json")
            return [{"path":str(rd.directory/"generation/candidate_pool"/x["cif_path"]),"source_id":x["candidate_id"],"expected_sha":x["cif_sha256"],
                     "pool":rd.key.identifier,"arm":q.system,"access":access,"actual_seed":rd.key.generation_seed} for x in raw[:q.num_attempts]]
        if q.generator_id=="mattergen":
            r=generate_conditioned(dest,self.checkpoint,ConditionedGenerationConfig(chemical_system=q.system,target_hull_ev_atom=q.target_hull if q.target_hull is not None else .05,
                 seed=seed,batch_size=q.num_attempts,generation_budget=q.num_attempts,candidate_prefix="mg"))
            return [{"path":str(dest/"candidate_pool"/x["cif_path"]),"expected_sha":x["cif_sha256"],"actual_seed":seed} for x in r]
        dest.mkdir()
        save(dest/"jobs.json",{"jobs":jobs,"seed":seed})
        env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","WANDB_MODE":"disabled","PYTHONDONTWRITEBYTECODE":"1"}
        with (dest/"generation.log").open("x") as log:
            subprocess.run([str(self.assets/"generator_env/bin/python"),"-B",str(Path(__file__).with_name("chemeleon_worker.py")),str(self.assets),str(dest)],
                cwd=self.assets,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
        return read(dest/"generated.json")
    def archive_round(self,c):
        meta=c["origin"]
        key=PoolKey(self.replay.seed,meta["arm"],meta["access"],self.a.identity["generator_config_hash"])
        require(key.identifier==meta["pool"],"pool_origin")
        return self.replay.generate(key)
    def pipe(self,arm,b):
        key=arm,b
        if key not in self.pipes:
            action=self.a.actions[arm];ref=action["backends"][b]
            paths={**self.a.benchmark["paths"],"energy_cache":str(self.root/"energy_cache")}
            self.pipes[key]=V3PhysicalPipeline(self.root,{"actions":[action]},self.a.config,paths,Journal(self.root/"journal"),backend=b,
                 variant="multi",funnel_mode=self.a.plan["funnel_mode"],evaluation_slots=1)
            # V3 constructor internally selects this backend's identity and checks its frozen hash.
        return self.pipes[key]
    def screen(self,c,path):
        if self.replay:
            rd=self.archive_round(c)
            r=next(z for z in rd.record["screening"]["rows"] if z["cif_sha256"]==c["original_cif_hash"] and z["candidate_id"]==c["origin"]["source_id"])
            if "spe_status" not in r:return {"availability":"not_covered","score":None}
            return {k:r.get(k) for k in ("spe_status","spe_max_force_ev_ang","spe_signed_hull_distance_ev_atom","funnel_score")}
        arm=c["chemical_system"];pipe=self.pipe(arm,"chgnet");refs=pipe.frozen[arm][1]["chgnet"]["records"]
        diagram=PhaseDiagram([PDEntry(r["composition"],r["total_energy_ev"]) for r in refs if r["status"]=="success"])
        from materials_agent.search.v3_funnel import funnel_score
        r=pipe._single_point(Structure.from_file(path),diagram)
        r["funnel_score"]=funnel_score(r["spe_signed_hull_distance_ev_atom"],r["spe_max_force_ev_ang"]) if r["spe_status"]=="success" else None
        return r
    def physics(self,c,path,b):
        if self.replay:
            rd=self.archive_round(c)
            raws=self.a.physical_rows(self.replay.seed,rd.historical_round,b,rd.record,rd.key,rd.directory,rd.method)
            for r,ident,refs in raws:
                if r["original_cif_sha256"]==c["original_cif_hash"] and r["candidate_id"]==c["origin"]["source_id"]:
                    r["components"]["novel"]=None if r["energy_record"]["status"]!="success" else not r["novelty_collision_ids"]
                    return r,{"identity":ident.physical_identity.model_dump(),"source":refs[0].model_dump()}
            return None,{"reason":"no_full_measurement_for_original_cif"}
        pipe=self.pipe(c["chemical_system"],b)
        folder=self.root/"measurements"/b/c["candidate_id"];source=folder/"generation"/"candidate_pool"/path.name
        source.parent.mkdir(parents=True,exist_ok=True)
        if not source.exists():os.link(path,source)
        if sha(source)!=c["original_cif_hash"]:raise ValueError("input_digest_mismatch")
        row={"candidate_id":c["candidate_id"],"formula":c["formula"],"cif_path":source.name,"elemental_constraint_pass":True,
             "v3_prefilter":{"pass":True}}
        result=pipe.evaluate({"directory":str(folder),"key":digest([b,c["original_cif_hash"]])},c["chemical_system"],{"selected":[row]},b)[0]
        model,version,ref,_=self.a.reference(c["chemical_system"],b)
        require(result["original_cif_sha256"]==c["original_cif_hash"] and result["energy_record"]["calculation_identity"]["model"]==model,"live_input_reference")
        return result,{"protocol":self.a.protocol,"weight_sha256":model["checkpoint_sha256"],"reference_sha256":ref,
                       "raw_sha256":sha(folder/f"{b}_candidate_results.json"),"original_cif":sha(source)}
    def close(self):
        for p in self.pipes.values():p.close()
        self.a.close()

