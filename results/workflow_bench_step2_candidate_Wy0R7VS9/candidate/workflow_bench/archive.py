"""Read-only Phase 8 adapter. Historical directories are never runner roots."""
from copy import deepcopy
from dataclasses import asdict
from functools import cached_property, lru_cache
from pathlib import Path
import json

from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from materials_agent.search.crn_pool import PoolKey, sha, verify_pool
from materials_agent.search.journal import digest
from materials_agent.search.v3_funnel import select_signed
from materials_agent.search.v3_acquisition import V3Acquisition, V3Policy
from materials_agent.search.hybrid_runner_v3 import V3Runner
from materials_agent.evaluation.v3.diagnostic_feedback import build_feedback
from materials_agent.evaluation.v3.local_reference import structure_identity
from materials_agent.evaluation.v3.discovery_pilot import classify_near_hull
from materials_agent.evaluation.reference_loader import load_reference, TRI2024_SHA256

from .contracts import OccurrenceIdentity, PhysicalIdentity, SourceRef

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p/"benchmark/phase4-v2/frozen/benchmark.json").is_file())
FORMAL = ROOT / "results/v36_crn_formal5"
PRESET = ROOT / "results/phase8_preflight/core-effective-preset.json"
BENCH = ROOT / "benchmark/phase4-v2/frozen/benchmark.json"
MODE = "non_llm_prior"
SEEDS = (77001,77002,77003,77004,77005)
METHODS = (MODE,"linucb","random","direct_llm_diagnostic")

class ArchiveError(Exception):
    def __init__(self, code, status="integrity_error"):
        super().__init__(code)
        self.code, self.status = code,status

def require(condition, code, status="integrity_error"):
    if not condition:
        raise ArchiveError(code,status)

def load(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise ArchiveError("archive_record_missing","replay_unavailable") from exc

def source(path, pointer=""):
    return SourceRef(relative_path=str(path.relative_to(ROOT)),file_sha256=sha(path),record_pointer=pointer)

class Archive:
    def __init__(self):
        self.plan = load(PRESET)["effective_plan"]
        self.identity = load(FORMAL/"run_identity.json")
        self.benchmark = load(BENCH)
        self.config = self.benchmark["physical"]
        action = self.plan["action_space"]
        self.pool_path = ROOT/action["reference_action_pool"]
        self.coverage_path = ROOT/action["audit"]
        self.novelty_path = (ROOT/self.benchmark["paths"]["novelty_reference"]).resolve()
        require(sha(self.pool_path)==action["reference_action_pool_sha256"],"action_pool_hash")
        self.pool = load(self.pool_path)
        self.actions = {a["chemical_system"]:a for a in self.pool["actions"] if a["executable"]}
        self.safe_pool = {"executable_systems":self.pool["executable_systems"],"actions":[
            {"chemical_system":a["chemical_system"],"executable":a["executable"],
             "full_reference_count":a["full_reference_count"],
             "coverage":{"missing_subsystems":a["coverage"]["missing_subsystems"]},
             "backends":{"chgnet":{k:a["backends"]["chgnet"][k] for k in ("successful","failed")}}}
             for a in self.actions.values()]}
        self.protocol = digest({"physical":self.config,"action_pool":sha(self.pool_path),
                               "reward":self.plan["search_reward"],"acquisition":self.plan["acquisition"],
                               "generator":self.identity["generator_config_hash"],"funnel":self.plan["funnel_mode"],
                               "source_hashes":self.identity["sources"]})
        require(all(sha(ROOT/k)==v for k,v in self.identity["sources"].items()),"legacy_source_hash")
        require(self.config["bulk_modulus_threshold_gpa"]==200 and
                self.config["stability_threshold_ev_atom"]==.1,"threshold_protocol")

    def folder(self, seed, method=MODE):
        require(seed in SEEDS and method in METHODS,"archive_scope","replay_unavailable")
        return FORMAL/f"seed{seed}"/method

    def descriptor(self, seed):
        folder=self.folder(seed)
        cfg=load(folder/"run_identity.json")
        expected={"config":self.runner_config(seed),"pool_sha256":digest(self.safe_pool),"schema_version":1}
        require(cfg==expected,"historical_run_identity")
        return {"seed":seed,"protocol_identity":self.protocol,"historical_identity":source(folder/"run_identity.json").model_dump(),
                "generator_identity":self.identity["generator_config_hash"]}

    def runner_config(self,seed):
        plan=self.plan
        return {**plan["budget"],"experiment_id":plan["protocol"],"variants":[MODE],"seed":seed*1000,
                "benchmark_seed":seed,"physical":self.config,"crn_enabled":True,
                "generator_config_hash":self.identity["generator_config_hash"],"phase7_feedback":"conventional",
                "phase7_acquisition":plan["acquisition"],"diagnostic_prompt_version":plan["diagnostic_prompt_version"],
                "funnel_mode":plan["funnel_mode"],"search_reward":plan["search_reward"],"model_api":self.identity["model_api"]}

    @lru_cache(maxsize=32)
    def reference(self,system,backend):
        a=self.actions[system]["backends"][backend]
        root=ROOT/a["artifact_directory"]
        manifest,report=root/"bounded_reference_manifest.json",root/f"{backend}_references.json"
        require(sha(manifest)==a["frozen_manifest_sha256"] and sha(report)==a["reference_report_sha256"],
                "reference_manifest_hash")
        frozen=load(manifest)
        evidence=load(report)
        selected=set(frozen["nested_sets"]["expanded_all"])
        included=set(frozen["included_structure_hashes"])
        rows=[r for r in frozen["records"] if r["structure_sha256"] in included]
        require(len(rows)==len(evidence["records"]),"reference_mapping")
        fields=("cache_key","status","total_energy_ev","composition","reference_version")
        physical=[{k:r.get(k) for k in fields} for m,r in zip(rows,evidence["records"]) if m["structure_sha256"] in selected]
        version=digest(sorted(physical,key=lambda r:str(r["cache_key"])))
        return evidence["model_identity"],version,digest([sha(manifest),sha(report),version]),source(report)

    @cached_property
    def novelty(self):
        return load_reference(self.novelty_path)

    @lru_cache(maxsize=512)
    def novel(self, system, relaxed_path, expected_hash, formula):
        require(sha(relaxed_path)==expected_hash,"relaxed_cif_hash")
        crystal=Structure.from_file(relaxed_path)
        impl=self.novelty.impl
        if formula not in impl.num_entries_by_chemsys_reduced_formulas.get(system,{}):
            return ()
        matcher=StructureMatcher(**self.config["matcher"])
        entries=impl.get_entries_by_chemsys_reduced_formula(system,formula)
        return tuple(str(e.entry_id) for e in entries if matcher.fit(crystal,e.structure))

    def search_record(self,seed,number,method=MODE):
        folder=self.folder(seed,method)
        rel=f"trajectories/{method}/round-{number}.json"
        path=folder/rel
        record=load(path)
        seal=load(folder/"seals"/f"{method}.json")
        require(digest(seal["files"])==seal["trajectory_sha256"] and
                digest(record)==seal["files"][rel],"historical_search_hash")
        key=PoolKey(**record["generation"]["crn"]["crn_pool_key"])
        directory=folder/"physical"/key.identifier
        require(key.seed==seed and key.identifier==record["generation"]["key"] and
                key.generator_config_hash==self.identity["generator_config_hash"],"crn_key")
        manifest_hash, manifest=verify_pool(directory/"generation",key)
        require(manifest_hash==record["generation"]["crn"]["pool_manifest_sha256"],"crn_manifest")
        ranked=select_signed(record["screening"]["rows"])
        require(ranked==record["screening"]["selected"],"legacy_top4_differs","replay_unavailable")
        members={x["candidate_id"]:x["cif_sha256"] for x in manifest["candidates"]}
        require(all(members.get(r["candidate_id"])==r["cif_sha256"] for r in ranked),"selected_cif_identity")
        return record,key,directory,path

    def physical_rows(self,seed,number,backend,record,key,directory,method=MODE,*,recompute_novelty=False):
        folder=self.folder(seed,method)
        raw_path=directory/f"{backend}_candidate_results.json"
        raw=load(raw_path)
        if backend=="chgnet":
            path=folder/f"trajectories/{method}/round-{number}.json"
            annotated=record["candidates"]
        else:
            name=f"final/{method}/round-{number}.json"
            path=folder/name
            receipt=load(folder/"oracle-receipt.json")
            reservation=folder/"mattersim_reservation.json"
            require(sha(path)==receipt[name] and sha(reservation)==receipt["mattersim_reservation.json"] and
                    load(reservation)["trajectory_sha256"]==load(folder/"seals"/f"{method}.json")["trajectory_sha256"],
                    "independent_final_seal")
            annotated=load(path)
        require(len(raw)==len(annotated)==len(record["screening"]["selected"]),"full_slot_coverage","replay_unavailable")
        result=[]
        model,version,ref_id,ref_source=self.reference(key.chemical_system,backend)
        for i,(r,a,s) in enumerate(zip(raw,annotated,record["screening"]["selected"])):
            r=deepcopy(r)
            e=r["energy_record"]
            h=r["hull_sensitivity"]["expanded_all"]
            eos=r["eos"] or {}
            cif=directory/"generation/candidate_pool"/s["cif_path"]
            require(sha(cif)==s["cif_sha256"]==r["original_cif_sha256"]==a["original_cif_sha256"] and
                    r["candidate_id"]==s["candidate_id"]==a["physical_candidate_id"] and
                    a["slot"]==(number-1)*4+i+1,"candidate_input_or_slot")
            require(all(r[k]==a[k] for k in ("energy_record","eos","hull_sensitivity")),"raw_physical_record_changed")
            require(r["backend"]==backend and e["calculation_identity"]["model"]==model and
                    h.get("reference_hull_version")==version and e.get("reference_version")==self.config["reference_version"],
                    "backend_reference_identity")
            require(not eos or eos.get("config")==self.config["eos"],"eos_config_identity")
            require(e["calculation_identity"]["relaxation"]["fmax_ev_ang"]==self.config["eos"]["fmax_ev_ang"] and
                    e["calculation_identity"]["relaxation"]["max_ionic_steps"]==self.config["eos"]["max_ionic_steps"],
                    "relaxation_config_identity")
            require(e["input_structure_sha256"]==structure_identity(Structure.from_file(cif)),
                    "preprocessing_identity")
            r["components"]=dict(element=s["elemental_constraint_pass"],
                near_hull_local=classify_near_hull(h,.1)["pass"],
                bulk_modulus=eos["bulk_modulus_gpa"]>200 if eos.get("status")=="success" else None,
                novel=None,unique=True if e["status"]=="success" else None)
            if e["status"]=="success":
                relaxed=Path(e["relaxed_cif"])
                require(relaxed.is_relative_to(folder) and sha(relaxed)==e["relaxed_cif_sha256"],"relaxed_cif_hash")
                if recompute_novelty:
                    collisions=self.novel(key.chemical_system,relaxed,e["relaxed_cif_sha256"],r["formula"])
                    require(set(collisions)==set(r["novelty_collision_ids"]),"novelty_replay_differs")
                    r["components"]["novel"]=not collisions
            if backend=="chgnet":
                r["v3_prefilter"]=s["v3_prefilter"]
                r["archive_single_point"]={k:s.get(k) for k in ("spe_status","spe_signed_hull_distance_ev_atom",
                                                                "spe_max_force_ev_ang")}
            pi=PhysicalIdentity(original_cif_sha256=sha(cif),input_structure_sha256=e["input_structure_sha256"],
                backend=backend,model_sha256=digest(model),weight_sha256=model["checkpoint_sha256"],
                preprocessing_sha256=digest({"structure_identity":"v3","reference":e["reference_version"]}),
                single_point_sha256=digest({"funnel":self.plan["funnel_mode"],"sources":self.identity["sources"]}),
                relaxation_sha256=digest(e["calculation_identity"]),eos_sha256=digest(self.config["eos"]),
                reference_sha256=ref_id,scientific_protocol_sha256=self.protocol)
            occurrence=OccurrenceIdentity(run=FORMAL.name,method=method,seed=seed,round=number,
                      pool=key.identifier,pull_index=key.pull_index,slot=a["slot"],physical_identity=pi)
            result.append((r,occurrence,[source(raw_path,f"/{i}"),source(path,f"/{'candidates/' if backend=='chgnet' else ''}{i}"),
                                        source(cif),ref_source,source((ROOT/ref_source.relative_path).parent / "bounded_reference_manifest.json")]))
        return result

    def archived_slot(self, seed, method, number, slot, backend):
        """Read a host-selected observation from a verified completed trajectory."""
        folder=self.folder(seed,method)
        require(load(folder/"status.json")["evaluation_status"]=="completed","archive_final_incomplete")
        record,key,directory,_=self.search_record(seed,number,method)
        rows=self.physical_rows(seed,number,backend,record,key,directory,method)
        for raw,identity,refs in rows:
            if identity.slot==slot:
                annotated=(record["candidates"] if backend=="chgnet"
                           else load(folder/f"final/{method}/round-{number}.json"))
                # Use the real historical qualification and credit, not the primary search policy.
                saved=next(row for row in annotated if row["slot"]==slot)
                return saved,identity,[*refs,source(folder/"status.json"),
                                        source(folder/f"seals/{method}.json"),
                                        source(folder/"oracle-receipt.json")]
        raise ArchiveError("archive_slot_missing","replay_unavailable")

    def external_coverage(self):
        """Reconcile registered historical counts against the original Phase 4 rounds."""
        aggregate=ROOT/"results/phase8_report_assets/external_generator_coverage.json"
        audit=ROOT/"results/phase8_preflight/external_dependency_audit.json"
        context=ROOT/"configs/v3_crn_dev.json"
        domains=set(load(context)["action_space"]["systems"])
        require(domains==set(self.actions),"external_coverage_domain_mismatch")
        totals=dict(generated=0,valid=0,in_domain=0,chgnet_slots=0,mattersim_slots=0)
        refs=[source(aggregate,"/mattergen_direct"),source(audit,"/bulk_modulus"),source(context)]
        for seed in (103,104,105,106,107):
            folder=ROOT/f"results/formal_phase4_v2/seed{seed}/direct"
            for rnd in range(1,5):
                search=folder/f"trajectories/direct/round-{rnd}.json"
                final=folder/f"final/direct/round-{rnd}.json"
                raw=load(search)
                rows=raw["screening"]["rows"]
                totals["generated"]+=len(rows)
                totals["valid"]+=sum(r.get("structural_validity") is True for r in rows)
                totals["in_domain"]+=sum(r.get("chemical_system") in domains for r in rows)
                totals["chgnet_slots"]+=len(raw["candidates"])
                totals["mattersim_slots"]+=len(load(final))
                refs.extend((source(search),source(final)))
        require(totals==load(aggregate)["mattergen_direct"]
                ==load(audit)["bulk_modulus"]["historic_exact_ten_system_audit"],"external_coverage_count_mismatch")
        return totals,refs

    def historical_spend(self, seed, method):
        """Derive separately scoped historical charges from the sealed receipt."""
        folder=self.folder(seed,method)
        keys=["summary.json","mattersim_reservation.json",
              *(f"final/{method}/round-{n}.json" for n in range(1,5))]
        receipt=folder/"oracle-receipt.json"
        manifest=load(receipt)
        require(all(sha(folder/k)==manifest[k] for k in keys),"historical_spend_oracle_hash")
        row=load(folder/keys[0])["methods"][method]
        attempts=row["mattersim"]["attempted_slots"]
        require(attempts==load(folder/keys[1])["slots"]==sum(len(load(folder/k)) for k in keys[2:]),
                "historical_spend_slot_mismatch")
        initial={"generation":row["logical_generation_slots"],"chgnet":row["chgnet"]["attempted_slots"],
                 "mattersim":attempts}
        return initial,[source(receipt),*(source(folder/k) for k in keys)]

    def close(self):
        if "novelty" in self.__dict__:
            self.novelty.impl.cleanup()
            del self.novelty

class Replay:
    """One historical, closed path. Any divergent decision is unavailable."""
    def __init__(self,archive,seed,root):
        self.archive,self.seed=archive,seed
        root.mkdir()
        config=archive.runner_config(seed)
        self.runner=V3Runner(root,config,archive.safe_pool,None,None,None)
        self.policy=V3Policy(MODE,seed,V3Acquisition(**archive.plan["acquisition"]))
        self.rounds=[]
        self.archive_rounds=[]

    def advance(self,number):
        a=self.archive
        historical,key,directory,_=a.search_record(self.seed,number)
        selected=self.policy.select_system(self.runner.payload(MODE,self.rounds))
        expected,reservation=self.runner.reservation(number,selected["selected_chemical_system"],
                                                     [r["chemical_system"] for r in self.rounds])
        require(selected==historical["decision"] and expected==key and reservation==historical["logical_budget"],
                "frozen_policy_path_diverged","replay_unavailable")
        rows=a.physical_rows(self.seed,number,"chgnet",historical,key,directory,recompute_novelty=True)
        observed=self.runner.annotate([r[0] for r in rows],MODE,number,"chgnet")
        reward=sum(r["reward"]["reward"] for r in observed)/4
        require(reward==historical["mean_reward"] and
                [r["registry"] for r in observed]==[r["registry"] for r in historical["candidates"]],
                "legacy_search_replay_mismatch")
        scalar,_=build_feedback(observed,novelty_collisions={r["candidate_id"]:r["novelty_collision_ids"] for r in observed})
        self.rounds.append(dict(chemical_system=key.chemical_system,mean_reward=reward,
                                feedback={"scalar":scalar},candidates=observed))
        self.archive_rounds.append((historical,key,directory))
        return key,observed,rows,sum(r.get("spe_status") is not None for r in historical["screening"]["rows"])

    def final(self):
        validated=[self.archive.physical_rows(self.seed,n,"mattersim",*entry,recompute_novelty=True)
                   for n,entry in enumerate(self.archive_rounds,1)]
        result=[]
        for n,rows in enumerate(validated,1):
            actual=self.runner.annotate([r[0] for r in rows],MODE,n,"mattersim")
            historical=load(self.archive.folder(self.seed)/f"final/{MODE}/round-{n}.json")
            require([r["registry"] for r in actual]==[r["registry"] for r in historical],
                    "legacy_final_registry_mismatch")
            result.extend(zip(actual,rows))
        return result
