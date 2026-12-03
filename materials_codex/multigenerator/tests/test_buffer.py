"""No fabricated scientific positives: labels in the duplicate mutation test are explicitly synthetic."""
import os,tempfile,unittest,json
from pathlib import Path
from copy import deepcopy
from pymatgen.core import Structure
from materials_codex.multigenerator.contracts import *
from materials_codex.multigenerator.buffer import Buffer
from materials_codex.multigenerator.server import SCHEMA
from workflow_bench.archive import ROOT
from workflow_bench.cli import compute_guard
ASSETS=Path(os.environ["MULTI_ASSETS"])
class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ASSETS/"tmp")
        self.dir=Path(self.temp.name);self.guard=compute_guard(self.dir);self.guard.__enter__()
        self.obj=Objective(systems=["Al-B-N","B-C-Ti"],limits=Limits(generation=32,spe=2,chgnet=3,mattersim=3))
        self.s=Buffer(self.dir,"replay",77005,"test",self.obj,ASSETS,["mattergen","chemeleon"])
    def tearDown(self):
        self.s.engine.close();self.guard.__exit__(None,None,None);self.temp.cleanup()
    def act(self,name,**args):
        r=self.s.call(name,args);self.assertEqual(r["status"],"ok",r);return r["data"]
    def q(self,**kw):
        return Generation(generator_id="chemeleon",mode="exact_composition",system="B-C-Ti",formula="Ti2BC",**kw)
    def test_sampling_multiplicity(self):
        p=generation_plan(self.q(n_samples=2,num_attempts=6,max_factor=3),self.obj)
        self.assertEqual([v[1:] for v in p],[(4,2),(8,2),(12,2)])
        with self.assertRaisesRegex(ValueError,"attempt_count"):generation_plan(self.q(n_samples=2,num_attempts=2,max_factor=3),self.obj)
        self.assertEqual(len(generation_plan(self.q(num_attempts=1),self.obj)),1)
    def test_navigation_enumeration(self):
        with self.assertRaisesRegex(ValueError,"attempt_count|no_admissible"):
            generation_plan(Generation(generator_id="chemeleon",mode="navigate",system="B-C-Ti",num_attempts=1,n_samples=2,max_stoich=2),self.obj)
    def test_unsupported_and_caps(self):
        caps=self.act("capabilities")["generators"];self.assertTrue(caps["mattergen"]["available"]);self.assertFalse(caps["chemeleon"]["available"])
        with self.assertRaisesRegex(ValueError,"unsupported"):generation_plan(self.q(num_attempts=1,target_hull=.05),self.obj)
        self.assertEqual(self.s.call("generate",self.q(num_attempts=1).model_dump())["status"],"unavailable")
        self.assertEqual(self.s.s["ledger"]["generation"],0)
    def test_real_archive_and_state(self):
        entries=self.act("generate",generator_id="mattergen",mode="chemical_system",system="Al-B-N",num_attempts=16)["candidates"]
        pool=self.s.engine.archive_round(self.s.s["candidates"][entries[0]["candidate_id"]])
        selected={r["cif_sha256"] for r in pool.record["screening"]["selected"]}
        missing=next(r["original_cif_sha256"] for r in pool.record["candidates"] if (r["eos"] or {}).get("status")=="fit_failed")
        extra=next(c for c in entries if c["status"]=="eligible" and c["original_cif_hash"] not in selected)
        ref=next(c for c in entries if c["original_cif_hash"]==missing)
        self.act("screen",candidate_id=extra["candidate_id"])
        self.assertEqual(self.act("evaluate",candidate_id=extra["candidate_id"])["availability"],"not_covered")
        self.assertEqual(self.s.call("buffer",{"backend":"mattersim"})["reason"],"independent_evidence_embargo")
        self.act("generate",generator_id="mattergen",mode="chemical_system",system="B-C-Ti",num_attempts=16)
        self.s.engine.close()
        self.s=Buffer(self.dir,"replay",77005,"test",self.obj,ASSETS,["mattergen","chemeleon"])
        observation=self.act("evaluate",candidate_id=ref["candidate_id"])
        self.assertEqual(observation["bulk_modulus"]["value"],None);self.assertEqual(observation["criteria"]["bulk_modulus"],"unknown")
        self.assertEqual(self.s.s["ledger"]["spe"],1)
        self.assertEqual(self.s.call("generate",dict(generator_id="mattergen",mode="chemical_system",system="Al-B-N",num_attempts=1))["status"],"unavailable")
        z=self.act("seal");self.assertIsNone(z["metrics"])
        paid=next(c for c in z["candidates"] if c["candidate_id"]==ref["candidate_id"])
        self.assertEqual(paid["mattersim"]["cif_sha256"],observation["cif_sha256"])
        self.assertEqual(self.s.s["ledger"]["mattersim"],2)
        self.assertEqual(self.s.call("evaluate",{"candidate_id":ref["candidate_id"]})["reason"],"search_is_sealed")
    def test_structural_matching_and_hash_guard(self):
        cs=self.act("generate",generator_id="mattergen",mode="chemical_system",system="B-C-Ti",num_attempts=16)["candidates"]
        c=next(x for x in cs if x["status"]=="eligible")
        p=self.s.root/"cifs"/(c["original_cif_hash"]+".cif");original=Structure.from_file(p)
        swapped=original.copy();swapped.translate_sites(list(range(len(swapped))),[.12,.2,.35])
        self.assertEqual(self.s.duplicate(swapped,"distinct-bytes","chemeleon-fixture")["candidate_id"],c["candidate_id"]);
        self.assertTrue(self.s.matcher.fit(original,swapped));self.assertNotEqual(original.as_dict(),swapped.as_dict())
        p.write_bytes(p.read_bytes()+b"\n# isolated mutation\n")
        self.assertEqual(self.s.call("evaluate",{"candidate_id":c["candidate_id"]})["reason"],"original_cif_changed")
        self.assertEqual(self.s.s["ledger"]["chgnet"],0)
    def test_limits_and_tool_parity(self):
        self.assertEqual(set(SCHEMA),{"capabilities","generate","buffer","screen","evaluate","seal"})
        self.assertEqual(self.s.call("decision",{})["status"],"ok");self.assertIn("budget_exhausted",self.s.call("decision",{})["reason"])
        with self.assertRaisesRegex(ValueError,"uncovered_local_reference"):
            Buffer(self.dir/"other","replay",77005,"test",Objective(systems=["B-C-Nb"],limits=Limits()),ASSETS,["mattergen"])
if __name__=="__main__":unittest.main(verbosity=2)

