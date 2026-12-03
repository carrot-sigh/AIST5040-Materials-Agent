import json,os,tempfile,unittest
from dataclasses import replace
from pathlib import Path
from materials_codex.made_plus_v2.acquisition import Feature,rank
from materials_codex.made_plus_v2.planner import route
from materials_codex.made_plus_v2.study import PILOT
from materials_codex.made_plus_v2.session import StudyBuffer
from materials_codex.made_plus_v2.service import Screen
from materials_codex.multigenerator.contracts import Limits,Objective
from workflow_bench.cli import compute_guard

def f(name,h,force,packing,system="Al-B-N"):
    return Feature(name,"AlBN",system,(("Al",.333),("B",.333),("N",.334)),packing,(1.,),h,force,h+.02*max(0,force-.5))

class Tests(unittest.TestCase):
    def test_frozen_orders_and_pareto(self):
        a=f("a",.02,5,.04);b=f("b",.04,1,.05);c=f("c",.05,2,.03)
        self.assertEqual(rank([c,b,a],"original"),[b,c,a])
        self.assertEqual(rank([c,b,a],"stability"),[a,b,c])
        self.assertEqual(rank([c,b,a],"pareto"),[a,b,c])
        self.assertEqual(rank([b,a,c],"pareto"),rank([c,b,a],"pareto"))
        distant=replace(b,cid="d",composition=(("V",1.),))
        self.assertEqual(rank([a,distant,b],"pareto",[b])[0],distant)
        shaped=replace(b,cid="s",shape=(2.,))
        self.assertEqual(rank([shaped,b],"pareto",[b])[0],shaped)
    def test_missing_and_hidden_information(self):
        a=f("a",.1,1,.04);b=replace(a,cid="b",hull=None,force=None,baseline=None)
        for p in ("pareto","original","stability"):self.assertEqual(rank([b,a],p),[a,b])
        base=dict(candidate_id="x",formula="AlBN",chemical_system="Al-B-N",canonical_composition={"Al":1,"B":1,"N":1})
        self.assertEqual(Feature.from_candidate(base,(.1,(1.,))),Feature.from_candidate({**base,"mattersim":{"discovery_credited":True},"chgnet":{"relaxed_hull":-5}},(.1,(1.,))))
    def test_router_uses_paid_parent(self):
        x=f("x",.01,1,.1);c={"generator_id":"mattergen","mattersim":{"discovery_credited":True}}
        def r(c):return route(3,"M3",[x.system],{"x":c},{"x":x},[{"generator_id":"mattergen"}],1)
        self.assertEqual(r(c)[0]["generator_id"],"mattergen")
        q,cid=r({**c,"chgnet":{"relaxed_hull":{"value":.08},"bulk_modulus":{"value":190}}})
        self.assertEqual((q["formula"],q["n_samples"],q["max_factor"],cid),(x.formula,8,1,"x"))
    def test_real_archive_buffer_and_prepaid_visibility(self):
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp,compute_guard(Path(tmp)):
            root=Path(tmp);obj=Objective(systems=["Al-B-N"],limits=Limits(generation=16,spe=4,chgnet=2,mattersim=2))
            s=StudyBuffer(root/"episode","replay",77005,"dev",obj,PILOT,["mattergen"],cache=root/"cache")
            try:
                cs=s.checked("generate",dict(generator_id="mattergen",mode="chemical_system",system="Al-B-N",num_attempts=16))["candidates"]
                ids=[c["candidate_id"] for c in cs if c["status"]=="eligible"][:4]
                self.assertEqual(s.call("screen",{"candidate_ids":[ids[0],ids[0]]})["status"],"rejected")
                self.assertEqual(s.s["ledger"]["spe"],0)
                s.checked("screen",{"candidate_ids":ids})
                obs=s.checked("buffer",{});self.assertEqual(set(obs["acquisition"]),{"original","stability","pareto"})
                self.assertEqual(s.call("buffer",{"backend":"mattersim"})["reason"],"independent_evidence_embargo")
                self.assertEqual(s.s["ledger"]["spe"],4)
                full=s.engine.archive_round(s.s["candidates"][ids[0]]).record["screening"]["selected"]
                cid=next(c["candidate_id"] for c in cs if c["original_cif_hash"]==full[0]["cif_sha256"])
                s.checked("evaluate",{"candidate_id":cid});final=s.checked("seal",{})
                self.assertEqual(final["candidates"][0]["chgnet"]["cif_sha256"],final["candidates"][0]["mattersim"]["cif_sha256"])
                self.assertEqual(s.call("generate",{})["reason"],"search_is_sealed")
            finally:s.engine.close()
    def test_batch_schema(self):
        with self.assertRaises(ValueError):Screen.model_validate({})
        with self.assertRaises(ValueError):Screen.model_validate({"candidate_ids":["c"],"candidate_id":"c"})
        self.assertEqual(Screen.model_validate({"candidate_ids":["c"]}).candidate_ids,["c"])


    def test_cache_reuses_raw_physics_only(self):
        from materials_codex.made_plus_v2.session import CachedProvider
        from shutil import copyfile
        pilot=PILOT/"episodes/M1"
        state=json.loads((pilot/"state.json").read_text())
        c=state["candidates"][state["order"][0]]
        path=pilot/"cifs"/(c["original_cif_hash"]+".cif")
        record=json.loads(Path(c["raw_chgnet"]).read_text())
        original=pilot/"measurements/chgnet"/c["candidate_id"]/"chgnet_candidate_results.json"
        raw=json.loads(original.read_text())[0]
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
            root=Path(tmp);src=root/"measurements/chgnet"/c["candidate_id"]/original.name
            src.parent.mkdir(parents=True);copyfile(original,src)
            engine=CachedProvider(root,"live",79600,PILOT);engine.cache=root/"cache"
            counter=[]
            def reuse_source():
                counter.append(True)
                return raw,record["proof"]
            try:
                a=engine.cached(c,path,"chgnet",reuse_source)
                b=engine.cached(c,path,"chgnet",reuse_source)
                self.assertTrue(engine.hit);self.assertEqual(len(counter),1)
                self.assertEqual(a[0],b[0]);self.assertNotIn("discovery_credit",b[0])
                self.assertNotEqual(engine.identity(c,"chgnet"),engine.identity(c,"mattersim"))
                src.write_text("corrupt isolated copy")
                with self.assertRaisesRegex(RuntimeError,"physical_cache_source_integrity"):
                    engine.cached(c,path,"chgnet",reuse_source)
            finally:engine.close()
