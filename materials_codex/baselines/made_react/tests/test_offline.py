"""CPU-only contracts using native schemas and real read-only replay observations."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from pydantic import ValidationError
from pymatgen.core import Structure
from materials_agent.search.registry import StructuralRegistry
from materials_codex.made_plus_v2 import service as v2
from materials_codex.made_plus_v2.session import StudyBuffer
from materials_codex.made_plus_v2.study import PILOT
from materials_codex.multigenerator import server
from materials_codex.multigenerator.contracts import Limits, Objective, generation_plan
from workflow_bench.archive import Archive, ROOT
from workflow_bench.cli import compute_guard

from materials_codex.baselines.made_react.event_logger import EventLog, digest
from materials_codex.baselines.made_react.guidance import GUIDANCE, react_instructions
from materials_codex.baselines.made_react.model_access import (
    ModelLimit, ModelSpec, budgeted_lm, create_openai_lm
)
from materials_codex.baselines.made_react.react_agent import build_react, run_react
from materials_codex.baselines.made_react.runner import DEFAULT_PLAN, admitted, read, validate
from materials_codex.baselines.made_react.tool_gateway import (
    ToolGateway, ToolLimit, catalog, tool_schema
)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class OfflineTests(unittest.TestCase):
    def test_native_schema_parity_via_mcp_tools_list(self):
        request = io.StringIO('{"id":1,"method":"tools/list"}\n')
        output = io.StringIO()
        # Invoke the real V2 schema registration. tools/list never creates a session.
        with tempfile.TemporaryDirectory() as tmp, patch.dict(server.SCHEMA), patch.dict(v2.os.environ), \
                patch.object(server.sys, "stdin", request), redirect_stdout(output):
            v2.main(Path(tmp), "M4-offline")
        self.assertEqual(json.loads(output.getvalue())["result"]["tools"], catalog())

    def test_pending_plan_and_model_configuration(self):
        plan = validate(read(DEFAULT_PLAN))
        self.assertEqual(plan["seeds"], [None] * 5)
        with self.assertRaisesRegex(RuntimeError, "benchmark_pending"):
            admitted(DEFAULT_PLAN, Path("unused.json"))
        self.assertTrue(ModelSpec().matches_codex_configuration)
        self.assertFalse(ModelSpec(model="gpt-5.1").matches_codex_configuration)
        with self.assertRaises(ValueError):
            ModelSpec(transport="mixroute")

    def test_guidance_and_dspy_tool_construction(self):
        import dspy

        with tempfile.TemporaryDirectory() as tmp, EventLog(Path(tmp) / "log", provenance="mechanics_only") as log:
            gateway = ToolGateway(None, log, max_calls=1)
            a, b = (build_react(method, gateway, max_iterations=2) for method in ("R1", "R2"))
            self.assertIsInstance(a, dspy.ReAct)
            self.assertEqual(a.max_iters, 2)
            self.assertEqual(a.tools.keys(), b.tools.keys())
            self.assertEqual(set(a.tools)-{"finish"}, {item["name"] for item in catalog()})
            self.assertIn(GUIDANCE.read_text(), react_instructions("R2"))
            self.assertNotIn(GUIDANCE.read_text(), react_instructions("R1"))

    def test_model_limits_and_offline_configuration(self):
        import dspy

        with tempfile.TemporaryDirectory() as tmp, EventLog(Path(tmp) / "log", provenance="mechanics_only") as log:
            lm = budgeted_lm(dspy.utils.DummyLM([{"answer":"local test fixture"}]), log, max_calls=1)
            lm(messages=[{"role":"user","content":"test fixture"}])
            with self.assertRaises(ModelLimit):
                lm(messages=[{"role":"user","content":"test fixture"}])
            gateway = ToolGateway(None, log, max_calls=1)
            with self.assertRaises(ValidationError):
                gateway.call("screen", {"candidate_id":"x","candidate_ids":["x"]})
            with self.assertRaises(ToolLimit):
                gateway.call("capabilities", {})
        # Only a construction check. No credential discovery and no inference.
        with patch.dict("os.environ", {"MADE_REACT_OPENAI_API_KEY":"offline-placeholder"}):
            with patch("openai.OpenAI") as constructor:
                client = constructor.return_value
                adapter = create_openai_lm(ModelSpec())
                self.assertEqual(constructor.call_args.kwargs["base_url"], "https://api.openai.com/v1")
                self.assertEqual(constructor.call_args.kwargs["max_retries"], 0)
                messages = [{"role":"user","content":"offline fixture"}]
                adapter.forward(messages=messages)
                client.responses.create.assert_called_once_with(model="gpt-6.2-sol",
                    input=messages, reasoning={"effort":"medium"}, store=False,
                    max_output_tokens=4096)

    def test_chemeleon_conditions_use_native_contract(self):
        args = dict(generator_id="chemeleon", mode="exact_composition", system="B-C-Ti",
                    formula="Ti2BC", num_attempts=4, n_samples=2, max_factor=2)
        objective = Objective(systems=["B-C-Ti"], limits=Limits())
        schema = tool_schema()["generate"][0]
        jobs = generation_plan(schema.model_validate(args), objective)
        self.assertEqual([(job[1], job[2]) for job in jobs], [(4,2),(8,2)])
        for bad in ({**args,"formula":"TiC"}, {**args,"target_hull":.02}, {**args,"num_attempts":3}):
            with self.assertRaises(ValueError):
                generation_plan(schema.model_validate(bad), objective)
        with tempfile.TemporaryDirectory() as tmp, EventLog(Path(tmp)/"log", provenance="mechanics_only") as log:
            # The double models dispatch only, with no Chemeleon physics or CIF fixtures.
            session = Mock()
            session.call.return_value = {"status":"unavailable","reason":"replay_not_covered"}
            gateway = ToolGateway(session, log, max_calls=1)
            result = gateway.call("generate", args)
            session.call.assert_called_once_with("generate",
                schema.model_validate(args).model_dump(exclude_none=True))
            self.assertEqual(result["reason"], "replay_not_covered")

    def test_real_archive_and_iterative_react(self):
        import dspy

        with tempfile.TemporaryDirectory() as tmp, compute_guard(Path(tmp)):
            root = Path(tmp)
            archive = Archive()
            systems = list(archive.actions)
            archive.close()
            obj = Objective(systems=systems,limits=Limits(generation=32,spe=4,chgnet=3,mattersim=3))
            with self.assertRaisesRegex(ValueError, "uncovered_local_reference"):
                StudyBuffer(root/"unsupported","replay",77005,"offline",
                            Objective(systems=["Li-O"],limits=Limits()),PILOT,["mattergen"],cache=root/"cache")
            a, b = (StudyBuffer(root/name,"replay",77005,"offline",obj,PILOT,
                                ["mattergen"],cache=root/"cache") for name in ("gateway","native"))
            try:
                with EventLog(root/"events",provenance="real_archive_replay_with_dummy_lm") as log:
                    gateway = ToolGateway(a, log, max_calls=40)

                    def parity(name, args):
                        model = tool_schema()[name][0]
                        expected = b.call(name,model.model_validate(args).model_dump(exclude_none=True))
                        reply = gateway.call(name,args)
                        self.assertEqual(reply,{**expected,"receipt_ref":"sha256:"+digest(expected)})
                        self.assertEqual(a.s["ledger"],b.s["ledger"])
                        return reply

                    self.assertEqual(parity("buffer",{"backend":"mattersim"})["reason"],
                                     "independent_evidence_embargo")
                    request = dict(generator_id="mattergen",mode="chemical_system",system="Al-B-N",num_attempts=16)
                    rejected = parity("generate",{**request,"formula":"AlBN"})
                    # Some replay adapters reject unsupported conditioning as unavailable.
                    self.assertNotEqual(rejected["status"],"ok")
                    self.assertEqual(a.s["ledger"]["generation"],0)
                    cs = parity("generate",request)["data"]["candidates"]
                    pool = a.engine.archive_round(a.s["candidates"][cs[0]["candidate_id"]])
                    selected = {row["cif_sha256"] for row in pool.record["screening"]["selected"]}
                    top = next(c for c in cs if c["status"]=="eligible" and c["original_cif_hash"] in selected)
                    lower = next(c for c in cs if c["status"]=="eligible" and c["original_cif_hash"] not in selected)
                    lower_id = lower["candidate_id"]
                    top_id = top["candidate_id"]
                    self.assertEqual(top["content_ref"],"sha256:"+top["original_cif_hash"])
                    top_path = a.root/"cifs"/(top["original_cif_hash"]+".cif")
                    self.assertEqual(a.duplicate(Structure.from_file(top_path),top["original_cif_hash"],"new")["candidate_id"],top_id)
                    candidates_before = parity("buffer",{})["data"]["candidates"]
                    self.assertTrue(all("mattersim" not in c for c in candidates_before))
                    self.assertIn(top_id,parity("buffer",{})["data"]["acquisition"]["pareto"])
                    parity("screen",{"candidate_ids":[top_id,lower_id]})
                    self.assertEqual(a.s["ledger"]["spe"],2)
                    other = next(system for system in a.engine.replay.routes if system!="Al-B-N")
                    parity("generate",{**request,"system":other})
                    recent_batches = {c["batch"] for c in a.s["candidates"].values()}
                    self.assertLess(top["batch"],max(recent_batches))

                    class ConditionalDummy(dspy.utils.DummyLM):
                        def __call__(self, *args, **kwargs):
                            response = super().__call__(*args, **kwargs)
                            if len(self.history)==2:
                                messages = kwargs.get("messages") or []
                                self.seen_first = any(top_id in m["content"] and "relaxed_hull" in m["content"]
                                                      for m in messages if isinstance(m.get("content"),str))
                            return response

                    def action(name, **arguments):
                        return {"next_thought":"offline orchestration fixture","next_tool_name":name,
                                "next_tool_args":arguments}

                    dummy = ConditionalDummy([action("evaluate",candidate_id=top_id),
                                              action("evaluate",candidate_id=lower_id),
                                              action("seal"),action("finish"),
                                              {"reasoning":"offline receipt comparison",
                                               "answer":"archive fixture only"}])
                    lm = budgeted_lm(dummy,log,max_calls=5)
                    result = run_react("R1",gateway,lm,log,max_iterations=4,task="Read-only archive fixture")
                    self.assertTrue(dummy.seen_first)
                    self.assertEqual(result.trajectory["tool_name_1"],"evaluate")
                    self.assertEqual(lm.calls,5)
                    for i,(name,args) in enumerate([
                        ("evaluate",{"candidate_id":top_id}),
                        ("evaluate",{"candidate_id":lower_id}),
                        ("seal",{}),
                    ]):
                        raw = b.call(name,args)
                        self.assertEqual(result.trajectory[f"observation_{i}"],
                                         {**raw,"receipt_ref":"sha256:"+digest(raw)})
                        self.assertEqual(raw["ledger"],result.trajectory[f"observation_{i}"]["ledger"])
                    self.assertEqual(a.s["ledger"],b.s["ledger"])
                    observed = a.s["candidates"][top_id]
                    self.assertEqual(observed["chgnet"]["cif_sha256"],observed["mattersim"]["cif_sha256"])
                    self.assertEqual(a.s["candidates"][lower_id]["chgnet"]["availability"],"not_covered")
                    self.assertEqual(a.s["ledger"]["chgnet"],2)
                    self.assertIsNone(gateway.seal_receipt["data"]["metrics"])
                    self.assertEqual(gateway.call("evaluate",{"candidate_id":top_id})["reason"],"search_is_sealed")
                    self.assertEqual(gateway.call("generate",request)["reason"],"search_is_sealed")
                    self.assertNotEqual(gateway.call("screen",{"candidate_ids":[top_id]})["status"],"ok")
                events=rows(root/"events")
                self.assertTrue(any(r["event"]=="react_trajectory" for r in events))
                receipts=[r for r in events if r["event"]=="tool_receipt"]
                self.assertTrue(all(digest(r["receipt"])==r["receipt_sha256"] for r in receipts))
                self.assertTrue(any(r["receipt"].get("data",{}).get("evidence_ref") for r in receipts
                                    if isinstance(r["receipt"].get("data"),dict)))
            finally:
                a.engine.close()
                b.engine.close()

    def test_archived_missing_eos_and_clustering(self):
        from materials_codex.session import finding

        with tempfile.TemporaryDirectory() as tmp, compute_guard(Path(tmp)):
            with (ROOT/"results/phase8_margin_audit/candidate_pairs.csv").open() as handle:
                row=next(r for r in csv.DictReader(handle)
                         if r["seed"] in {"77001","77002","77003","77004","77005"}
                         and r["chgnet_eos_status"]=="fit_quality_failed")
            archive=Archive()
            try:
                result,_,_=archive.archived_slot(int(row["seed"]),row["method"],int(row["round"]),
                                                 int(row["evaluation_slot"]),"chgnet")
                receipt=finding(result,"fixture_from_verified_archive")
                self.assertEqual(receipt["bulk_modulus"]["availability"],"missing")
                self.assertIsNone(receipt["bulk_modulus"]["value"])
                self.assertEqual(receipt["bulk_modulus"]["reason"],"fit_quality_failed")
                structure=Structure.from_file(result["energy_record"]["relaxed_cif"])
                registry=StructuralRegistry(Path(tmp)/"registry.json",archive.config["matcher"],"chgnet")
                first=registry.register("a",structure,qualifying={"test_registration":True})
                second=registry.register("b",structure,qualifying={"test_registration":True})
                self.assertEqual(first["cluster_id"],second["cluster_id"])
                self.assertTrue(first["discovery_credit"]["test_registration"])
                self.assertFalse(second["discovery_credit"]["test_registration"])
            finally:
                archive.close()
