"""Drive the real stdio service over MCP, including archival identity and stage denials."""
import json
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/codex_materials_agent_mvp"


class Tools(unittest.TestCase):
    def setUp(self):
        limit = "1" if self._testMethodName == "test_smaller_budget_and_scoped_evidence" else "4"
        self.proc = subprocess.Popen(["/bin/sh", "materials_codex/serve.sh","--round-limit",limit], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.i = 0
        self.rpc("initialize", {"protocolVersion": "2025-06-18"})
        self.run_id = None

    def tearDown(self):
        self.proc.stdin.close()
        self.proc.stdout.close()
        self.assertEqual(self.proc.wait(timeout=50), 0)
        if self.run_id:
            guard = json.loads((OUT / "runs" / self.run_id / "compute_guard.json").read_text())
            self.assertEqual(guard["forbidden_calls"], [])

    def rpc(self, method, params):
        self.i += 1
        msg = {"jsonrpc": "2.0", "id": self.i, "method": method, "params": params}
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        response = json.loads(self.proc.stdout.readline())
        self.assertNotIn("error", response)
        return response["result"]

    def call(self, name, expected="ok", **kwargs):
        if name != "inspect_capabilities" and "run_id" not in kwargs:
            kwargs["run_id"] = self.run_id
        data = self.rpc("tools/call", {"name": name, "arguments": kwargs})
        result = json.loads(data["content"][0]["text"])
        self.assertEqual(result["status"], expected, result)
        return result

    def test_archive_trajectory_and_scientific_boundary(self):
        self.assertEqual(len(self.rpc("tools/list", {})["tools"]), 6)
        cap = self.call("inspect_capabilities")
        self.run_id = cap["run_id"]
        create = {"generation_config_ref": cap["data"]["generation_config_ref"]}
        self.call("inspect_evidence", "invalid_request", view="mattersim")
        self.call("inspect_evidence", "invalid_request", view="chgnet", pool_id="../../history")
        self.call("generate_candidates", "replay_unavailable", chemical_system="He-Xe", **create)
        self.assertEqual(self.call("inspect_capabilities")["logical"]["generation"], 0)
        matched = {}
        for n, arm in enumerate(["Al-B-N", "B-C-Ti", "B-C-Ti", "B-C-V"], 1):
            gen = self.call("generate_candidates", chemical_system=arm, **create)
            pool = gen["data"]["pool_id"]
            self.assertEqual(gen["data"]["pool_key"]["pull_index"], 1 if n == 3 else 0)
            self.assertEqual(gen["data"]["count"], 16)
            raw_sha = {r["candidate_ref"]: r["cif_sha256"] for r in gen["data"]["candidates"]}
            self.call("generate_candidates", "invalid_request", chemical_system=arm, **create)
            scr = self.call("screen_candidates", pool_id=pool)["data"]
            admitted = scr["selected"]
            self.assertEqual(len(admitted), 4)
            self.call("evaluate_candidates", "invalid_request", pool_id=pool, candidate_refs=admitted[::-1])
            chg = self.call("evaluate_candidates", pool_id=pool, candidate_refs=admitted)
            for row in chg["data"]["findings"]:
                self.assertEqual(row["cif_sha256"], raw_sha[row["candidate_ref"]])
            self.assertEqual(chg["logical"]["chgnet"], n * 4)
            matched[pool] = [(r["candidate_ref"], r["cif_sha256"]) for r in chg["data"]["findings"]]
        no = self.call("generate_candidates", "budget_exhausted", chemical_system="Al-B-N", **create)
        self.assertEqual(no["logical"]["generation"], 64)
        self.call("inspect_evidence", "invalid_request", view="mattersim")
        final = self.call("seal_and_validate", stop_reason="budget_reached")
        self.assertEqual(final["logical"]["mattersim"], 16)
        self.assertEqual(final["logical"]["chgnet"], 16)
        folder = OUT / "runs" / self.run_id
        sources = json.loads((folder / "sources.json").read_text())
        missing = []
        for pool in final["data"]["pools"]:
            self.assertEqual(matched[pool["pool_id"]], [(r["candidate_ref"], r["cif_sha256"]) for r in pool["findings"]])
            for row in pool["findings"]:
                src = sources[row["evidence_ref"]]["source"]
                actual = json.loads((ROOT / src["relative_path"]).read_text())[int(src["record_pointer"][1:])]
                self.assertEqual(actual["eos"]["bulk_modulus_gpa"], row["bulk_modulus"]["value"])
                self.assertEqual(actual["hull_sensitivity"]["expanded_all"]["signed_reference_hull_distance_ev_atom"],
                                 row["relaxed_hull"]["value"])
                if row["bulk_modulus"]["value"] is None:
                    self.assertEqual(row["criteria"]["bulk_modulus"], "unknown")
                    self.assertFalse(row["discovery_credited"])
                    missing.append(row["bulk_modulus"]["reason"])
        self.assertIn("fit_failed", missing)
        self.call("inspect_evidence", view="mattersim")
        self.call("generate_candidates", "invalid_request", chemical_system="Al-B-N", **create)
        self.call("seal_and_validate", "invalid_request", stop_reason="objective_assessed")
        self.assertTrue((folder / "seal.json").is_file())
        print("Archive Test A run:", self.run_id)

    def test_smaller_budget_and_scoped_evidence(self):
        cap = self.call("inspect_capabilities")
        self.run_id = cap["run_id"]
        self.assertEqual(cap["data"]["limits"], {"generation":16, "chgnet":4, "mattersim":4})
        create = {"chemical_system":"B-C-Ti", "generation_config_ref":cap["data"]["generation_config_ref"]}
        pool = self.call("generate_candidates", **create)["data"]["pool_id"]
        refs = self.call("screen_candidates", pool_id=pool)["data"]["selected"]
        chg = self.call("evaluate_candidates", pool_id=pool, candidate_refs=refs)["data"]["findings"][0]
        self.call("generate_candidates", "budget_exhausted", **create)
        eid = chg["evidence_ref"]
        proof = self.call("inspect_evidence", view="chgnet", evidence_ref=eid)["data"]
        self.assertEqual(proof["physical_identity"]["original_cif_sha256"], chg["cif_sha256"])
        self.call("inspect_evidence", "invalid_request", view="mattersim", evidence_ref=eid)
        self.call("seal_and_validate", stop_reason="budget_reached")
        self.call("inspect_evidence", "invalid_request", view="mattersim", evidence_ref=eid)
        sealed_guard = json.loads((OUT / "runs" / self.run_id / "seal_compute_guard.json").read_text())
        self.assertEqual(sealed_guard["forbidden_calls"], [])

    def test_live_authorization_is_host_only(self):
        for args in (["--mode", "live"], ["--mode", "live", "--authorized-live-run", "fixture",
            "--seed", "0", "--system", "B-C-Ti"]):
            proc = subprocess.run(["/bin/sh", "materials_codex/serve.sh", *args], cwd=ROOT, capture_output=True)
            self.assertEqual(proc.returncode, 2)
            self.assertIn(b"requires a unique operator allocation", proc.stderr)
        invalid = self.call("inspect_capabilities", "invalid_request", mode="live")
        self.assertEqual(invalid["logical"]["generation"], 0)
        self.run_id = invalid["run_id"]


if __name__ == "__main__":
    unittest.main()

