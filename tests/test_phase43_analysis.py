from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import phase43_analyze as analysis
finally:
    sys.path.pop(0)

from materials_agent.search.journal import save


def candidate(slot, category="hit"):
    return {"slot": slot, "round": (slot - 1) // 4 + 1, "original_cif_sha256": f"cif-{slot}",
            "energy_record": {"status": "success"}, "eos": {"status": "success"},
            "registry": {"cluster_id": f"cluster-{slot}", "first_unresolved_potential": category == "unresolved",
                         "discovery_credit": {"operational": category != "non_hit", "conservative": category == "hit"}},
            "endpoints": {"operational": {"status": "non_hit" if category == "non_hit" else "hit",
                                          "components": dict.fromkeys(("element", "near_hull_local", "unique",
                                                                       "novel", "bulk_modulus"), True)},
                          "conservative": {"status": category}}}


def test_fixed_slot_nauc_and_partial_unused_slot_bounds():
    rows = [candidate(1), candidate(2, "unresolved")]
    partial = analysis.outcomes(rows, 16, 4, False)
    assert partial["operational_sunp"] is None and partial["operational_nAUC"] is None
    assert partial["operational_count_bounds"] == [2, 14]
    assert partial["conservative_count_bounds"] == [1, 14]
    assert partial["discovery_curve"][3]["operational_hits"] == 2
    assert partial["discovery_curve"][4]["operational_hits"] is None
    full = analysis.outcomes(rows, 16, 16, True)
    assert full["operational_sunp"] == 2 and full["conservative_sunp"] is None
    assert full["operational_nAUC"] == 31 / 136 and full["conservative_count_bounds"] == [1, 2]


def test_multiseed_missing_pairs_cross_oracle_and_costs(tmp_path, monkeypatch):
    seeds = [103, 104, 105]
    manifests = {s: {m: {"method": m, "seed": s, "comparison": "main_controlled"}
                     for m in ("scalar", "diagnostic")} for s in seeds}
    roots = {s: tmp_path / f"seed{s}" for s in seeds}
    c = {"budget": {"rounds": 1, "evaluation_per_round": 4, "evaluation_slots": 4},
         "action_pool": {"systems": ["B-C-Ti"]}}
    monkeypatch.setattr(analysis, "verify_method", lambda *_: None)
    for s, method, hits in [(103, "scalar", 0), (103, "diagnostic", 1), (104, "scalar", 1)]:
        d = roots[s] / method
        row = candidate(1, "hit" if hits else "non_hit")
        save(d / f"trajectories/{method}/round-1.json", {"round": 1, "candidates": [row],
                                                       "chemical_system": "B-C-Ti", "mean_reward": 0.2})
        save(d / f"final/{method}/round-1.json", [row])
        save(d / "status.json", {"seed": s, "method": method, "search_status": "completed", "seal_status": "sealed",
                                "evaluation_eligible": True, "evaluation_status": "completed",
                                "primary_endpoints": {"operational_sunp": hits, "operational_nAUC": .4 * hits,
                                                      "conservative_sunp": hits}})
    save(roots[104] / "diagnostic/status.json", {"seed": 104, "method": "diagnostic", "search_status": "failed",
                                               "search_failure": "validation_exhausted", "evaluation_status": "ineligible"})
    for i in range(1, 6):
        save(roots[104] / f"diagnostic/validation/diagnostic_2/{i}.json", {"attempt": i, "outcome": "REJECT"})
    save(roots[103] / "shared/api_ledger.json", {"requests": [
        {"estimated_usd": .1, "reserved_usd": .2, "state": "response_received"},
        {"estimated_usd": None, "reserved_usd": .2, "state": "dispatch_pending_or_indeterminate"}]})
    report = analysis.analyze(c, manifests, roots, development=True)
    pairs = report["paired_matterSim_primary"]
    assert [p["difference"] for p in pairs["pairs"]] == [1, None, None]
    assert report["runs"][1]["cross_oracle"]["transfer_rate"] == 1
    assert report["runs"][0]["cross_oracle"]["transfer_rate"] is None
    assert report["by_method"]["diagnostic"]["validation_exhaustion_rate"] == 1
    assert report["cohort_costs"]["api_dispatches"] == 2
    assert report["cohort_costs"]["total_estimated_api_usd"] is None
    assert report["cohort_costs"]["unknown_api_cost_requests"] == 1
    assert len(report["runs"]) == 6


def test_formal_oracle_receipt_is_required_and_detects_change(tmp_path, monkeypatch):
    c = {"budget": {"rounds": 1, "evaluation_per_round": 4, "evaluation_slots": 4},
         "action_pool": {"systems": ["B-C-Ti"]}}
    method = "scalar"
    manifest = {"method": method, "seed": 103, "comparison": "main_controlled"}
    directory = tmp_path / method
    monkeypatch.setattr(analysis, "verify_method", lambda *_: None)
    row = candidate(1)
    save(directory / "status.json", {"seed": 103, "method": method, "search_status": "completed", "seal_status": "sealed",
                                    "evaluation_eligible": True, "evaluation_status": "completed",
                                    "primary_endpoints": {"operational_sunp": 1, "operational_nAUC": .4, "conservative_sunp": 1}})
    save(directory / "trajectories/scalar/round-1.json", {"round": 1, "candidates": [row],
                                                         "chemical_system": "B-C-Ti", "mean_reward": .2})
    save(directory / "final/scalar/round-1.json", [row])
    save(directory / "mattersim_reservation.json", {"slots": 4})
    save(directory / "summary.json", {})
    save(directory / "oracle-receipt.json", analysis.oracle_receipt(directory, method, 1))
    assert analysis.read_run(tmp_path, manifest, c, False, development=False)["evaluation_complete"]
    save(directory / "summary.json", {"changed": True})
    import pytest
    with pytest.raises(ValueError, match="receipt mismatch"):
        analysis.read_run(tmp_path, manifest, c, False, development=False)
