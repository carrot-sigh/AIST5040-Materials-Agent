"""Verify a completed Phase 4.2 development experiment and export its accounting."""
import argparse
import json
from pathlib import Path

from phase42_execute import DEV_SEED, DEV_ROUNDS, verify
from materials_agent.search.isolated_v2 import NULL_ENDPOINTS, load
from materials_agent.search.journal import save


def audit(out):
    scheduler = load(out / "systemd-exit.json")
    status = load(out / "execution-status.json")
    if scheduler["SERVICE_RESULT"] != "success" or status["status"] != "completed_schedule":
        raise ValueError("development experiment did not complete under systemd")
    scalar, diag = (load(out / m / "status.json") for m in ("scalar", "diagnostic"))
    assert diag["search_failure"] == "empty_generation_output"
    assert not diag["evaluation_eligible"] and diag["evaluation_status"] == "ineligible"
    assert diag["primary_endpoints"] == NULL_ENDPOINTS
    assert scalar["search_status"] == "completed" and scalar["seal_status"] == "sealed"
    assert scalar["evaluation_eligible"] and scalar["evaluation_status"] == "completed"
    assert scalar["pair_status"] == diag["pair_status"] == "incomplete"
    assert not (out / "diagnostic/final").exists()
    verify(out, DEV_SEED, "scalar")
    diag_failure = out / "diagnostic/search-local-failure.json"
    matter_start = out / "scalar/mattersim_reservation.json"
    assert diag_failure.stat().st_mtime_ns < matter_start.stat().st_mtime_ns
    assert load(out / "scalar/decisions/initial_shared.json") == load(out / "diagnostic/decisions/initial_shared.json")
    phases = []
    for i in range(1, DEV_ROUNDS + 1):
        row = load(out / f"scalar/trajectories/scalar/round-{i}.json")
        matter = load(out / f"scalar/final/scalar/round-{i}.json")
        candidates = row["candidates"]
        assert row["decision"]["decision_source"] == "gpt"
        assert row["generation"]["metadata"]["actual_generated_count"] == 16
        assert [x["original_cif_sha256"] for x in candidates] == [x["original_cif_sha256"] for x in matter]
        assert all(x["backend"] == "mattersim" for x in matter)
        phases.append({"round": i, "action": row["chemical_system"], "generated": 16,
                       "chgnet_candidates": len(candidates), "mattersim_candidates": len(matter),
                       "generation_wall_seconds": row["generation"]["wall_seconds"]})
    assert sum(p["mattersim_candidates"] for p in phases) > 0
    for p in out.glob("*/requests/[0-9]*.json"):
        if p.name.endswith(".response.json"):
            continue
        request = load(p)
        assert "mattersim" not in request["input"].lower()
    usage = [r for p in out.glob("*/api_ledger.json") for r in load(p)["requests"]]
    samples = [json.loads(line) for line in (out / "resource-samples.jsonl").read_text().splitlines()]
    return {"seed": DEV_SEED, "rounds": phases, "status": status, "scheduler": scheduler,
            "mattersim_reserved_slots": load(matter_start)["slots"],
            "paid_dispatches": len(usage), "estimated_api_usd": sum(r["estimated_usd"] or 0 for r in usage),
            "unknown_usage_dispatches": sum(r["estimated_usd"] is None for r in usage),
            "actual_api_invoice_usd": None,
            "peak_sampled_rss_bytes": max(r["rss_bytes"] for r in samples),
            "peak_sampled_disk_delta_bytes": max(r["disk_delta_bytes"] for r in samples)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out.resolve()
    result = audit(out)
    save(out / "integration-audit.json", result)
    print(json.dumps(result, indent=2))
