"""Compare Phase 4.3 decoder variants without modifying any original result."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RUN = PROJECT / "runs/seed103"
SYSTEMS = ("B-C-Ti", "B-C-V", "B-N-Ti", "B-N-V")


def read(path):
    return json.loads(path.read_text())


def arm_results(arm):
    root = RUN / arm
    result = read(root / "summary.json")["methods"]["fixed"]
    rounds = [read(root / f"trajectories/fixed/round-{i}.json") for i in range(1, 5)]
    detail = {}
    elapsed = 0
    source_attempts = 0
    for i, (system, record) in enumerate(zip(SYSTEMS, rounds, strict=True), 1):
        assert record["chemical_system"] == system and record["seed"] == 102999 + i
        final = read(root / f"final/fixed/round-{i}.json")
        screened = record["screening"]["rows"]
        assert len(screened) == 16 and len(final) <= 4
        assert [r["original_cif_sha256"] for r in record["candidates"]] == [
            r["original_cif_sha256"] for r in final
        ]
        native = record["generation"]["metadata"]["native_metadata"]
        elapsed += native["wall_seconds"]
        source_attempts += native.get("logical_attempts", native.get("config", native)["generation_budget"])
        detail[system] = {
            "exact": sum(r.get("chemical_system_adherence") is True for r in screened),
            "eligible": sum(r.get("eligible") is True for r in screened),
            "slots_used": len(final),
            "mattersim_hits": [
                {"formula": r["formula"], "slot": r["slot"],
                 "K_GPa": r["eos"]["bulk_modulus_gpa"],
                 "hull_eV_atom": r["hull_sensitivity"]["expanded_all"]["signed_reference_hull_distance_ev_atom"],
                 "relaxed_cif": r["energy_record"]["relaxed_cif"]}
                for r in final if (r.get("registry") or {}).get("discovery_credit", {}).get("operational")
            ],
        }
    timing = PROJECT / "candidates" / arm / "timings.json"
    external = PROJECT / "logs" / f"{arm}-wall.txt"
    return {
        "arm": arm, "source_attempts": source_attempts,
        "generation_seconds_from_round_metadata": elapsed,
        "timings": read(timing) if timing.is_file() else None,
        "external_process_time": external.read_text().strip() if external.is_file() else None,
        "systems": detail, **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="+")
    args = parser.parse_args()
    original_report = RUN / "comparison.json"
    result = {
        "seed": 103, "generation_slots": 64, "slots_per_oracle": 16,
        "original_comparison_sha256": sha256(original_report.read_bytes()).hexdigest(),
        "arms": [arm_results(a) for a in ("mattergen", "glass", *args.variants)],
    }
    (PROJECT / "decoder_optimization/comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    for arm in result["arms"]:
        m = arm["mattersim"]
        print(arm["arm"], "OH", m["operational_sunp"], "cons", m["conservative_count_bounds"],
              "nearHull", m["component_counts"]["near_hull_local"], "K", m["component_counts"]["bulk_modulus"],
              "EOS", m["eos_valid"], "relaxed", m["relaxation_successes"],
              "CHG", arm["chgnet"]["operational_sunp"],
              "hits", {s: q["mattersim_hits"] for s, q in arm["systems"].items() if q["mattersim_hits"]})


if __name__ == "__main__":
    main()
