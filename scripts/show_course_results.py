"""Inspect the published crystal discovery scores or reconstruct one sealed run."""
import argparse
import csv
import json
from itertools import accumulate
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parents[1] / "experiments" / "codex_made_plus_v2"
METHODS = {
    "R-MG": "MatterGen · random",
    "M1": "MatterGen · rule-ranked",
    "R-CH": "Chemeleon · random",
    "M2": "Chemeleon · rule-ranked",
    "M3": "Rule-based dual-generator planner",
    "M4": "Codex · no skill",
    "M5": "Codex · original skill",
    "M8": "Codex · revised skill",
    "M7": "MADE-inspired ReAct (DSPy)",
}


def show_formal():
    for budget in (16, 50):
        with (DATA / f"formal_at{budget}.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        print(f"MatterSim @{budget}")
        print(f"{'Method':<34} {'Scored':>7} {'Mean hits':>10} {'Mean nAUC':>11}")
        for method, label in METHODS.items():
            planned = [row for row in rows if row["method"] == method]
            scored = [row for row in planned if row["state"] == "COMPLETED"]
            hits = f"{mean(int(row['sunp']) for row in scored):.1f}" if scored else "NA"
            area = f"{mean(float(row['nauc']) for row in scored):.4f}" if scored else "NA"
            coverage = f"{len(scored)}/{len(planned)}"
            print(f"{label:<34} {coverage:>7} {hits:>10} {area:>11}")
        print()


def show_example():
    run = json.loads((DATA / "example_at16.json").read_text(encoding="utf-8"))
    budget = run["allocated_limits"]["mattersim"]
    credits = [0] * budget
    print(f"{METHODS[run['method']]} | seed {run['seed']} | @{budget}")
    print(f"{'Slot':>4}  {'Formula':<12} {'MatterSim hull (eV/atom)':>23} {'EOS K (GPa)':>12}  Credit")
    for slot in run["slots"]:
        measurement = slot["mattersim"]
        credits[slot["slot"] - 1] = int(measurement["discovery_credited"])
        hull = measurement["relaxed_hull"]["value"]
        bulk = measurement["bulk_modulus"]["value"]
        hull_text = f"{hull:.5f}" if hull is not None else "NA"
        bulk_text = f"{bulk:.1f}" if bulk is not None else "NA"
        print(f"{slot['slot']:4}  {slot['formula']:<12} {hull_text:>23} {bulk_text:>12}  {credits[slot['slot'] - 1]}")
    hits = sum(credits)
    area = sum(accumulate(credits)) / (budget * (budget + 1) / 2)
    if {"sunp": hits, "nauc": area} != run["recorded_metrics"]:
        raise ValueError("Per-slot scores differ from the archived run receipt")
    print(f"Reconstructed MatterSim hits: {hits}, nAUC: {area:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="inspect one trajectory slot by slot")
    if parser.parse_args().example:
        show_example()
    else:
        show_formal()
