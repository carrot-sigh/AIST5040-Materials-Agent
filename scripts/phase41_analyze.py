"""Offline v1.1 cohort analysis; aborted seed101 is history, never pooled."""
import argparse
from pathlib import Path
from phase41_execute import ROOT, FREEZE, load, validate
from phase4_analyze import analyze
from phase41_statistics import describe, paired_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    c, manifests = validate()
    if a.output.exists():
        p.error("Do not overwrite prior analyses.")
    report = analyze(manifests)
    report["protocol"] = c["version"]
    report["historical_seed101"] = load(FREEZE/"seed101-status.json")
    report["method_descriptions"] = {}
    for method in load(FREEZE/"methods.json"):
        rows = [r for r in report["runs"] if r["method"] == method]
        values = [r["mattersim"]["operational_sunp"] for r in rows if r["status"] == "completed"]
        report["method_descriptions"][method] = {
            **describe(values), "n_planned": 5,
            "incomplete_or_missing_seeds": [r["seed"] for r in rows if r["status"] != "completed"],
            "comparison": "external_separate" if method == "direct" else "main_controlled"}
    mappings = {method: {r["seed"]: r["mattersim"]["operational_sunp"]
                        for r in report["runs"] if r["method"] == method and r["status"] == "completed"}
                for method in ("scalar","diagnostic")}
    report["paired_reporting"] = paired_report(c["seeds"], mappings["scalar"], mappings["diagnostic"])
    report["inference_warning"] = "Five pairs cannot yield a two-sided exact sign-flip p<0.05. No significance is promised."
    from materials_agent.search.journal import save
    save(a.output, report)
    print(a.output)


if __name__ == "__main__":
    main()
