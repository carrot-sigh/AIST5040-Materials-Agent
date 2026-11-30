"""Offline, slot-indexed accounting for ALL planned Phase 4 runs, including failures."""
import argparse
from itertools import product
import json
from pathlib import Path
import statistics

from phase4_execute import ROOT, FREEZE, load, validate


def exact_paired(differences):
    """Two-sided sign-flip test of the mean difference; ties retained."""
    if not differences:
        return {"n_complete_pairs": 0, "mean_difference": None, "p_two_sided": None}
    observed = abs(sum(differences))
    sums = [abs(sum(s * d for s, d in zip(signs, differences)))
            for signs in product((-1, 1), repeat=len(differences))]
    return {"n_complete_pairs": len(differences),
            "mean_difference": statistics.mean(differences),
            "p_two_sided": sum(x >= observed - 1e-12 for x in sums) / len(sums)}


def safe_rate(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(rows, complete):
    from materials_agent.search.runtime import aggregate
    result = aggregate(rows, 16)
    if not complete:
        # Partial observed hits are not completed @16 results, nor zero imputations.
        result["partial_observed_operational_hits"] = result["operational_sunp"]
        result["operational_sunp"] = None
        result["operational_nAUC"] = None
        result["conservative_sunp"] = None
        last = max((r["slot"] for r in rows), default=0)
        result["incomplete_operational_count_bounds"] = [
            result["partial_observed_operational_hits"],
            min(16, result["partial_observed_operational_hits"] + 16 - last)]
        # A partial conservative upper bound cannot ignore unobserved slots.
        result["partial_conservative_count_bounds"] = result.pop("conservative_count_bounds")
        result["conservative_count_bounds"] = [
            result["conservative_confirmed"], min(16, result["partial_conservative_count_bounds"][1] + 16 - last)]
        result["discovery_curve"] = [p if p["slot"] <= last else {
            "slot": p["slot"], "operational_hits": None, "conservative_confirmed": None,
            "unresolved_clusters": None, "candidate_present": None} for p in result["discovery_curve"]]
    result["component_pass_rates"] = {
        k: {"among_observed": safe_rate(v["pass"], v["pass"] + v["fail"]),
            "valid_denominator": v["pass"] + v["fail"], "missing": v["missing"]}
        for k, v in result["component_counts"].items()}
    seen_rounds, duplicates, comparable = {}, 0, 0
    for row in sorted(rows, key=lambda r: r["slot"]):
        reg = row.get("registry")
        if not reg:
            continue
        comparable += 1
        cluster = reg["cluster_id"]
        duplicates += int(cluster in seen_rounds and seen_rounds[cluster] < row["round"])
        seen_rounds.setdefault(cluster, row["round"])
    result["cross_round_duplicate_rate"] = safe_rate(duplicates, comparable)
    result["cross_round_duplicate_numerator"] = duplicates
    result["cross_round_duplicate_denominator"] = comparable
    return result


def candidate_hits(rows):
    return {(r["slot"], r["original_cif_sha256"]) for r in rows
            if r["endpoints"]["operational"]["status"] == "hit"}


def costs(root):
    operations = []
    for path in sorted((root / "operations").glob("*/result.json")):
        key = load(path.parent / "intent.json")["key"]
        operations.append((key.split(":")[0], load(path)["value"]))
    ledger = load(root / "api_ledger.json") if (root / "api_ledger.json").exists() else {"requests": []}
    requests = ledger["requests"]
    cost = [r["estimated_usd"] for r in requests]
    return {
        "scope": "actual execution group; shared paired costs must not be summed twice",
        "operation_counts": {k: sum(name == k for name, _ in operations) for k in sorted({k for k, _ in operations})},
        "generation_wall_seconds": sum(v.get("wall_seconds", 0) for k, v in operations if k == "generate"),
        "screening_wall_seconds": sum(v.get("wall_seconds", 0) for k, v in operations if k == "spe"),
        "relaxation_wall_seconds": sum(v.get("wall_seconds", 0) for k, v in operations if k == "relax" and not v["cache_hit"]),
        "eos_wall_seconds": sum((v or {}).get("runtime_seconds", 0) for k, v in operations if k == "eos"),
        "api_wall_seconds": sum(r.get("elapsed_seconds", 0) for r in requests),
        "api_attempts": len(requests),
        "known_estimated_api_usd": sum(x or 0 for x in cost),
        "total_estimated_api_usd": sum(cost) if all(x is not None for x in cost) else None,
        "unknown_api_cost_requests": sum(x is None for x in cost),
        "input_tokens": sum(r.get("input_tokens") or 0 for r in requests),
        "output_tokens": sum(r.get("output_tokens") or 0 for r in requests),
        "reference_new_computations": 0, "reference_cost": "frozen sunk cost; see references.json",
        "gpu_kernel_seconds": None, "actual_invoice_usd": None,
        "pending_operations": [load(p)["key"] for p in (root / "operations").glob("*/intent.json")
                               if not (p.parent / "result.json").exists()],
    }


def analyze(manifests):
    runs, group_costs = [], {}
    for m in manifests:
        root = ROOT / m["output_dir"]
        method = m["method"]
        state = load(root / "formal_status.json") if (root / "formal_status.json").exists() else {}
        rounds = [load(p) for p in sorted((root / "trajectories" / method).glob("round-*.json"))]
        search_complete = (root / "seals" / f"{method}.json").exists() and len(rounds) == 4
        if search_complete:
            from materials_agent.search.journal import digest
            seal = load(root / "seals" / f"{method}.json")
            assert digest(seal["files"]) == seal["trajectory_sha256"], "damaged search seal"
            for filename, fingerprint in seal["files"].items():
                assert digest(load(root / filename)) == fingerprint, "sealed search changed"
        final_complete = state.get("mattersim") == "completed"
        chg = [r for rd in rounds for r in rd["candidates"]]
        ms = [r for p in sorted((root / "final" / method).glob("round-*.json")) for r in load(p)]
        chg_hits, ms_hits = candidate_hits(chg), candidate_hits(ms)
        accounting = {
            "generated_slots_charged": sum(rd["logical_budget"]["generation_slots"] for rd in rounds),
            "evaluation_slots_charged": sum(rd["logical_budget"]["evaluation_slots"] for rd in rounds),
            "actual_generated_in_completed_rounds": sum(rd["generation"]["metadata"]["actual_generated_count"] for rd in rounds),
            "unused_evaluation_slots_in_completed_rounds": sum(rd["unused_evaluation_slots"] for rd in rounds),
            "out_of_pool_rejections": sum(r.get("outside_supported_chemical_space", False)
                                          for rd in rounds for r in rd["screening"]["rows"]),
            "warning": "on interruption inspect reservations/operations for additional charged partial-round slots"}
        # Reservations precede computation and include partial/incomplete rounds.
        reservations = [load(p) for p in (root / "reservations" / method).glob("round-*.json")]
        accounting["generated_slots_charged"] = sum(r["generation_slots"] for r in reservations)
        accounting["evaluation_slots_charged"] = sum(r["evaluation_slots"] for r in reservations)
        runs.append({
            "seed": m["seed"], "method": method, "comparison": m["comparison"],
            "status": "completed" if final_complete else ("incomplete" if state.get("status") == "incomplete"
                       else ("search_sealed_awaiting_mattersim" if search_complete else "not_started")),
            "failure": state if state.get("status") == "incomplete" else None,
            "planned_logical_budget": m["logical_budget"], "actual_accounting": accounting,
            "chgnet": metrics(chg, search_complete), "mattersim": metrics(ms, final_complete),
            "chemical_system_allocation": {s: sum(rd["chemical_system"] == s for rd in rounds)
                                           for s in m["action_pool"]} if method != "direct" else None,
            "dense_reward_trajectory": [rd["mean_reward"] for rd in rounds],
            "cross_oracle": {
                "candidate_key": "(fixed evaluation slot, original CIF SHA256)",
                "chgnet_hit_candidates": sorted(chg_hits), "mattersim_hit_candidates": sorted(ms_hits),
                "hit_intersection": sorted(chg_hits & ms_hits) if final_complete else None,
                "transfer_rate": safe_rate(len(chg_hits & ms_hits), len(chg_hits)) if final_complete else None},
            "unsupported_factual_claim_rate": None,
            "claim_audit_status": "manual claim-level blinded evidence audit required; schema validity is not semantic truth",
            "actual_cost_execution_group": m["execution_group"]})
        if root.exists():
            group_costs[m["execution_group"]] = costs(root)
    pairs, differences = [], []
    for seed in sorted({m["seed"] for m in manifests}):
        scalar = next(r for r in runs if r["seed"] == seed and r["method"] == "scalar")
        diag = next(r for r in runs if r["seed"] == seed and r["method"] == "diagnostic")
        complete = scalar["status"] == diag["status"] == "completed"
        difference = diag["mattersim"]["operational_sunp"] - scalar["mattersim"]["operational_sunp"] if complete else None
        pairs.append({"seed": seed, "complete": complete, "scalar_status": scalar["status"],
                      "diagnostic_status": diag["status"], "diagnostic_minus_scalar": difference})
        if complete:
            differences.append(difference)
    grouped = {}
    for method in sorted({m["method"] for m in manifests}):
        values = [r["mattersim"]["operational_sunp"] for r in runs
                  if r["method"] == method and r["status"] == "completed"]
        grouped[method] = {"n_planned": 5, "n_completed": len(values), "individual_completed_values": values,
                           "mean_completed_only": statistics.mean(values) if values else None,
                           "sd_completed_only": statistics.stdev(values) if len(values) > 1 else None,
                           "attrition_warning": "complete-case description, not an all-planned estimate"}
    return {"protocol": "phase4-v1", "planned": len(runs), "completed": sum(r["status"] == "completed" for r in runs),
            "incomplete": sum(r["status"] == "incomplete" for r in runs),
            "not_started": sum(r["status"] == "not_started" for r in runs),
            "awaiting_mattersim": sum(r["status"] == "search_sealed_awaiting_mattersim" for r in runs),
            "runs": runs, "by_method": grouped, "paired_primary": {"pairs": pairs, **exact_paired(differences)},
            "actual_costs_by_execution_group": group_costs,
            "external_baseline": "Direct is separate; post-filter zeros do not isolate GPT policy superiority",
            "interpretation": "Restricted chemical space and approximate local hulls; no confirmed complete-reference stability claims."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results/formal_phase4_v1/analysis.json")
    args = p.parse_args()
    _, manifests = validate()
    # Never clobber a previous analysis; each revision has explicit provenance.
    if args.output.exists():
        p.error("output already exists; choose a new analysis output path")
    from materials_agent.search.journal import save
    save(args.output, analyze(manifests))
    print(args.output)


if __name__ == "__main__":
    main()
