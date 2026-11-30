"""Offline v2 seed-block analysis; development results are an explicit separate mode."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

from phase4_analyze import candidate_hits, costs as legacy_costs, safe_rate
from phase41_statistics import describe, paired_report
from phase43_execute import STUDY, verify_method, oracle_receipt
from phase43_protocol import FREEZE, require, verify
from phase4_execute import load, sha
from materials_agent.search.isolated_v2 import PAIR, NULL_ENDPOINTS
from materials_agent.search.journal import Journal, digest, save
from materials_agent.search.runtime import aggregate


def outcomes(rows, slots, known_slots, complete):
    require(0 <= known_slots <= slots and len({r["slot"] for r in rows}) == len(rows)
            and all(1 <= r["slot"] <= known_slots for r in rows), "invalid observed slot coverage")
    result = aggregate(rows, slots)
    if not complete:
        unknown = slots - known_slots
        hits = result["operational_sunp"]
        result["partial_observed_operational_hits"] = hits
        result["operational_count_bounds"] = [hits, hits + unknown]
        result["conservative_count_bounds"][1] = min(slots, result["conservative_count_bounds"][1] + unknown)
        for k in NULL_ENDPOINTS:
            result[k] = None
        for row in result["discovery_curve"][known_slots:]:
            row.update({k: None for k in row if k != "slot"})
    else:
        result["operational_count_bounds"] = [result["operational_sunp"]] * 2
    result["known_slots"] = known_slots
    by_cluster = {}
    duplicates, matched = 0, 0
    for row in sorted(rows, key=lambda r: r["slot"]):
        reg = row.get("registry")
        if reg:
            matched += 1
            cluster = reg["cluster_id"]
            duplicates += int(cluster in by_cluster and by_cluster[cluster] < row["round"])
            by_cluster.setdefault(cluster, row["round"])
    result["cross_round_duplicate_rate"] = {"value": safe_rate(duplicates, matched),
                                           "numerator": duplicates, "denominator": matched}
    result["component_pass_rates"] = {
        k: {"among_observed": safe_rate(v["pass"], v["pass"] + v["fail"]),
            "valid_denominator": v["pass"] + v["fail"], "missing": v["missing"]}
        for k, v in result["component_counts"].items()}
    return result


def group_costs(root):
    result = legacy_costs(root)
    result["scope"] = "one seed/method or once per seed for shared initial"
    result["api_wall_seconds"] = None  # v2 does not record per-dispatch elapsed time
    result["worker_stage_wall_seconds"] = {}
    for p in sorted(root.glob("*-timing.json")):
        stage, attempt, _ = p.stem.rsplit("-", 2)
        result["worker_stage_wall_seconds"].setdefault(stage, []).append(
            {"worker_attempt": int(attempt), **load(p)})
    ledger = root / "api_ledger.json"
    requests = load(ledger)["requests"] if ledger.is_file() else []
    result["api_dispatch_states"] = dict(Counter(row["state"] for row in requests))
    result["api_committed_usd"] = sum(r["reserved_usd"] if r["estimated_usd"] is None else r["estimated_usd"]
                                      for r in requests)
    result["cached_input_tokens"] = sum(r.get("cached_input_tokens") or 0 for r in requests)
    result["actual_generated_from_durable_results"] = 0
    by_backend = defaultdict(Counter)
    for p in sorted((root / "operations").glob("*/result.json")):
        checkpoint = load(p)
        require(checkpoint["sha256"] == digest(checkpoint["value"]), f"invalid operation checkpoint: {p}")
        kind, _, operation = load(p.parent / "intent.json")["key"].partition(":")
        value = checkpoint["value"]
        if kind == "generate":
            result["actual_generated_from_durable_results"] += value["metadata"]["actual_generated_count"]
        elif kind in ("relax", "eos"):
            backend = operation.split(":", 1)[0]
            by_backend[backend][f"{kind}_journal_results"] += 1
            if kind == "relax":
                by_backend[backend]["relaxation_cache_hits"] += int(value["cache_hit"])
                by_backend[backend]["relaxation_calculations"] += int(not value["cache_hit"])
            elif value is not None:
                by_backend[backend]["eos_calculations"] += 1
                by_backend[backend]["eos_volume_points_recorded"] += len(value["sampled_volumes_ang3"])
    result["physical_by_backend"] = {k: dict(v) for k, v in by_backend.items()}
    return result


def validation_stats(root, failure):
    decisions = defaultdict(list)
    for p in sorted((root / "validation").glob("*/*.json")):
        decisions[p.parent.name].append(load(p))
    counts = Counter(row["outcome"] for rows in decisions.values() for row in rows)
    require(set(counts) <= {"PASS", "REVIEW", "REJECT"}, "unknown validator outcome")
    require(all([row["attempt"] for row in rows] == list(range(1, len(rows) + 1))
                and len(rows) <= 5 and all(row["outcome"] != "PASS" for row in rows[:-1])
                for rows in decisions.values()), "invalid validation checkpoint sequence")
    n = sum(counts.values())
    accepted = sum(rows[-1]["outcome"] == "PASS" for rows in decisions.values())
    exhausted = int(failure == "validation_exhausted")
    return {"decisions_with_completed_validation_attempt": len(decisions), "accepted_decisions": accepted,
            "accepted_after_correction": sum(len(rows) > 1 and rows[-1]["outcome"] == "PASS"
                                             for rows in decisions.values()),
            "attempts_by_outcome": dict(counts), "validation_attempt_failure_rate": safe_rate(n - counts["PASS"], n),
            "validation_exhausted_decisions": exhausted, "validation_exhaustion_rate":
            safe_rate(exhausted, len(decisions) or exhausted),
            "denominators": "attempts reaching validation (not HTTP failures); exhaustion among decisions reaching validation"}


def read_run(root, manifest, c, excluded, *, development):
    method, seed = manifest["method"], manifest["seed"]
    directory = root / method
    status_path = directory / "status.json"
    state = load(status_path) if status_path.is_file() else {}
    if state:
        require(state["seed"] == seed and state["method"] == method, "method status identity mismatch")
    width = c["budget"]["evaluation_per_round"]
    n = c["budget"]["rounds"]
    rounds = [load(p) for p in sorted((directory / "trajectories" / method).glob("round-*.json"))]
    require([r["round"] for r in rounds] == list(range(1, len(rounds) + 1)) and len(rounds) <= n,
            "noncontiguous CHGNet rounds")
    chg = [r for rd in rounds for r in rd["candidates"]]
    final = sorted((directory / "final" / method).glob("round-*.json"))
    require([p.name for p in final] == [f"round-{i}.json" for i in range(1, len(final) + 1)]
            and len(final) <= len(rounds), "noncontiguous MatterSim rounds")
    ms = [r for p in final for r in load(p)]
    sealed = state.get("search_status") == "completed" and state.get("seal_status") == "sealed"
    if sealed and not excluded:
        verify_method(root, c, manifest)
    evaluated = state.get("evaluation_status") == "completed"
    if evaluated and not excluded:
        require(sealed and state.get("evaluation_eligible") is True and len(final) == n, "ineligible completed MatterSim")
        if not development:
            require(load(directory / "oracle-receipt.json") == oracle_receipt(directory, method, n),
                    "MatterSim artifact receipt mismatch")
    observed_chg = outcomes(chg, width * n, len(rounds) * width, sealed and not excluded)
    observed_ms = outcomes(ms, width * n, len(final) * width, evaluated and not excluded)
    key = lambda r: (r["slot"], r["original_cif_sha256"])
    require({key(r) for r in ms} == {key(r) for rd in rounds[:len(final)] for r in rd["candidates"]},
            "MatterSim candidate slots/originals differ from CHGNet")
    cross = None
    if evaluated and not excluded:
        require(all(observed_ms[k] == state["primary_endpoints"][k] for k in NULL_ENDPOINTS),
                "MatterSim primary checkpoint inconsistent with slot records")
        hits_chg, hits_ms = candidate_hits(chg), candidate_hits(ms)
        first_chg = {key(r) for r in chg if (r.get("registry") or {}).get("discovery_credit", {}).get("operational")}
        cross = {"key": ["evaluation_slot", "original_cif_sha256"],
                 "chgnet_hit_candidates": sorted(hits_chg), "mattersim_hit_candidates": sorted(hits_ms),
                 "hit_intersection": sorted(hits_chg & hits_ms), "transfer_rate": safe_rate(len(hits_chg & hits_ms), len(hits_chg)),
                 "chgnet_hit_denominator": len(hits_chg),
                 "first_qualifying_chgnet_transfer_rate": safe_rate(len(first_chg & hits_ms), len(first_chg)),
                 "first_qualifying_chgnet_denominator": len(first_chg)}
    reservations = [load(p) for p in (directory / "reservations" / method).glob("round-*.json")]
    oracle = directory / "mattersim_reservation.json"
    return {"seed": seed, "method": method, "comparison": manifest["comparison"],
            "status": state or None, "search_complete": sealed and not excluded,
            "evaluation_complete": evaluated and not excluded,
            "chgnet": observed_chg, "mattersim": observed_ms, "cross_oracle": cross,
            "generation_slots_reserved": sum(r["generation_slots"] for r in reservations),
            "chgnet_slots_reserved": sum(r["evaluation_slots"] for r in reservations),
            "mattersim_slots_reserved": load(oracle)["slots"] if oracle.is_file() else 0,
            "search_rounds_durably_completed": len(rounds), "oracle_rounds_durably_completed": len(final),
            "chemical_system_allocation": {s: sum(r["chemical_system"] == s for r in rounds)
                                           for s in c["action_pool"]["systems"]} if method != "direct" else None,
            "dense_reward_trajectory": [r["mean_reward"] for r in rounds],
            "direct_out_of_pool_rejections": sum(r.get("outside_supported_chemical_space", False)
                                                 for rd in rounds for r in rd["screening"]["rows"]) if method == "direct" else None,
            "unsupported_factual_claim_rate": None,
            "validation": validation_stats(directory, state.get("search_failure")), "cost": group_costs(directory)}


def analyze(c, manifests, seed_paths, *, development=False):
    runs = []
    shared = []
    blocks = []
    for seed, methods in manifests.items():
        root = seed_paths[seed]
        status_file, started = root / "execution-status.json", root / "started.json"
        execution = load(status_file) if status_file.is_file() else {}
        scheduler_file = root / "systemd-exit.json"
        scheduler = load(scheduler_file) if scheduler_file.is_file() else {}
        if not development and root.exists():
            require(started.is_file(), "formal output without launch provenance")
            marker = load(started)
            require(marker["seed"] == seed and marker["release_seal_sha256"] == sha(FREEZE / "seal.json")
                    and (not scheduler or marker["invocation_id"] == scheduler["INVOCATION_ID"]),
                    "run is not from this release or supervisor invocation")
        # A reported complete schedule is final only after the service confirms exit.
        global_stop = execution.get("status") == "global_stop" or (
            bool(scheduler) and scheduler.get("SERVICE_RESULT") != "success")
        unfinished = started.is_file() and (execution.get("status") != "completed_schedule" or not scheduler)
        block_runs = [read_run(root, m, c, global_stop or unfinished, development=development) for m in methods.values()]
        for row in block_runs:
            row["seed_global_stop"] = global_stop
            row["seed_finalization_pending"] = unfinished and not global_stop
        runs.extend(block_runs)
        blocks.append({"seed": seed, "execution_status": execution.get("status", "not_started"),
                       "scheduler": scheduler or None, "resources": execution.get("resources")})
        shared_root = root / "shared"
        shared_status = load(shared_root / "status.json") if (shared_root / "status.json").is_file() else {}
        shared.append({"seed": seed, "status": shared_status or None,
                       "validation": validation_stats(shared_root, shared_status.get("failure")),
                       "cost": group_costs(shared_root)})
    methods = {}
    for name in sorted({row["method"] for row in runs}):
        subset = [row for row in runs if row["method"] == name]
        started = sum(bool(row["status"]) and row["status"]["search_status"] != "pending" for row in subset)
        n_search, n_eval = (sum(row[k] for row in subset) for k in ("search_complete", "evaluation_complete"))
        methods[name] = {"n_planned": len(subset), "n_started_or_shared_blocked": started, "n_search_complete": n_search,
                         "n_evaluated": n_eval, "search_completion_rate_planned": safe_rate(n_search, len(subset)),
                         "evaluation_completion_rate_planned": safe_rate(n_eval, len(subset)),
                         "validation_exhaustion_method_local": sum(row["validation"]["validation_exhausted_decisions"]
                                                                   for row in subset),
                         "shared_initial_blocked": sum(bool(row["status"]) and row["status"]["search_status"] == "blocked"
                                                       for row in subset),
                         "operational_sunp_complete_case": {b: describe([r[b]["operational_sunp"] for r in subset
                                                                         if r[b]["operational_sunp"] is not None])
                                                            for b in ("chgnet", "mattersim")}}
        attempts = Counter()
        for row in subset:
            attempts.update(row["validation"]["attempts_by_outcome"])
        methods[name]["validation_attempts_by_outcome"] = dict(attempts)
        methods[name]["validation_attempt_failure_rate"] = safe_rate(attempts["REJECT"] + attempts["REVIEW"], sum(attempts.values()))
        methods[name]["validation_exhaustion_rate"] = safe_rate(
            methods[name]["validation_exhaustion_method_local"],
            sum(row["validation"]["decisions_with_completed_validation_attempt"] for row in subset))
    mappings = {m: {r["seed"]: r["mattersim"]["operational_sunp"] for r in runs if r["method"] == m} for m in PAIR}
    pairs = paired_report(list(manifests), mappings["scalar"], mappings["diagnostic"])
    pairs["difference_units"] = f"MatterSim Operational discoveries per {c['budget']['evaluation_slots']} fixed evaluation slots"
    for pair in pairs["pairs"]:
        pair["method_statuses"] = {r["method"]: r["status"] for r in runs if r["seed"] == pair["seed"] and r["method"] in PAIR}
    costs = [r["cost"] for r in [*runs, *shared]]
    unknown = sum(g["unknown_api_cost_requests"] for g in costs)
    known = sum(g["known_estimated_api_usd"] for g in costs)
    operation_counts = Counter()
    for cost in costs:
        operation_counts.update(cost["operation_counts"])
    return {"protocol": "phase4-v2", "mode": "development_not_formal" if development else "formal",
            "planned_slots_per_method_backend": c["budget"]["evaluation_slots"],
            "blocks": blocks, "runs": runs, "by_method": methods, "paired_matterSim_primary": pairs,
            "shared_initial_groups": shared, "cohort_costs": {
                "api_dispatches": sum(g["api_attempts"] for g in costs), "known_estimated_api_usd": known,
                "unknown_api_cost_requests": unknown, "total_estimated_api_usd": known if not unknown else None,
                "api_committed_usd": sum(g["api_committed_usd"] for g in costs), "actual_invoice_usd": None,
                "gpu_kernel_seconds": None, "operation_counts": dict(operation_counts),
                "actual_generated_from_durable_results": sum(g["actual_generated_from_durable_results"] for g in costs),
                "generation_slots_reserved": sum(r["generation_slots_reserved"] for r in runs),
                "chgnet_slots_reserved": sum(r["chgnet_slots_reserved"] for r in runs),
                "mattersim_slots_reserved": sum(r["mattersim_slots_reserved"] for r in runs)},
            "interpretation": ("Complete-case summaries only. No imputation; incomplete endpoints are null. "
                               "Direct is external; approximate local-hull hits do not establish thermodynamic stability. "
                               "Formal unsupported-claim rate requires a separate blinded manual audit.")}


def development_inputs():
    from phase42_execute import DEV_SEED, DEV_ROUNDS, DEV_METHODS, configuration
    from phase42_integration_audit import audit
    root = STUDY.parent / "phase42_dev_seed94201_integration"
    audit(root)
    c, _, _ = configuration(DEV_SEED, DEV_METHODS[0])
    c["budget"] = {**c["budget"], "rounds": DEV_ROUNDS, "evaluation_slots": 4 * DEV_ROUNDS}
    manifests = {DEV_SEED: {m: {"seed": DEV_SEED, "method": m, "comparison": "development",
                              "config": configuration(DEV_SEED, m)[1]} for m in DEV_METHODS}}
    return c, manifests, {DEV_SEED: root}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--development", action="store_true", help="replay only the existing Phase 4.2 development run")
    args = p.parse_args()
    require(not args.output.exists(), "analysis output already exists")
    require(not args.output.resolve().is_relative_to(STUDY), "write analysis outside formal seed roots")
    with (Journal(STUDY).lock() if not args.development and STUDY.is_dir() else nullcontext()):
        if args.development:
            c, manifests, roots = development_inputs()
        else:
            c, manifests = verify()
            roots = {seed: STUDY / f"seed{seed}" for seed in manifests}
        result = analyze(c, manifests, roots, development=args.development)
    save(args.output, result)
    print(args.output)


if __name__ == "__main__":
    main()
