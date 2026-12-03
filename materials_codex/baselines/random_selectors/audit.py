"""Build the delivery freeze and verify it on archived inputs without scientific dispatches."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from materials_agent.search.crn_pool import sha
from materials_agent.search.journal import save
from materials_agent.search.runtime import ExperimentRunner, aggregate
from materials_agent.tools.mattergen_conditioned import ConditionedGenerationConfig
from materials_codex.made_plus_v2.acquisition import Feature, geometry, rank
from materials_codex.made_plus_v2.results import audit_episode
from materials_codex.made_plus_v2.study import PILOT, ROOT, read, verify
from materials_codex.multigenerator.backend import Provider
from materials_codex.session import finding
from workflow_bench.cli import compute_guard

from .matched import METHODS, PURCHASES_PER_STAGE, REFERENCE, SCOPE, SEEDS, MatchedBuffer, MatchedInputs, objective, schedule, science_identity
from .policy import RNG_NAMESPACE
from .runner import search


def require(condition, message):
    if not condition:
        raise ValueError(message)


def gather_batch(folder, spec, generator, configs):
    request = spec["request"]
    count = request["num_attempts"]
    seed = spec["seed"]
    if generator == "mattergen":
        names = ("generation_metadata.json", "candidate_manifest.json")
        meta, manifest = (read(folder / name) for name in names)
        config = ConditionedGenerationConfig(chemical_system=request["system"], target_hull_ev_atom=request["target_hull"],
                                              seed=seed, batch_size=count, generation_budget=count, candidate_prefix="mg")
        require(meta["config"] == asdict(config) and meta["status"] == "success" and not meta["synthetic"]
                and meta["effective_batch_size"] == meta["actual_generated_count"] == count and meta["num_batches"] == 1
                and meta["checkpoint_sha256"] == configs["capabilities"]["checkpoint"]
                and meta["checkpoint_config_sha256"] == configs["checkpoint_config_sha256"], "mattergen_generation_identity")
        require([row["generation_index"] for row in manifest] == list(range(count)), "mattergen_attempt_order")
        rows = [{"path": f"{folder.name}/candidate_pool/{row['cif_path']}", "expected_sha": row["cif_sha256"],
                 "actual_seed": seed} for row in manifest]
    else:
        names = ("jobs.json", "generated.json")
        jobs, manifest = (read(folder / name) for name in names)
        require(jobs == {"jobs": spec["jobs"], "seed": seed} and len(spec["jobs"]) == 1
                and spec["jobs"][0][1:] == [3, count] and request["n_samples"] == count
                and request["max_factor"] == 1, "chemeleon_attempt_semantics")
        rows = []
        for index, original in enumerate(manifest):
            require(original["actual_seed"] == seed and [original["expected_formula"], original["expected_atoms"]]
                    == spec["jobs"][0][:2], "chemeleon_sample_identity")
            allowed = ("actual_seed", "expected_formula", "expected_atoms", "expected_sha", "composition_matches", "dimension_ok", "failure")
            row = {k: original[k] for k in allowed if k in original}
            if original.get("path"):
                require(Path(original["path"]).name == f"raw_{index:03}.cif", "chemeleon_attempt_order")
                row["path"] = f"{folder.name}/raw_{index:03}.cif"
            rows.append(row)
    require(len(rows) == count, "generation_attempt_count")
    return {"schedule": spec, "rows": rows,
            "receipts": {f"{folder.name}/{name}": sha(folder / name) for name in names}}


def freeze(folder, obj):
    preflight = read(REFERENCE / "gpu_preflight.json")
    provider = Provider(folder, "live", SEEDS[0], PILOT)
    try:
        science = science_identity(provider.a, obj.systems)
        require(sha(provider.a.novelty_path) == science["novelty_reference"]["sha256"], "novelty_reference_hash")
        for system in obj.systems:
            for backend, identity in science["references"][system].items():
                historic = preflight["reference_coverage"][system][backend]
                require(all(historic[k] == value for k, value in identity.items()), "frozen_reference_changed")
        capabilities = provider.capabilities()
        mattergen_config = sha(provider.checkpoint / "config.yaml")
        mattergen_checkpoint = sha(provider.checkpoint / "checkpoints/last.ckpt")
        require(mattergen_checkpoint == capabilities["mattergen"]["checkpoint"], "mattergen_checkpoint_hash")
        chemeleon = capabilities["chemeleon"]
        require(chemeleon["generator_version"] == preflight["science_env"]["chemeleon_git"], "chemeleon_version")
        for name, ref in chemeleon["composition_checkpoint_files"].items():
            paths = {str(PILOT / "weights" / ref["file"]): ref["sha256"]} if name != "text-encoder" else {
                str(PILOT / "lfoppiano/MatTPUSciBERT" / file): digest for file, digest in ref["files"].items()}
            require(all(preflight["checkpoint_hashes"][path] == digest for path, digest in paths.items()), "chemeleon_checkpoint_manifest")
    finally:
        provider.close()

    configs, streams, allocations = {}, {}, {}
    for method, (reference, generator) in METHODS.items():
        config = {"reference_method": reference, "generator_id": generator, "capabilities": capabilities[generator],
                  "generation_source": "frozen archived generator-only draws", "evaluation_slots_per_batch": PURCHASES_PER_STAGE}
        if generator == "mattergen":
            config["checkpoint_config_sha256"] = mattergen_config
        configs[method] = config
        for seed in SEEDS:
            label = f"{method}-{seed}"
            allocations[label] = [method, seed]
            home = REFERENCE / "episodes" / f"{reference}-{seed}"
            state = read(home / "state.json")
            generated = [op for op in state["operations"] if op["action"] == "generate"]
            specs = schedule(method, seed, obj)
            require(len(generated) == len(specs), "historical_generation_batch_count")
            streams[label] = []
            for op, spec in zip(generated, specs):
                require(op["params"] == spec["request"] and op["status"] == "completed", "historical_generation_schedule")
                streams[label].append(gather_batch(home / "generated" / str(op["index"]), spec, generator, config))
    save(folder / "method_configs.json", {"methods": configs, "objective": obj.model_dump(), "science": science})
    save(folder / "generation_streams.json", streams)
    save(folder / "execution_manifest.json", {"run_id": folder.name, "rng_namespace": RNG_NAMESPACE,
         "reference_protocol_sha256": sha(REFERENCE / "protocol_frozen.json"), "allocations": allocations,
         "command_module": "materials_codex.baselines.random_selectors.runner",
         "status": "prepared_for_future_execution",
         "logical_ceiling_per_allocation": obj.limits.model_dump(),
         "logical_ceiling_all_allocations": {k: v * len(allocations) for k, v in obj.limits.model_dump().items()},
         "new_generator_attempts_planned": 0,
         "frozen_files": {name: sha(folder / name) for name in ("method_configs.json", "generation_streams.json")},
         "implementation_files": {str(p.relative_to(ROOT)): sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})


def verify_physics(home, state, reference, output, scorable):
    seal = read(home / "seal.json")
    order = state["order"]
    require(state["stage"] == "validated" and len(order) == len(set(order)) and seal["order"] == [
        [cid, state["candidates"][cid]["original_cif_hash"]] for cid in order], "historical_search_seal")
    operations = state["operations"]
    require([op["params"]["candidate_id"] for op in operations if op["action"] == "chgnet"] == order
            and [op["params"]["candidate_id"] for op in operations[-len(order):]] == order
            and all(op["action"] == "mattersim" for op in operations[-len(order):]), "historical_mattersim_embargo")
    saved_final = read(home / "final.json")
    require(saved_final["seal"] == sha(home / "seal.json"), "historical_seal_hash")
    ctx = SimpleNamespace(root=output, config={"physical": reference["physical"]}, evaluation_slots=1)
    missing_eos = {"chgnet": 0, "mattersim": 0}
    terminal = []
    for slot, cid in enumerate(order, 1):
        candidate = state["candidates"][cid]
        original = candidate["original_cif_hash"]
        require(sha(home / "cifs" / f"{original}.cif") == original, "historical_buffer_cif_hash")
        for backend in ("chgnet", "mattersim"):
            receipt = Path(candidate["raw_" + backend])
            record = read(receipt)
            proof, row = record["proof"], record["row"]
            ref = reference["references"][candidate["chemical_system"]][backend]
            raw_path = home / "measurements" / backend / cid / f"{backend}_candidate_results.json"
            require(sha(raw_path) == proof["raw_sha256"] and sha(receipt) == candidate[backend]["evidence_ref"], "historical_raw_evidence_hash")
            require(proof["original_cif"] == row["original_cif_sha256"] == original == sha(Path(row["original_cif"])), "historical_shared_cif_hash")
            require(row["backend"] == backend and row["energy_record"]["calculation_identity"]["model"] == ref["model"]
                    and proof["weight_sha256"] == ref["model"]["checkpoint_sha256"]
                    and proof["protocol"] == reference["protocol"] == seal["protocol"]
                    and proof["reference_sha256"] == ref["identity"], "historical_physical_identity")
            hull = row["hull_sensitivity"]["expanded_all"]
            require(not hull.get("valid") or hull["reference_hull_version"] == ref["hull_version"], "historical_hull_version")
            raw, = read(raw_path)
            # V3PhysicalPipeline attaches the V2 provider's pass marker only to the returned CHGNet row.
            if backend == "chgnet":
                raw["v3_prefilter"] = {"pass": True}
            reannotated, = ExperimentRunner.annotate(ctx, [raw], "multi", slot, backend)
            # Rejection reasons are built from a set in V2. Compare membership across Python processes.
            for payload in (row, reannotated):
                for details in (payload, *payload["endpoints"].values()):
                    for key in ("rejections", "missing"):
                        if key in details:
                            details[key].sort()
            require(reannotated == row, f"historical_registry_or_scoring_changed:{home.name}:{cid}:{backend}")
            fresh = finding(reannotated, sha(receipt))
            require({**fresh, "availability": "evaluated"} == candidate[backend], "historical_finding_changed")
            if not row.get("eos") or row["eos"]["status"] != "success":
                missing_eos[backend] += 1
                require(fresh["bulk_modulus"]["value"] is None and fresh["criteria"]["bulk_modulus"] == "unknown", "historical_missing_eos")
            if backend == "mattersim":
                terminal.append(reannotated)
    metrics = aggregate(terminal, 16)
    for criterion in ("operational", "conservative"):
        credits = [r["registry"]["cluster_id"] for r in terminal
                   if r["registry"] and r["registry"]["discovery_credit"][criterion]]
        require(len(credits) == len(set(credits)), "duplicate_discovery_credit")
    require(metrics == saved_final["metrics"] and metrics["operational_sunp"] == int(scorable["sunp16"])
            and metrics["operational_nAUC"] == float(scorable["nauc16"]), "historical_metrics_changed")
    return {"verified_pairs": len(order), "missing_eos": missing_eos, "sunp16": metrics["operational_sunp"],
            "nauc16": metrics["operational_nAUC"]}


def verify_allocation(folder, output, method, seed, historical_metrics):
    inputs = MatchedInputs(folder, method, seed)
    inputs.verify_sources()
    label = f"{inputs.reference}-{seed}"
    home = REFERENCE / "episodes" / label
    state = read(home / "state.json")
    original = state["candidates"]
    require(state["identity"]["objective"] == inputs.obj.model_dump() and state["identity"]["generators"] == [inputs.generator],
            "historical_initial_configuration")
    require(read(REFERENCE / "launch" / label / "exit.json")["status"] == "completed", "historical_allocation_incomplete")
    with TemporaryDirectory(dir=output) as tmp:
        workspace = Path(tmp)
        session = MatchedBuffer(workspace / "dry", method, seed, inputs)
        try:
            session.verify_science(inputs.science)
            require(not session.s["candidates"] and not session.s["order"] and not any(session.s["ledger"].values()), "initial_buffer_nonempty")

            def archived_screen(candidate, path):
                previous = original[candidate["candidate_id"]]
                require(sha(path) == previous["original_cif_hash"], "archived_spe_input_identity")
                return previous["spe"]

            with patch.object(session.engine, "screen", side_effect=archived_screen), patch.object(
                session.engine, "physics", return_value=(None, {"reason": "offline_no_counterfactual_measurement"}),
            ) as physics:
                final = search(session, inputs.schedule, method, seed)
                require(final["metrics"] is None and session.s["ledger"] == state["ledger"], "dry_scorability_or_budget")
                require([call.args[2] for call in physics.call_args_list] == ["chgnet"] * len(state["order"]) + ["mattersim"] * len(state["order"]),
                        "dry_mattersim_embargo")
            fields = ("generator_id", "checkpoint", "conditions", "batch", "attempt", "seed", "dispatch_seed",
                      "status", "original_cif_hash", "duplicate_of", "formula", "canonical_composition", "spe")
            matched = {cid: {k: c.get(k) for k in fields} for cid, c in session.s["candidates"].items()}
            require(matched == {cid: {k: c.get(k) for k in fields} for cid, c in original.items()}, "candidate_pool_or_eligibility_changed")
            screens = [[op["params"] for op in record["operations"] if op["action"] == "spe"] for record in (session.s, state)]
            require(screens[0] == screens[1], "screening_order_changed")
            trace = read(session.root / "selection.json")
            require(len(session.s["order"]) == len(set(session.s["order"])), "random_duplicate_purchase")
            require(len({matched[cid]["original_cif_hash"] for cid in session.s["order"]}) == len(session.s["order"]), "random_duplicate_cif_purchase")
            for entry in trace["decisions"]:
                entry.pop("chgnet_evidence", None)
                entry.pop("mattersim_evidence", None)
        finally:
            session.engine.close()

        _, historic_choices, _ = audit_episode(REFERENCE, label, state)
        require(all(item["ranks"]["pareto"] == 1 for item in historic_choices), "historical_pareto_selector_changed")
        verified_scoring = verify_physics(home, state, inputs.science, workspace / "rescore", historical_metrics[label])
        features = {cid: Feature.from_candidate(c, geometry(home / "cifs" / f"{c['original_cif_hash']}.cif", c["original_cif_hash"]))
                    for cid, c in original.items() if c["status"] == "eligible"}
        generation_batches = [op["index"] for op in state["operations"] if op["action"] == "generate"]
        used = []
        for entry in trace["decisions"]:
            cid = entry["selected_candidate_id"]
            if cid:
                population = [features[key] for key in entry["eligible_candidate_ids"]]
                entry["diagnostic_pareto_rank"] = 1 + [f.cid for f in rank(population, "pareto", used)].index(cid)
                entry["earlier_batch"] = matched[cid]["batch"] < generation_batches[entry["stage"]]
                used.append(features[cid])
        trace["purpose"] = "CPU-only policy decisions on genuine pools and SPE receipts, with no counterfactual full outcomes"
        report = {"reference": label, "generator": inputs.generator, "batches": len(inputs.schedule),
                  "exact_draw_hashes_and_buffer_membership": True, "initial_buffer_empty": True, "generation_history_independent": True,
                  "screening_order_and_ledger_match": True, "logical_used": state["ledger"],
                  "historical_earlier_batch_picks": sum(x["earlier_batch"] for x in historic_choices),
                  "random_earlier_batch_picks": sum(e.get("earlier_batch", False) for e in trace["decisions"]),
                  "random_picks_below_pareto_top4": sum(e.get("diagnostic_pareto_rank", 0) > 4 for e in trace["decisions"]),
                  "historical_scoring": verified_scoring}
        print(f"{inputs.label}: {report['logical_used']}, {verified_scoring['verified_pairs']} evidence pairs verified", flush=True)
        return report, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("--freeze", action="store_true", help="rebuild the offline generation and configuration manifests")
    args = parser.parse_args()
    folder = args.delivery.resolve()
    require(folder.parent == SCOPE and folder.is_dir(), "invalid_delivery_folder")
    with compute_guard(folder):
        protocol = verify(REFERENCE)
        obj = objective(protocol)
        require(protocol["seeds"] == list(SEEDS) and obj.limits.model_dump() == {
            "generation": 64, "spe": 64, "chgnet": 16, "mattersim": 16, "decisions": 0}, "frozen_v2_budget")
        if args.freeze:
            freeze(folder, obj)
        with (REFERENCE / "method_results.csv").open() as handle:
            historical_metrics = {row["label"]: row for row in csv.DictReader(handle)}
        reports, traces = {}, {}
        for method in METHODS:
            for seed in SEEDS:
                key = f"{method}-{seed}"
                reports[key], traces[key] = verify_allocation(folder, folder, method, seed, historical_metrics)
        save(folder / "parity.json", reports)
        save(folder / "rng_reproducibility.json", traces)


if __name__ == "__main__":
    main()
