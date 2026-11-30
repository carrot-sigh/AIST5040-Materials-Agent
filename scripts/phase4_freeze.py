"""Build then explicitly seal an additive Phase 4 benchmark. No scientific execution."""
from copy import deepcopy
import argparse
import ast
import json
from pathlib import Path
import shutil
import sys

from phase4_execute import ROOT, FREEZE, load, sha, validate


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def row(path):
    path = Path(path)
    return {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "sha256": sha(path), "bytes": path.stat().st_size}


def build():
    if (FREEZE / "seal.json").exists() or (FREEZE / "benchmark.json").exists():
        raise SystemExit("Existing freeze/build: do not overwrite; version any scientific correction.")
    sys.path.insert(0, str(ROOT / "src"))
    from pymatgen.core import Element
    from materials_agent.search.grounded_planner import SYSTEM_PROMPT, SCHEMA, PROMPT_VERSION
    from materials_agent.search.journal import digest
    evidence = load(FREEZE / "evidence.json")
    proposal = load(ROOT / "configs/benchmark-freeze-proposal-phase33.json")
    policy = proposal["elemental_policy"]
    allowed = sorted(set(policy["allowed_elements"]) - {"Re"})
    forbidden = sorted(set(policy["forbidden_elements"]) | {"Re"})
    assert set(allowed).isdisjoint(forbidden)
    assert set(allowed) | set(forbidden) == {e.symbol for e in Element}
    assert all(Element(e).Z <= 83 for e in allowed)
    elements = {
        "version": "phase4-elements-1", "frozen": True,
        "allowed_elements": allowed, "forbidden_elements": forbidden,
        "delta_from_phase33_proposal": {"removed_allowed": ["Re"], "added_forbidden": ["Re"]},
        "remaining_exclusions_preserved": True,
        "rules": ["preserve all designated exclusions in available reviewed proposal",
                  "Z <= 83", "exclude noble gases", "explicitly exclude Re"],
        "all_118_elements_partitioned": True,
        "formal_elements_only": ["B", "C", "N", "Ti", "V"],
        "proposal_provenance_limitation": "Original pre-repository proposal absent; all available reviewed-proposal exclusions preserved exactly except requested Re correction.",
        "approval_basis": "Phase 4 user instruction explicitly corrects Re, accepts local hulls, and restricts the four-system benchmark.",
        "not_a_training_whitelist": True,
        "element_audit": [{"element": e.symbol, "Z": e.Z,
                           "allowed": e.symbol in allowed} for e in Element],
    }
    save(FREEZE / "elements.json", elements)

    tree = ast.parse((ROOT / "src/materials_agent/search/baseline_policies.py").read_text())
    # Copy the literal unchanged One-Shot instruction directly from existing source.
    oneshot_prompt = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                          and isinstance(n.value, str) and n.value.startswith("Plan the entire chemical-system sequence"))
    prompts = {"grounded": {"version": PROMPT_VERSION, "system_prompt": SYSTEM_PROMPT,
                             "system_prompt_utf8_sha256": __import__("hashlib").sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                             "schema": SCHEMA, "schema_canonical_sha256": digest(SCHEMA),
                             "payload_builder_source": row(ROOT / "src/materials_agent/search/runtime.py")},
               "oneshot": {"system_prompt": oneshot_prompt,
                            "system_prompt_utf8_sha256": __import__("hashlib").sha256(oneshot_prompt.encode()).hexdigest(),
                            "schema_and_input_builder_source": row(ROOT / "src/materials_agent/search/baseline_policies.py"),
                            "rounds": 4, "action_enum": proposal["action_pool"]["systems"]},
               "canonical_json": "UTF-8 json.dumps(sort_keys=True,separators=(',', ':'),allow_nan=False)",
               "no_prompt_tuning": True, "no_forced_exploration": True}
    save(FREEZE / "prompts.json", prompts)
    models = {"revision": proposal["physical"]["reference_version"],
              "files": [dict(v, role=k) for k, v in evidence["files"].items() if k != "novelty_dataset"],
              "input_acceptance": evidence["checkpoint_tensor_shapes_cpu_only"],
              "element_support": [
                  {"element": e, "Z": Element(e).Z,
                   "mattergen_sampling_mask_permits": Element(e).Z in evidence["mattergen_sampling_atomic_numbers"],
                   "conditional_checkpoint_embedding_and_condition_vector_accept": True,
                   "direct_checkpoint_embedding_accepts": True,
                   "chgnet_checkpoint_embedding_accepts_Z_minus_1": True,
                   "mattersim_checkpoint_one_hot_accepts_Z": True,
                   "checkpoint_specific_training_frequency": None,
                   "checkpoint_specific_training_presence_independently_verified": None,
                   "accuracy_for_arbitrary_ternaries_verified": False}
                  for e in elements["formal_elements_only"]],
              "documentation": evidence["documentation"],
              "training_scope": {
                  "mattergen": "Pinned conditional config points to datasets/cache/alex_mp_20/train; documentation describes Alex-MP-20 base. This does not establish per-element or per-ternary fine-tuning coverage.",
                  "chgnet": "Checkpoint 0.3.0; official documentation: MPtrj, September 2022 MP GGA/GGA+U trajectories; no audited checkpoint-specific per-element counts.",
                  "mattersim": "Pinned v1.0.0-1M; card 3M structures / 880K parameters. Paper reports first-89-element domain; not a checkpoint-specific element-frequency table. No stronger training claim is made."},
              "gpt": {"pilot_request_model": "gpt-4.1-mini", "pilot_response_model": "gpt-4.1-mini-2025-04-14",
                      "formal_request_and_required_response_model": "gpt-4.1-mini-2025-04-14",
                      "status": "deprecated_but_available_at_freeze", "availability": evidence["gpt_availability"],
                      "capabilities": "Responses, temperature=0, max_output_tokens=2600, strict json_schema; successful Phase3.3R requests and captured official API/model documentation",
                      "new_generation_probe_performed": False, "automatic_model_substitution": False}}
    assert all(r["mattergen_sampling_mask_permits"] for r in models["element_support"])
    assert evidence["gpt_availability"].get("snapshot_available") is True
    save(FREEZE / "models.json", models)

    pool_path = ROOT / proposal["action_pool"]["source"]
    pool = load(pool_path)
    refs = {"dataset": dict(evidence["files"]["novelty_dataset"],
                            name="TRI2024correction / Alex-MP", revision=proposal["physical"]["reference_version"]),
            "files": [row(pool_path), dict(evidence["files"]["novelty_dataset"])],
            "systems": [], "new_reference_calculations_allowed": False,
            "policy": proposal["reference_policy"],
            "source_protocol": row(ROOT / "docs/phase22-v3-evaluation-protocol.md")}
    seen = set()
    for a in pool["actions"]:
        directory = ROOT / a["artifact_directory"]
        manifest_path = directory / "bounded_reference_manifest.json"
        assert sha(manifest_path) == a["frozen_manifest_sha256"]
        manifest = load(manifest_path)
        copied = FREEZE / "references" / a["chemical_system"]
        copied.mkdir(parents=True, exist_ok=True)
        record = {"chemical_system": a["chemical_system"], "action": a,
                  "reference_manifest": row(manifest_path), "coverage": manifest["coverage"],
                  "nested_counts": {k: len(v) for k, v in manifest["nested_sets"].items()}, "backends": {}}
        for filename in ["bounded_reference_manifest.json", "chgnet_references.json", "mattersim_references.json"]:
            p = directory / filename
            shutil.copyfile(p, copied / filename)
            refs["files"].append(row(p))
        included = [r for r in manifest["records"] if r["structure_sha256"] in set(manifest["included_structure_hashes"])]
        successful_by_model = []
        for backend in ["chgnet", "mattersim"]:
            report_path = directory / f"{backend}_references.json"
            report = load(report_path)
            assert sha(report_path) == a["backends"][backend]["reference_report_sha256"]
            assert len(included) == len(report["records"])
            success_set = []
            for original, result in zip(included, report["records"]):
                assert original["structure_sha256"] == result["input_structure_sha256"]
                if result["status"] != "success":
                    continue
                p = Path(result["relaxed_cif"])
                assert sha(p) == result["relaxed_cif_sha256"]
                if str(p) not in seen:
                    refs["files"].append(row(p))
                    seen.add(str(p))
                success_set.append({"reference_id": original["reference_id"],
                                    "input_structure_sha256": original["structure_sha256"],
                                    "relaxed_cif_sha256": result["relaxed_cif_sha256"],
                                    "total_energy_ev": result["total_energy_ev"],
                                    "cache_key": result["cache_key"],
                                    "calculation_identity": result["calculation_identity"]})
            assert len(success_set) == a["backends"][backend]["successful"]
            successful_by_model.append({r["input_structure_sha256"] for r in success_set})
            record["backends"][backend] = {
                "successful_set_canonical_sha256": digest(success_set),
                "successful": len(success_set), "failed": report["failed"],
                "model_identity": report["model_identity"],
                "missing_elemental_terminals": a["backends"][backend]["missing_elemental_terminals"],
                "source_report": row(report_path), "energy_and_structure_records": success_set,
                "attempt_ledger_preserved_in_report": True}
        record["common_successful_structure_hashes"] = sorted(set.intersection(*successful_by_model))
        refs["systems"].append(record)
    save(FREEZE / "references.json", refs)
    save(FREEZE / "dependencies.json", {"python": evidence["python"], "installed_distributions": evidence["dependencies"],
                                      "external_source_files": evidence["external_source_files"],
                                      "upgrade_during_formal_runs": False})

    methods = {
        "random": {"name": "Random System", "comparison": "main_controlled",
                   "definition": "Uniform random system, counter replay using Python Random(policy seed); repeated systems permitted."},
        "linucb": {"name": "LinUCB", "comparison": "main_controlled", "alpha": 1.,
                   "definition": "Existing 8-feature shared linear model; A=I,b=0; fixed features/scales; seeded 1e-12 tie-break; no added forced exploration."},
        "oneshot": {"name": "GPT One-Shot", "comparison": "main_controlled",
                    "definition": "One strict-schema full 4-action sequence durably committed before feedback; no replanning.",
                    "max_attempts_for_sequence": 1},
        "scalar": {"name": "GPT Scalar", "comparison": "main_controlled",
                   "definition": "CHGNet aggregate history only, fixed grounded prompt/schema; shared initial with Diagnostic."},
        "diagnostic": {"name": "GPT Diagnostic", "comparison": "main_controlled",
                       "definition": "Same as Scalar plus existing CHGNet candidate diagnostics, independently conditioned after round one."},
        "direct": {"name": "MatterGen Direct", "comparison": "external_separate",
                   "definition": "Official ml_bulk_modulus checkpoint, K=250 GPa, guidance=2, no chemistry conditioning; exact-pool post-filter; no replacements.",
                   "candidate_physics_validation": "unvalidated: all 16 development samples were out of pool",
                   "fairness": "Do not infer GPT superiority from different chemistry-conditioning attrition."}}
    save(FREEZE / "methods.json", methods)
    config = deepcopy(proposal)
    for k in ["formal_experiments_proposed_only", "owner_approval", "readiness", "source_hashes"]:
        config.pop(k, None)
    config.update(version="phase4-v1", status="scientifically_frozen_execution_not_authorized",
                  freeze_date="2026-11-29", methods="benchmark/phase4-v1/methods.json",
                  seeds=[101, 102, 103, 104, 105],
                  budget=dict(rounds=4, generation_per_round=16, evaluation_per_round=4,
                              generation_slots=64, evaluation_slots=16))
    config["elemental_policy"] = {"path": "benchmark/phase4-v1/elements.json", "sha256": sha(FREEZE / "elements.json"),
                                  "allowed_count": 45, "forbidden_count": 73}
    config["action_pool"]["restricted_chemical_space_benchmark"] = True
    config["action_pool"]["post_outcome_expansion_or_removal_allowed"] = False
    config["physical"].update(element_config="benchmark/phase4-v1/elements.json",
                              status="scientifically_frozen", experiment_id="phase4-v1",
                              uniqueness_scope="persistent independent policy/backend registry; first qualifying discovery")
    config["api"].update(model="gpt-4.1-mini-2025-04-14",
                          max_serialized_request_bytes=200000,
                          reliability_gate="Existing Phase3.3R 20/20 accepted; do not repeat during freeze.",
                          application_retry="Grounded: at most 2 attempts, only completed responses failing validation may be retried. One-Shot: 1 attempt. All transport/HTTP exceptions stop; indeterminate dispatch never retried.")
    config["planner_config"] = {**load(ROOT / "results/exp006_20261128/prepared.json")["planner_config"],
                                "model": config["api"]["model"]}
    config["paths"] = {**load(ROOT / "results/exp006_20261128/prepared.json")["paths"],
                        "direct": "results/phase33_assets/checkpoints/ml_bulk_modulus",
                        "energy_cache": "results/formal_phase4_v1/energy_cache"}
    config["required_runtime_versions"] = load(ROOT / "results/phase33r_20261129/dependency_versions.json")
    config["metrics"] = {
        "primary": "MatterSim Operational S.U.N.P.@16",
        "secondary": ["CHGNet Operational S.U.N.P.@16", "operational normalized discovery AUC",
                      "fixed-slot cumulative discovery curves", "Conservative confirmed hits",
                      "Conservative unresolved potential hits", "Conservative discovery count bounds",
                      "candidate-level cross-oracle hit intersection and transfer",
                      "component-wise pass rates with missing denominators", "cross-round structural duplicate rate",
                      "chemical-system allocation", "dense reward trajectories", "unsupported factual claim rate",
                      "generation/screening/relaxation/EOS/API/reference costs"],
        "nAUC": "sum cumulative first-qualifying operational discoveries at slots 1..16 / 136",
        "undefined": None, "incomplete_at16_and_AUC": None,
        "unused_slot_in_complete_run": "carry cumulative count; no candidate or invented physical label",
        "cross_oracle_key": ["evaluation_slot", "original_cif_sha256"],
        "unsupported_claim_audit": "Claim-level manual blinded two-assessor evidence audit; unsupported observed factual assertions / all observed factual assertions. Exclude explicitly marked unverified hypotheses; disagreements adjudicated. Report null pending audit or zero denominator. Deterministic grounding checks are separate, not semantic truth."}
    config["failure_policy"] = {
        "required_decision_failure": "preserve partial results, mark run and affected pair incomplete, record cause and unknown costs",
        "fallback_allowed": False, "replace_seed_allowed": False, "selective_restart_allowed": False,
        "indeterminate_dispatch_retry_allowed": False,
        "unknown_cost": None, "overall_accounting": "all 30 planned, completed, incomplete, not started and pending evaluation",
        "paired_analysis": "explicitly enumerate missing/incomplete pairs; no zero imputation",
        "unhandled_physical_or_implementation_failure": "preserve and mark incomplete; no silent rerun",
        "bug_amendment": "document bug and affected experiments, create new protocol version; never mutate this freeze"}
    config["matching_and_independence"] = {
        "generation_seed": "1000*formal_seed + (round-1), identical across compatible action-round computations",
        "policy_seed": "formal_seed", "gpt_sampling_seed_sent": None,
        "external_determinism_guaranteed": False,
        "pair_initial": "one decision shared before any feedback; subsequent own-policy history only",
        "histories_rewards_registries": "independent per policy; CHGNet and MatterSim registries separate",
        "cache": "paired identical physical operations via existing checksummed journal; new formal-only energy cache uses exact structure/model/relaxation identity; no policy/registry reuse; every method charged full logical budget"}
    config["analysis_plan"] = {
        "primary_contrast": "Diagnostic minus Scalar, paired seeds, MatterSim Operational S.U.N.P.@16",
        "test": "two-sided exact sign-flip test of paired mean; enumerate 2^n complete-pair sign assignments, ties retained",
        "n": 5, "minimum_two_sided_p_at_n5": 0.0625,
        "other_methods_and_secondary_metrics": "descriptive, per-seed values, mean and sample SD when defined; no confirmatory multiple unregistered contrasts",
        "failure_reporting": "complete-case contrast explicitly labelled; retain all planned attrition and partial bounds; no all-planned point estimate from missing runs",
        "no_seed101_tuning": True, "confidence_interval": None,
        "inference_limitation": "tiny sample and restricted chemical space; no diagnostic superiority established by development pair"}
    config["manifests"] = {"models": "benchmark/phase4-v1/models.json",
                           "references": "benchmark/phase4-v1/references.json",
                           "prompts": "benchmark/phase4-v1/prompts.json",
                           "dependencies": "benchmark/phase4-v1/dependencies.json",
                           "source": "benchmark/phase4-v1/source-manifest.json"}
    save(FREEZE / "benchmark.json", config)
    for seed in config["seeds"]:
        for method in methods:
            pair = method in ("scalar", "diagnostic")
            group = f"seed{seed}/" + ("paired" if pair else method)
            runconfig = {"schema_version": 1, "experiment_id": f"phase4-v1-{group.replace('/', '-')}",
                         "rounds": 4, "seed": seed * 1000, "generation_per_round": 16,
                         "evaluation_per_round": 4, "action_pool": config["action_pool"]["source"],
                         "variants": ["scalar", "diagnostic"] if pair else [method],
                         "physical": config["physical"], "shared_initial_no_feedback_decision": pair,
                         "fallback_allowed": False, "max_attempts_per_decision": 2}
            save(FREEZE / "experiments" / f"{method}-seed{seed}.json", {
                "schema_version": 1, "protocol_version": "phase4-v1",
                "benchmark_sha256": sha(FREEZE / "benchmark.json"),
                "method": method, "seed": seed, "comparison": methods[method]["comparison"],
                "status": "planned_not_authorized", "logical_budget": config["budget"],
                "generation_seeds": [seed * 1000 + r for r in range(4)],
                "action_pool": config["action_pool"]["systems"], "execution_group": group,
                "output_dir": "results/formal_phase4_v1/" + group, "config": runconfig,
                "fallback_allowed": False, "selective_restart_allowed": False,
                "oneshot_complete_sequence_before_feedback": method == "oneshot",
                "model_manifest_sha256": sha(FREEZE / "models.json"),
                "reference_manifest_sha256": sha(FREEZE / "references.json"),
                "prompt_manifest_sha256": sha(FREEZE / "prompts.json")})
    save(FREEZE / "authorization-template.json", {
        "approved": False, "approved_by": "", "protocol_version": "phase4-v1",
        "benchmark_sha256": sha(FREEZE / "benchmark.json"), "seeds": [101],
        "methods": list(methods), "stages": ["search", "mattersim"],
        "pair_api_limit_usd": 1.30, "oneshot_api_limit_usd": 0.10,
        "instructions": "Copy OUTSIDE freeze and obtain explicit owner approval. Values are suggested resource ceilings, not authorization."})
    save(FREEZE / "resource-estimates.json", {
        "per_method_seed": {"generation_slots": 64, "evaluation_slots": 16,
                            "candidate_model_relaxations_max": 32, "candidate_EOS_max": 32, "EOS_volume_optimizations_max": 224},
        "seed101_block": {"methods": 6, "generation_slots_logical": 384, "evaluation_slots_logical": 96,
                          "main_controlled_generation_slots": 320, "main_controlled_evaluation_slots": 80,
                          "candidate_model_relaxations_provisioned_max": 192, "candidate_EOS_provisioned_max": 192,
                          "EOS_volume_optimizations_provisioned_max": 1344,
                          "independent_mattersim_relaxations_max": 96, "independent_mattersim_EOS_max": 96,
                          "independent_mattersim_volume_optimizations_max": 672,
                          "expected_required_GPT_decisions": 8, "maximum_actual_GPT_dispatches": 15,
                          "conservative_16_dispatch_API_reservation_usd": 1.3989888,
                          "pilot_extrapolated_API_estimate_usd": [0.03, 0.10],
                          "actual_invoice_usd": None,
                          "serial_wall_planning_hours": [0.75, 2.0], "recommended_allocated_GPU_hours": 2,
                          "GPU": "one RTX5090 ~32GiB; second available but no new parallelism required",
                          "disk_headroom_recommended_GB": 10, "host_RAM_headroom_recommended_GB": 16},
        "all30": {"generation_slots_logical": 1920, "evaluation_slots_logical": 480,
                  "candidate_model_relaxations_max": 960, "candidate_EOS_max": 960,
                  "EOS_volume_optimizations_max": 6720, "GPT_decisions": 40, "GPT_dispatches_max": 75,
                  "conservative_API_reservation_usd": 6.994944, "allocated_GPU_hours_recommended": 10,
                  "disk_headroom_recommended_GB": 50},
        "cache_note": "Conservative provisioning ignores shared initial physical work: at most 368 distinct generated candidates per seed before further identical-pair reuse. Logical charges remain 384.",
        "basis": {"EXP006B_shared_generation_wall_s": 373.879, "EXP006B_SPE_wall_s": 2.115,
                  "EXP006B_32_equilibria_wall_s": 21.165, "EXP006B_32_EOS_wall_s": 41.785,
                  "EXP006B_7_API_wall_s": 67.099, "Direct_16_generation_wall_s": 142.253,
                  "GPU_kernel_seconds": None},
        "limitations": "Planning estimates, not runtime/accuracy guarantees; new seeds/systems may reach 300-step caps. No new reference work. GPU allocation hours are not measured kernel hours; API estimate is not invoice."})
    # Seed exposure audit: list exact JSON seed fields in historical experiment records,
    # not coincidental '101' in scientific energies or reference IDs.
    exposure = []
    def walk(value, field=""):
        if isinstance(value, dict):
            for k, v in value.items():
                if k in ("seed", "generation_seed", "policy_seed") and isinstance(v, int):
                    yield k, v
                elif isinstance(v, (dict, list)):
                    yield from walk(v, k)
        elif isinstance(value, list):
            for v in value:
                yield from walk(v, field)
    for base in ["results", "configs"]:
        for p in sorted((ROOT / base).rglob("*.json")):
            if "reference_energy_cache" in str(p) or p.stat().st_size > 3000000:
                continue
            try:
                for key, value in walk(load(p)):
                    if value in config["seeds"] or value in {s * 1000 + r for s in config["seeds"] for r in range(4)}:
                        exposure.append({"path": str(p.relative_to(ROOT)), "field": key, "value": value})
            except (ValueError, OSError):
                pass
    save(FREEZE / "seed-exposure-audit.json", {
        "scope": "available local results/configs JSON exact seed/generation_seed/policy_seed fields; files >3MB and reference-energy caches skipped",
        "matches": exposure, "external_or_deleted_history_available": False,
        "claim": "No local experiment seed-field matches" if not exposure else "Review matches before launch"})
    assert not exposure, "prior formal seed exposure needs review"
    print("Built 30 planned manifests; no paid requests, generation, relaxation, or EOS.")


def seal():
    if (FREEZE / "seal.json").exists():
        raise SystemExit("Already sealed; do not mutate protocol.")
    source = []
    for folder in ["src", "scripts", "tests", "configs", "docs"]:
        for p in sorted((ROOT / folder).rglob("*")):
            if p.is_file() and p.suffix in (".py", ".json", ".md", ".toml", ".txt", ".sh", ".yaml", ".yml"):
                source.append(row(p))
    source.extend(row(ROOT / name) for name in ["pyproject.toml", "README.md"])
    save(FREEZE / "source-manifest.json", {
        "git": load(FREEZE / "evidence.json")["git"], "files": source,
        "dirty_tree_is_intentional": True, "identity": "content hashes, not HEAD alone; no commit/push"})
    before = load(FREEZE / "preservation-before.json")
    changed = [p for p, h in before.items() if not (ROOT / p).is_file() or sha(ROOT / p) != h]
    assert not changed, changed
    save(FREEZE / "preservation-audit.json", {
        "existing_files_checked": len(before), "changed_or_missing": changed,
        "historical_experiments_and_frozen_GPT_V2_unchanged": True})
    validate(require_seal=False)
    index = {str(p.relative_to(ROOT)): sha(p) for p in sorted(FREEZE.rglob("*"))
             if p.is_file() and p.name not in ("seal.json", "artifact-index.json")}
    save(FREEZE / "artifact-index.json", index)
    save(FREEZE / "seal.json", {
        "version": "phase4-v1", "scientific_configuration_frozen": True, "execution_authorized": False,
        "artifact_index_sha256": sha(FREEZE / "artifact-index.json"),
        "benchmark_sha256": sha(FREEZE / "benchmark.json"),
        "source_manifest_sha256": sha(FREEZE / "source-manifest.json"),
        "immutability": "Any genuine implementation correction requires a new version and an explicit affected-experiments record."})
    validate()
    print(json.dumps(load(FREEZE / "seal.json"), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["build", "seal"])
    args = p.parse_args()
    if args.stage == "build":
        build()
    else:
        seal()
