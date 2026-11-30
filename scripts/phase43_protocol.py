"""Build and verify the immutable formal Phase 4 v2 release."""
import argparse
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
import sys

from materials_agent.search.journal import save
from phase4_execute import ROOT, load, sha
from phase42_prepare import OUT as PROPOSAL, PARENT, SEEDS, SOURCES, generated
from materials_agent.search.isolated_v2 import METHODS, PAIR

FREEZE = PROPOSAL / "frozen"
LIMITS = {
    "wall_seconds_per_seed": 7200,
    "process_tree_rss_bytes": 16_000_000_000,
    "seed_filesystem_delta_bytes": 10_000_000_000,
    "minimum_host_available_ram_bytes": 18_000_000_000,
    "disk_free_margin_bytes": 5_000_000_000,
    "gpu_index": 0,
    "gpu_min_total_mib": 24000,
    "gpu_max_initial_used_mib": 512,
    "watchdog_seconds": 30,
    "startup_seconds": 180,
    "stop_seconds": 10,
    "api_limit_usd": {"shared": .5, "oneshot": .5, "scalar": 1.5, "diagnostic": 1.5},
    "max_worker_recovery_attempts": 1,
}
EXTRA_SOURCE = [
    "scripts/phase43_protocol.py", "scripts/phase43_execute.py", "scripts/phase43_analyze.py",
    "scripts/phase4_execute.py", "scripts/phase41_execute.py", "scripts/phase4_analyze.py",
    "scripts/phase41_statistics.py", "tests/test_phase43_formal.py", "tests/test_phase43_analysis.py",
]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def call_caps(rounds, attempts):
    return {"shared": attempts, "oneshot": attempts,
            "scalar": (rounds - 1) * attempts, "diagnostic": (rounds - 1) * attempts}


def proposal_files():
    return {f"benchmark/phase4-v2/{p}": v for p, v in load(PROPOSAL / "artifact-index.json").items()} | {
        "benchmark/phase4-v2/artifact-index.json": sha(PROPOSAL / "artifact-index.json")}


def release():
    values = generated()
    c = values["benchmark.json"]
    prefix = str(FREEZE.relative_to(ROOT))
    c.update(freeze_date="2026-11-30", status="frozen_execution_requires_explicit_single_seed_approval",
             validator=f"{prefix}/validator.json", methods=f"{prefix}/methods.json")
    c["cohort_amendment"] = {
        "prospective_seeds": SEEDS,
        "historical_seeds_not_reused": [101, 102],
        "selection": "Already proposed in Phase 4.2, consecutive 103–107; no observed formal outcomes or replacement.",
        "sample_size_justification": ("Five matched blocks give five seed-level replicates at a fixed budget of "
                                      "30 trajectories. Chosen for feasibility and exploratory paired estimation, "
                                      "not powered confirmation. Even with all five complete pairs, the minimum "
                                      "two-sided exact sign-flip p-value is 0.0625; attrition reduces resolution."),
    }
    c["analysis_plan"]["implementation"] = "scripts/phase43_analyze.py"
    c["analysis_plan"]["release_admission"] = ("Formal endpoints require a successful seed supervisor exit, "
                                              "independent search verification and a MatterSim artifact receipt. "
                                              "Global-stop records remain descriptive partial evidence; not an admitted formal endpoint.")
    c["execution_protocol"].update(
        launch_path="scripts/phase43_execute.py", seed_approval="one seed, full six-method block only, in cohort order",
        limits=LIMITS, api_dispatch_caps=call_caps(c["budget"]["rounds"], c["planner_config"]["max_attempts"]))
    c["manifests"] = {key: f"{prefix}/{file}" for key, file in {
        "dependencies": "dependencies.json", "models": "models.json", "prompts": "prompts.json",
        "references": "references.json", "source": "source-manifest.json", "validator": "validator.json",
    }.items()}
    values["authorization-template.json"] = {
        "approved": False, "approved_by": None, "protocol_version": "phase4-v2", "seed": SEEDS[0],
        "stages": ["search", "mattersim"], "methods": list(METHODS),
        "seal_sha256": None, "limits_sha256": None,
    }
    values["validator.json"]["implementation"] = {p: sha(ROOT / p) for p in SOURCES if p.endswith(
        ("/evidence_v2.py", "/legacy_evidence_audit.py", "/correction_v2.py", "/dispatch_v2.py"))}
    previous_audit = ROOT / "results/phase42_replay/historical-audit.json"
    values["validator-audit.json"] = {
        "prior_audit": str(previous_audit.relative_to(ROOT)), "prior_audit_sha256": sha(previous_audit),
        "counts": load(previous_audit)["counts"], "historical_regression": "tests/test_phase42_historical.py",
        "manual_limits": ["Clause-level targeted audit, not a corpus-wide error rate.",
                          "Older incompatible entries were inventoried but cannot be adjudicated from missing/superseded inputs.",
                          "Legacy language triage can abstain or miss unseen phrasings; not an admission path.",
                          "Valid references prove scope and record fidelity, not that evidence is representative, "
                          "causal, sufficient for efficacy or experimentally confirmed."],
    }
    values["source-manifest.json"] = {
        "files": [{"path": p, "sha256": sha(ROOT / p)} for p in sorted(set(
            [*SOURCES, *EXTRA_SOURCE, *(r["path"] for r in load(PARENT / "source-manifest.json")["files"])]))],
        "prior_proposal": proposal_files(),
        "parent_seal_sha256": sha(PARENT / "seal.json"),
    }
    for name in ("models.json", "references.json", "dependencies.json"):
        values[name] = load(PARENT / name)
    # Independent artifacts keep protocol estimates separate from measured outcomes.
    values["resources.json"] = {
        "limits_per_seed": LIMITS, "api_dispatch_caps_per_seed": c["execution_protocol"]["api_dispatch_caps"],
        "generation_slots_per_seed": 384, "chgnet_evaluation_slots_per_seed": 96,
        "mattersim_evaluation_slots_per_seed_max": 96,
        "eos_volume_points_per_candidate": c["physical"]["eos"]["n_points"],
        "one_gpu_sequential_workers": True,
        "wall_seconds_estimate_per_seed": [3200, 5000],
        "basis": ("24 conditioned/direct generation batches at approximately 94–114 seconds for the "
                  "two development samples, plus CHGNet/MatterSim screening, relaxation, EOS and API; "
                  "not a wall-time or convergence guarantee."),
        "estimated_api_usd_per_seed": [0.03, 0.8],
        "api_estimate_note": ("Eight successful first-attempt decisions at variable prompt sizes, up to 40 calls "
                              "with correction. Four USD is the committed-cost ceiling, not an invoice."),
        "full_cohort_hard_caps": {"wall_hours": 10, "api_usd": 20, "filesystem_bytes": 50_000_000_000,
                                 "generation_slots": 1920, "chgnet_slots": 480, "mattersim_slots": 480},
    }
    return values


def freeze():
    from phase41_execute import validate as validate_parent
    validate_parent()
    for name, expected in proposal_files().items():
        require(sha(ROOT / name) == expected, f"Phase 4.2 proposal drift: {name}")
    values = release()
    FREEZE.mkdir()  # Never replace an existing release or the preparation proposal.
    for name, data in values.items():
        if not name.startswith("experiments/"):
            save(FREEZE / name, data)
    for name, data in values.items():
        if name.startswith("experiments/"):
            for key, filename in {
                "benchmark": "benchmark.json", "model_manifest": "models.json", "reference_manifest": "references.json",
                "prompt_manifest": "prompts.json", "validator_manifest": "validator.json",
                "source_manifest": "source-manifest.json", "dependency_manifest": "dependencies.json",
                "resource_manifest": "resources.json", "method_manifest": "methods.json",
            }.items():
                data[f"{key}_sha256"] = sha(FREEZE / filename)
            save(FREEZE / name, data)
    save(FREEZE / "artifact-index.json", {name: sha(FREEZE / name) for name in values})
    save(FREEZE / "seal.json", {"protocol_version": "phase4-v2", "execution_authorized": False,
                                "artifact_index_sha256": sha(FREEZE / "artifact-index.json"),
                                "benchmark_sha256": sha(FREEZE / "benchmark.json"),
                                "parent_seal_sha256": sha(PARENT / "seal.json")})
    return verify()


MANIFEST_HASHES = {
    "benchmark": "benchmark.json", "model_manifest": "models.json", "reference_manifest": "references.json",
    "prompt_manifest": "prompts.json", "validator_manifest": "validator.json",
    "source_manifest": "source-manifest.json", "dependency_manifest": "dependencies.json",
    "resource_manifest": "resources.json", "method_manifest": "methods.json",
}


def verify():
    require(not sys.flags.optimize, "Python optimizations can disable inherited scientific checks")
    seal = load(FREEZE / "seal.json")
    require(seal["execution_authorized"] is False and seal["protocol_version"] == "phase4-v2"
            and seal["parent_seal_sha256"] == sha(PARENT / "seal.json")
            and seal["artifact_index_sha256"] == sha(FREEZE / "artifact-index.json"), "release seal mismatch")
    index = load(FREEZE / "artifact-index.json")
    require(set(index) == {str(p.relative_to(FREEZE)) for p in FREEZE.rglob("*.json")
                           if p.name not in ("artifact-index.json", "seal.json")}, "release index coverage mismatch")
    for name, expected in index.items():
        require(sha(FREEZE / name) == expected, f"release artifact changed: {name}")
    require(seal["benchmark_sha256"] == index["benchmark.json"], "benchmark seal mismatch")
    src = load(FREEZE / "source-manifest.json")
    for row in src["files"]:
        require(sha(ROOT / row["path"]) == row["sha256"], f"source drift: {row['path']}")
    for path, expected in src["prior_proposal"].items():
        require(sha(ROOT / path) == expected, f"preparation proposal drift: {path}")
    audit = load(FREEZE / "validator-audit.json")
    require(sha(ROOT / audit["prior_audit"]) == audit["prior_audit_sha256"], "historical audit artifact changed")
    from phase41_execute import validate as validate_parent
    with redirect_stdout(sys.stderr):
        validate_parent()  # model, references, pinned sources and established runtime checks
    for name in ("models.json", "references.json", "dependencies.json"):
        require(load(FREEZE / name) == load(PARENT / name), f"inherited manifest drift: {name}")
    dependencies = load(FREEZE / "dependencies.json")
    for name in ("openai", "httpx", "psutil", "pymatgen", "ase", "torch", "numpy", "scipy"):
        require(version(name) == dependencies["installed_distributions"][name], f"runtime dependency changed: {name}")
    c = load(FREEZE / "benchmark.json")
    parent = load(PARENT / "benchmark.json")
    for key in ("physical", "budget", "action_pool", "elemental_policy", "dense_reward", "reward_missing",
                "direct", "reference_policy", "metrics", "endpoints", "uniqueness", "required_runtime_versions"):
        require(c[key] == parent[key], f"scientific setting changed: {key}")
    require({k: v for k, v in c["paths"].items() if k != "energy_cache"}
            == {k: v for k, v in parent["paths"].items() if k != "energy_cache"}, "model/reference paths changed")
    require(c["seeds"] == SEEDS and not {101, 102}.intersection(c["seeds"]), "cohort changed")
    require(c["execution_protocol"]["limits"] == LIMITS and c["execution_protocol"]["api_dispatch_caps"] ==
            call_caps(c["budget"]["rounds"], c["planner_config"]["max_attempts"]), "execution limits changed")
    require(sha(ROOT / c["action_pool"]["source"]) == c["action_pool"]["sha256"], "action pool drift")
    manifests = {}
    for seed in SEEDS:
        manifests[seed] = {}
        for method in METHODS:
            name = f"experiments/{method}-seed{seed}.json"
            m = load(FREEZE / name)
            config = m["config"]
            require(all(m[f"{key}_sha256"] == index[file] for key, file in MANIFEST_HASHES.items()), name)
            require(m["seed"] == seed and m["method"] == method and m["execution_group"] == method
                    and m["protocol_version"] == "phase4-v2" and m["status"] == "planned_not_authorized"
                    and not m["fallback_allowed"] and not m["selective_restart_allowed"]
                    and m["logical_budget"] == c["budget"]
                    and m["output_dir"] == f"results/formal_phase4_v2/seed{seed}/{method}"
                    and m["shared_initial_dir"] == (f"results/formal_phase4_v2/seed{seed}/shared" if method in PAIR else None)
                    and config["variants"] == [method] and config["physical"] == c["physical"]
                    and config["action_pool"] == c["action_pool"]["source"]
                    and config["rounds"] == c["budget"]["rounds"]
                    and config["generation_per_round"] == c["budget"]["generation_per_round"]
                    and config["evaluation_per_round"] == c["budget"]["evaluation_per_round"]
                    and config["max_attempts_per_decision"] == c["planner_config"]["max_attempts"]
                    and config["seed"] == 1000 * seed
                    and m["generation_seeds"] == [1000 * seed + n for n in range(config["rounds"])], name)
            manifests[seed][method] = m
    require(len([p for p in index if p.startswith("experiments/")]) == 30, "manifest count mismatch")
    return c, manifests


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true", help="create the sealed release once; no experiment launch")
    args = p.parse_args()
    freeze() if args.freeze else verify()
    print("PASS: phase4-v2 frozen release, inherited scientific settings and 30 manifests.")
