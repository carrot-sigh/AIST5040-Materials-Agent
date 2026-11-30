"""Write or verify a preparation-only Phase 4 v2 benchmark proposal."""
import argparse
from copy import deepcopy
from pathlib import Path

from phase4_execute import ROOT, load, sha
from materials_agent.search.correction_v2 import MAX_ATTEMPTS, SYSTEM, ONESHOT_SYSTEM
from materials_agent.search.evidence_v2 import SCHEMA, REFERENCE_SCHEMA, Outcome
from materials_agent.search.isolated_v2 import METHODS, PAIR
from materials_agent.search.journal import save

PARENT = ROOT / "benchmark/phase4-v1.1"
OUT = ROOT / "benchmark/phase4-v2"
SEEDS = [103, 104, 105, 106, 107]  # proposed, not approved
REUSED = ("models.json", "references.json", "dependencies.json", "source-manifest.json")
SOURCES = [
    "scripts/phase42_" + p for p in ("execute.py", "submit.sh", "prepare.py", "replay.py", "api_dev.py",
                                     "supervision_test.py", "integration_audit.py")
] + [
    "src/materials_agent/search/" + p + ".py" for p in
    ("evidence_v2", "legacy_evidence_audit", "correction_v2", "dispatch_v2", "isolated_v2", "worker_v2")
] + ["results/phase51r_seed102_recovery/supervise.py"] + [
    f"tests/test_phase42_{part}.py" for part in ("evidence", "correction", "historical", "runner", "benchmark")
]


def generated():
    c = deepcopy(load(PARENT / "benchmark.json"))
    c.update(version="phase4-v2", parent_protocol="phase4-v1.1", seeds=SEEDS,
             freeze_date=None, status="proposal_not_authorized_not_frozen",
             paths={**c["paths"], "energy_cache": "{output_dir}/energy_cache"},
             validator="benchmark/phase4-v2/validator.json", methods="benchmark/phase4-v2/methods.json")
    c["cohort_amendment"] = {"proposed_unrun_cohort": SEEDS, "historical_seeds_not_reused": [101, 102],
                             "seed107": "new predeclared proposal; no replacement during execution"}
    c["historical_seed102"] = {"attempt01": "results/formal_phase4_v11/seed102",
                               "attempt02": "results/formal_phase4_v11/seed102-attempt02"}
    c["analysis_plan"]["cohort"] = SEEDS
    c["planner_config"]["max_attempts"] = MAX_ATTEMPTS
    c["api"].update(max_attempts_per_required_decision=MAX_ATTEMPTS,
                    application_retry="Only completed responses with REVIEW/REJECT trigger semantic correction (including One-Shot schema errors). No transport retries.",
                    failure="Affected decision ends; no fallback or retry of uncertain dispatch. Shared initial failure blocks both paired methods only.",
                    reliability_gate="Phase 4.2 bounded development API evidence; not authorization or a reliability guarantee.")
    c["matching_and_independence"]["cache"] = ("Per-method journal/cache/output directory; identical round seed rule; "
                                               "no cross-method physical reuse. Shared initial GPT decision only.")
    c["failure_policy"].update(
        required_decision_failure="Method-local validation_exhausted or transport failure; null incomplete primary endpoints, no fallback.",
        unhandled_physical_or_implementation_failure="Unexpected exceptions and shared infrastructure, integrity or resource violations trigger global safe-stop.",
        isolated_terminal_failures=["validation_exhausted", "uncertain or rejected API dispatch", "empty_generation_output", "worker_crash", "ambiguous_checkpoint"],
        recovery="One worker crash recovery under the same live supervisor; replay only durable checkpoints; never repeat an in-flight operation.",
    )
    c["execution_protocol"] = {"worker_key": ["method", "seed"],
                               "matterSim_gate": "All seed searches terminal, target completed and independently hash-sealed",
                               "status_dimensions": ["search_status", "seal_status", "evaluation_eligible",
                                                     "evaluation_status", "pair_status"],
                               "supervision": "systemd notify/watchdog, cgroup cleanup, no automatic service restart",
                               "formal_launch_approved": False}
    c["manifests"].update(new_source="benchmark/phase4-v2/source-manifest.json",
                          prompts="benchmark/phase4-v2/prompts.json",
                          validator=c["validator"])
    methods = load(PARENT / "methods.json")
    methods["oneshot"]["max_attempts_for_sequence"] = MAX_ATTEMPTS
    methods["oneshot"]["definition"] += " Semantic schema correction happens only before sequence commitment."
    methods["scalar"]["definition"] = "CHGNet aggregate evidence only; shared initial GPT decision, then independent."
    methods["diagnostic"]["definition"] = "Same policy as Scalar, plus scoped CHGNet candidate diagnostics."
    values = {
        "benchmark.json": c, "methods.json": methods,
        "prompts.json": {"scalar_and_diagnostic": SYSTEM, "oneshot": ONESHOT_SYSTEM},
        "validator.json": {"canonical_claim_schema": SCHEMA, "wire_decision_schema": REFERENCE_SCHEMA,
                           "outcomes": [o.value for o in Outcome],
                           "runtime_evidence_id": "Opaque strict enum; maps to source field, round, system and optional candidate.",
                           "diagnostics": ["error_code", "offending_span", "claimed_scope", "required_evidence", "suggested_fix_direction"],
                           "semantic_correction_only": True, "accept_only": "PASS", "max_attempts": MAX_ATTEMPTS,
                           "legacy_prose": "Read-only audit; never automatically admitted."},
        "authorization-template.json": {"approved": False, "protocol_version": "phase4-v2",
                                        "approved_by": None, "seeds": [], "stages": [],
                                        "method_api_limits_usd": None, "shared_initial_api_limit_usd": None},
        "source-manifest.json": {"files": [{"path": p, "sha256": sha(ROOT / p)} for p in SOURCES],
                                 "inherited": {p: sha(PARENT / p) for p in REUSED}},
    }
    for seed in SEEDS:
        for method in METHODS:
            old = deepcopy(load(PARENT / f"experiments/{method}-seed103.json"))
            root = f"results/formal_phase4_v2/seed{seed}/{method}"
            old.update(protocol_version="phase4-v2", seed=seed, output_dir=root, execution_group=method,
                       shared_initial_dir=f"results/formal_phase4_v2/seed{seed}/shared" if method in PAIR else None,
                       generation_seeds=[seed * 1000 + r for r in range(4)], status="planned_not_authorized")
            old["config"].update(variants=[method], seed=seed * 1000, experiment_id=f"phase4-v2-seed{seed}-{method}",
                                 max_attempts_per_decision=MAX_ATTEMPTS)
            values[f"experiments/{method}-seed{seed}.json"] = old
    return values


def bind(values, out):
    names = {"benchmark": out / "benchmark.json", "validator_manifest": out / "validator.json",
             "prompt_manifest": out / "prompts.json", "model_manifest": PARENT / "models.json",
             "reference_manifest": PARENT / "references.json"}
    for file, row in values.items():
        if file.startswith("experiments/"):
            row.update({f"{k}_sha256": sha(path) for k, path in names.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    from phase41_execute import validate
    validate()
    if a.write and OUT.exists():
        raise SystemExit("proposal already exists; do not overwrite it")
    if not a.write and not OUT.exists():
        raise SystemExit("proposal not found")
    values = generated()
    if a.write:
        OUT.mkdir()
        for filename, value in values.items():
            if not filename.startswith("experiments/"):
                save(OUT / filename, value)
    bind(values, OUT)
    if a.write:
        for filename, value in values.items():
            if filename.startswith("experiments/"):
                save(OUT / filename, value)
        save(OUT / "artifact-index.json", {p: sha(OUT / p) for p in values})
    if {p: sha(OUT / p) for p in values} != load(OUT / "artifact-index.json"):
        raise ValueError("proposal files changed")
    if any(load(OUT / path) != item for path, item in values.items()):
        raise ValueError("proposal differs from declared configuration")
    print("PASS: phase4-v2 proposal, 30 independent method/seed manifests; no execution authorized.")


if __name__ == "__main__":
    main()
