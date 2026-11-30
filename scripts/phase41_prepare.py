"""Offline v1.1 build/replay/seal. No client, calculator, training, or experiment."""
import argparse
import ast
from copy import deepcopy
import difflib
import inspect
import json
from pathlib import Path
import shutil
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import phase4_execute as parent
from materials_agent.search.journal import digest
from materials_agent.search import grounded_planner as old
from materials_agent.search import grounded_planner_v11 as new
from materials_agent.search.semantic_polarity_v11 import audit_prose

OUT = ROOT / "benchmark/phase4-v1.1"
OLD = ROOT / "benchmark/phase4-v1"
SEED101 = ROOT / "results/formal_phase4_v1/seed101"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def file_record(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": parent.sha(path)}


def validator_diff(oldpath, newpath):
    helper = ROOT/"src/materials_agent/search/semantic_polarity_v11.py"
    return "".join(difflib.unified_diff(
        oldpath.read_text().splitlines(True), newpath.read_text().splitlines(True),
        fromfile=str(oldpath.relative_to(ROOT)), tofile=str(newpath.relative_to(ROOT)))) + \
        "".join(difflib.unified_diff([], helper.read_text().splitlines(True),
                                    fromfile="/dev/null", tofile=str(helper.relative_to(ROOT))))


def replay():
    records, skipped = [], []
    for path in sorted((ROOT / "results").rglob("api_requests.jsonl")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            try:
                r = json.loads(line)
                if r.get("prompt_version") != old.PROMPT_VERSION or not r.get("raw_output_text"):
                    continue
                payload = json.loads(r["request"]["input"])
                decision = json.loads(r["raw_output_text"])
                if not isinstance(payload.get("evidence_catalog"), dict):
                    continue
                original = old.validate_grounded(decision, payload)
                revised = new.validate_grounded(decision, payload)
                records.append({
                    "source": file_record(path), "line": number, "decision_key": r.get("decision_key"),
                    "attempt": r.get("attempt"), "response_id": r.get("response_id"),
                    "original_recorded_outcome": r.get("outcome"),
                    "original_recorded_issues": r.get("grounding_issues"),
                    "v1_recomputed_issues": original, "v11_recomputed_issues": revised,
                    "v1_record_reproduced": original == r.get("grounding_issues"),
                    "v11_validator_accepted": not revised,
                    "semantic_whole_response_certified": False,
                    "polarity_trace": audit_prose(decision, payload),
                    "historical_scientific_status_changed": False})
            except (KeyError, ValueError, TypeError) as exc:
                skipped.append({"path": str(path.relative_to(ROOT)), "line": number,
                                "reason": type(exc).__name__, "not_counted_as_acceptance": True})
    targets = [r for r in records if "formal_phase4_v1/seed101/" in r["source"]["path"]
               and r["decision_key"] == "scalar_2"]
    assert len(targets) == 2
    assert all(r["v1_recomputed_issues"] == ["unsupported_or_forbidden_oracle_assertion"]
               and not r["v11_recomputed_issues"] for r in targets)
    save(OUT / "offline-replay.json", {
        "diagnostic_only": True, "API_calls": 0, "physical_calculations": 0,
        "scope": "all locally preserved grounded-v3.1 raw-output records with a compatible request payload; One-Shot sequence schema is not a grounded-prose response",
        "replayed": len(records), "skipped_with_diagnostics": skipped,
        "v1_accepted": sum(not r["v1_recomputed_issues"] for r in records),
        "v11_accepted": sum(r["v11_validator_accepted"] for r in records),
        "changed_validation_outcomes": sum(bool(r["v1_recomputed_issues"]) != bool(r["v11_recomputed_issues"]) for r in records),
        "records": records, "seed101_stays_ABORTED": True})


HEADER = '''"""Versioned v1.1 launcher. Default: offline validation; no execution approved."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from time import perf_counter
from phase4_execute import ROOT, load, sha, DurableClient, RequestStopped
import phase4_execute as parent
FREEZE = ROOT / "benchmark/phase4-v1.1"


def validate(require_seal=True):
    if sys.flags.optimize:
        raise RuntimeError("Do not disable validation assertions.")
    parent.validate()
    for path in FREEZE.rglob("*.json"):
        load(path)
    if require_seal:
        seal = load(FREEZE / "seal.json")
        assert sha(FREEZE / "artifact-index.json") == seal["artifact_index_sha256"]
        for name, fingerprint in load(FREEZE / "artifact-index.json").items():
            assert sha(ROOT / name) == fingerprint, name
    c = load(FREEZE / "benchmark.json")
    old = load(ROOT / "benchmark/phase4-v1/benchmark.json")
    assert c["version"] == "phase4-v1.1" and c["seeds"] == [102,103,104,105,106]
    for key in ["physical", "api", "planner_config", "action_pool", "elemental_policy",
                "dense_reward", "reward_missing", "uniqueness", "reference_policy",
                "budget", "endpoints", "direct", "required_runtime_versions"]:
        assert c[key] == old[key], key
    from materials_agent.search import grounded_planner as v1, grounded_planner_v11 as v11
    assert v1.SYSTEM_PROMPT == v11.SYSTEM_PROMPT and v1.SCHEMA == v11.SCHEMA
    for filename in ["models.json","references.json","prompts.json","dependencies.json"]:
        assert sha(FREEZE / filename) == sha(ROOT / "benchmark/phase4-v1" / filename)
    for row in load(FREEZE / "validator.json")["files"]:
        assert sha(ROOT / row["path"]) == row["sha256"], row["path"]
    assert sha(ROOT / c["historical_seed101"]["status_overlay"]) == c["historical_seed101"]["status_overlay_sha256"]
    from importlib.metadata import version
    pinned = load(FREEZE / "dependencies.json")["installed_distributions"]
    for name in ["numpy","scipy"]:
        assert version(name) == pinned[name]
    if require_seal:
        for row in load(FREEZE / "source-manifest.json")["files"]:
            assert sha(ROOT / row["path"]) == row["sha256"], row["path"]
    manifests = [load(p) for p in sorted((FREEZE / "experiments").glob("*.json"))]
    methods = load(FREEZE / "methods.json")
    assert len(manifests) == 30
    assert {(m["seed"],m["method"]) for m in manifests} == {(s,k) for s in c["seeds"] for k in methods}
    for m in manifests:
        assert m["benchmark_sha256"] == sha(FREEZE / "benchmark.json")
        assert m["logical_budget"] == c["budget"] and m["status"] == "planned_not_authorized"
        assert m["config"]["physical"] == c["physical"]
        assert m["config"]["action_pool"] == c["action_pool"]["source"]
        assert m["config"]["rounds"] == 4 and m["config"]["generation_per_round"] == 16 and m["config"]["evaluation_per_round"] == 4
        assert m["generation_seeds"] == [m["seed"]*1000+r for r in range(4)]
        assert m["config"]["seed"] == m["generation_seeds"][0]
        assert m["output_dir"].startswith("results/formal_phase4_v11/")
        assert m["config"]["variants"] == (["scalar","diagnostic"] if m["method"] in ["scalar","diagnostic"] else [m["method"]])
        assert m["validator_manifest_sha256"] == sha(FREEZE / "validator.json")
        for key,filename in [("model_manifest_sha256","models.json"),("reference_manifest_sha256","references.json"),("prompt_manifest_sha256","prompts.json")]:
            assert m[key] == sha(FREEZE / filename)
        assert not m["fallback_allowed"] and not m["selective_restart_allowed"]
    for seed in c["seeds"]:
        pair = [m for m in manifests if m["seed"]==seed and m["method"] in ["scalar","diagnostic"]]
        assert pair[0]["config"] == pair[1]["config"] and pair[0]["output_dir"] == pair[1]["output_dir"]
    assert load(FREEZE / "authorization-template.json")["approved"] is False
    print("PASS v1.1: 30 manifests; unchanged scientific settings; no API or physics.")
    return c, manifests


'''
FOOTER = '''

def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["validate","search","mattersim"], nargs="?", default="validate")
    p.add_argument("--seeds", type=int, nargs="+", default=[102])
    p.add_argument("--authorization-json", type=Path)
    a = p.parse_args()
    c, manifests = validate()
    if a.stage == "validate":
        return
    if not a.authorization_json:
        p.error("New explicit v1.1 owner approval required; no execution is currently authorized.")
    auth = load(a.authorization_json)
    assert auth["approved"] is True and auth["approved_by"].strip()
    assert auth["protocol_version"] == c["version"] and auth["benchmark_sha256"] == sha(FREEZE/"benchmark.json")
    assert set(a.seeds) <= set(auth["seeds"]) <= set(c["seeds"]) and 101 not in auth["seeds"]
    assert a.stage in auth["stages"] and set(auth["methods"]) == set(load(FREEZE/"methods.json"))
    assert auth["pair_api_limit_usd"] > 0 and auth["oneshot_api_limit_usd"] > 0
    from materials_agent.search.journal import Journal
    for seed in a.seeds:
        with Journal(ROOT / f"results/formal_phase4_v11/seed{seed}").lock():
            for method in ["random","linucb","oneshot","scalar","direct"]:
                m = next(m for m in manifests if m["seed"]==seed and m["method"]==method)
                run_group(m, a.stage, auth)  # stop on any error; no replacement/restart


if __name__ == "__main__":
    main()
'''


def build():
    assert not (OUT / "benchmark.json").exists(), "Do not regenerate an existing build/freeze."
    parent.validate()
    assert new.SYSTEM_PROMPT == old.SYSTEM_PROMPT and new.SCHEMA == old.SCHEMA
    assert ast.dump(ast.parse(textwrap.dedent(inspect.getsource(new.GroundedPlanner.select_system)))) == \
           ast.dump(ast.parse(textwrap.dedent(inspect.getsource(old.GroundedPlanner.select_system))))
    oldpath = ROOT / "src/materials_agent/search/grounded_planner.py"
    newpath = ROOT / "src/materials_agent/search/grounded_planner_v11.py"
    (OUT / "validator.diff").write_text(validator_diff(oldpath, newpath))
    save(OUT / "validator.json", {
        "version": "scientific-polarity-1.1", "entrypoint": "materials_agent.search.grounded_planner_v11.validate_grounded",
        "files": [file_record(newpath), file_record(ROOT / "src/materials_agent/search/semantic_polarity_v11.py")],
        "parent_validator": file_record(oldpath), "diff": file_record(OUT / "validator.diff"),
        "prompts_schema_and_planning_method_unchanged": True,
        "ambiguity": "blocking review issue; no runtime human substitution",
        "limitations": "bounded English lexical/scope guard, not a general NLP semantic verifier; separate factual/causal claim audit remains required"})
    for filename in ["models.json", "references.json", "prompts.json", "dependencies.json", "methods.json"]:
        shutil.copyfile(OLD / filename, OUT / filename)
    aborted = {
        "status": "ABORTED", "seed": 101, "original_protocol": "phase4-v1",
        "cause": "validator false-positive rejection", "GPT_API": "responses successfully returned",
        "search_completion": "partial", "MatterSim_evaluation": "not started",
        "primary_endpoint": None, "restart_allowed": False,
        "partial_CHGNet_results_are_completed_comparisons": False,
        "scope": "entire six-method seed101 block; original per-method statuses/data remain immutable",
        "original_completion_manifest": file_record(SEED101 / "completion-manifest.json"),
        "original_failure_evidence": file_record(SEED101 / "failure-diagnosis.json"),
        "metadata_overlay_only": True}
    overlay = SEED101 / "ABORTED-status-phase41.json"
    assert not overlay.exists()
    save(overlay, aborted)
    save(OUT / "seed101-status.json", aborted)
    replay()
    c = deepcopy(parent.load(OLD / "benchmark.json"))
    c.update(version="phase4-v1.1", status="prepared_awaiting_explicit_approval",
             seeds=[102,103,104,105,106], parent_protocol="phase4-v1",
             validator={"manifest": "benchmark/phase4-v1.1/validator.json",
                        "manifest_sha256": parent.sha(OUT / "validator.json")},
             historical_seed101={"status": "ABORTED", "primary_endpoint": None,
                                 "status_overlay": str(overlay.relative_to(ROOT)),
                                 "status_overlay_sha256": parent.sha(overlay)},
             cohort_amendment={"excluded_aborted_seed": 101, "unchanged_seed_values": [102,103,104,105],
                               "additional_predeclared_seed": 106, "seed106_executed": False,
                               "approval_scope": "preparation only; no new execution approval",
                               "not_selective_method_exclusion": "all seed101 methods excluded from the new cohort; all historical accounting retained"})
    c["methods"] = "benchmark/phase4-v1.1/methods.json"
    c["paths"]["energy_cache"] = "results/formal_phase4_v11/energy_cache"
    c["manifests"] = {k: str((OUT / Path(v).name).relative_to(ROOT)) for k,v in c["manifests"].items()}
    c["analysis_plan"] = {
        **c["analysis_plan"], "cohort": [102,103,104,105,106],
        "confidence_interval": "exploratory 95% paired-mean Student t interval; exact-enumerated paired bootstrap percentile sensitivity; no calibrated-coverage claim at n=5",
        "effect_sizes": "raw paired mean difference and dz=mean(diff)/sample_sd(diff); null if insufficient/zero-variance data",
        "interval_undefined_handling": "null at n<2 or zero observed variance; do not invent precision",
        "reporting": ["per-seed raw endpoints and curves", "mean/sample SD", "paired differences",
                      "raw/standardized effect sizes", "uncertainty intervals with assumptions",
                      "all planned missing/incomplete pairs", "Direct separate"],
        "implementation": "scripts/phase41_statistics.py", "promise_of_significance": False}
    save(OUT / "benchmark.json", c)
    for seed in c["seeds"]:
        for method in parent.load(OUT / "methods.json"):
            source = parent.load(OLD / f"experiments/{method}-seed102.json")
            pair = method in ("scalar","diagnostic")
            group = f"seed{seed}/" + ("paired" if pair else method)
            source.update(protocol_version=c["version"], seed=seed,
                          benchmark_sha256=parent.sha(OUT / "benchmark.json"),
                          generation_seeds=[seed*1000+r for r in range(4)],
                          execution_group=group, output_dir="results/formal_phase4_v11/"+group,
                          validator_manifest_sha256=parent.sha(OUT / "validator.json"))
            source["config"].update(seed=seed*1000, experiment_id="phase4-v1.1-"+group.replace("/","-"))
            save(OUT / f"experiments/{method}-seed{seed}.json", source)
    save(OUT / "authorization-template.json", {
        "approved": False, "approved_by": "", "protocol_version": c["version"],
        "benchmark_sha256": parent.sha(OUT / "benchmark.json"), "seeds": [102],
        "methods": list(parent.load(OUT/"methods.json")), "stages": ["search","mattersim"],
        "pair_api_limit_usd": 1.3, "oneshot_api_limit_usd": .1,
        "instructions": "Future explicit approval required; seed101 approval does not carry forward."})
    run_source = inspect.getsource(parent.run_group).replace(
        "from materials_agent.search.api_reliability import NoFallbackPlanner",
        "from materials_agent.search.grounded_planner_v11 import NoFallbackPlanner")
    (ROOT / "scripts/phase41_execute.py").write_text(HEADER + run_source + FOOTER)
    save(OUT / "version-differences.json", {
        "parent": "phase4-v1", "new": "phase4-v1.1",
        "changed": ["versioned clause-polarity validator and explicit abstention",
                    "cohort102-106; seed101 permanently ABORTED",
                    "fresh formal output/cache namespace; v1.1 approval required",
                    "prespecified descriptive effect-size/uncertainty reporting extensions"],
        "unchanged": ["all physical scientific configurations", "GPT prompt text and schema",
                      "entire GroundedPlanner.select_system implementation", "model checkpoints",
                      "reference sets and hull energies", "failure/no-fallback/uncertain-dispatch boundary"],
        "prospective_only": True, "offline_replay_changes_scientific_outcomes": False})
    print("Built v1.1, 30 unexecuted manifests; all API/physical experiment counts remain zero.")


def seal():
    assert not (OUT / "seal.json").exists()
    files = []
    for folder in ["src","scripts","tests","configs","docs"]:
        for path in sorted((ROOT/folder).rglob("*")):
            if path.is_file() and path.suffix in (".py",".json",".md",".toml",".txt",".sh",".yaml",".yml"):
                files.append(file_record(path))
    files.extend(file_record(ROOT / name) for name in ["pyproject.toml","README.md"])
    save(OUT / "source-manifest.json", {"files": files, "parent_source_manifest": file_record(OLD/"source-manifest.json"),
                                      "no_commits_or_pushes": True})
    changed = [name for name, h in parent.load(OUT/"preservation-before.json").items()
               if not (ROOT/name).is_file() or parent.sha(ROOT/name) != h]
    assert not changed, changed
    save(OUT / "preservation-after.json", {"existing_files_checked": len(parent.load(OUT/"preservation-before.json")),
                                          "changed_or_missing": changed, "Seed101_and_v1_originals_unchanged": True})
    sys.path.insert(0, str(ROOT / "scripts"))
    import phase41_execute
    phase41_execute.validate(require_seal=False)
    index = {str(p.relative_to(ROOT)): parent.sha(p) for p in sorted(OUT.rglob("*"))
             if p.is_file() and p.name not in ("seal.json","artifact-index.json")}
    save(OUT/"artifact-index.json", index)
    save(OUT/"seal.json", {
        "version": "phase4-v1.1", "status": "prepared_awaiting_explicit_approval", "execution_authorized": False,
        "artifact_index_sha256": parent.sha(OUT/"artifact-index.json"),
        "benchmark_sha256": parent.sha(OUT/"benchmark.json"),
        "source_manifest_sha256": parent.sha(OUT/"source-manifest.json"),
        "validator_manifest_sha256": parent.sha(OUT/"validator.json"),
        "parent_seal": file_record(OLD/"seal.json")})
    phase41_execute.validate()
    print(json.dumps(parent.load(OUT/"seal.json"), indent=2))


def refresh_unsealed_validator():
    """Update only an UNSEALED preparation draft after local regression review."""
    assert not (OUT/"seal.json").exists(), "Never change a sealed protocol."
    for name in ["offline-replay.json", "cpu-regression.log"]:
        source = OUT/name
        destination = OUT/(source.stem+"-draft1"+source.suffix)
        if source.exists() and not destination.exists():
            shutil.copyfile(source, destination)
    oldpath = ROOT/"src/materials_agent/search/grounded_planner.py"
    newpath = ROOT/"src/materials_agent/search/grounded_planner_v11.py"
    (OUT/"validator.diff").write_text(validator_diff(oldpath, newpath))
    validator = parent.load(OUT/"validator.json")
    validator["files"] = [file_record(newpath), file_record(ROOT/"src/materials_agent/search/semantic_polarity_v11.py")]
    validator["diff"] = file_record(OUT/"validator.diff")
    save(OUT/"validator.json", validator)
    c = parent.load(OUT/"benchmark.json")
    c["validator"]["manifest_sha256"] = parent.sha(OUT/"validator.json")
    save(OUT/"benchmark.json", c)
    for p in (OUT/"experiments").glob("*.json"):
        m = parent.load(p)
        m.update(benchmark_sha256=parent.sha(OUT/"benchmark.json"),
                 validator_manifest_sha256=parent.sha(OUT/"validator.json"))
        save(p,m)
    auth = parent.load(OUT/"authorization-template.json")
    auth["benchmark_sha256"] = parent.sha(OUT/"benchmark.json")
    save(OUT/"authorization-template.json",auth)
    replay()
    print("Unsealed validator draft refreshed; all original files and earlier draft replay retained.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build","refresh-unsealed","seal"])
    stage = parser.parse_args().stage
    if stage == "build":
        build()
    elif stage == "refresh-unsealed":
        refresh_unsealed_validator()
    else:
        seal()
