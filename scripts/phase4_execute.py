"""Frozen Phase 4 launch boundary. Default is offline validation, never execution."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "benchmark/phase4-v1"


def load(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def validate(require_seal=True):
    """No API client, calculator, GPU, or subprocess is constructed here."""
    if sys.flags.optimize:
        raise RuntimeError("Do not disable the frozen validation assertions with Python -O.")
    for path in FREEZE.rglob("*.json"):
        load(path)  # Strict JSON syntax, including every copied reference record.
    if require_seal:
        seal = load(FREEZE / "seal.json")
        assert sha(FREEZE / "artifact-index.json") == seal["artifact_index_sha256"], "freeze index changed"
        for name, fingerprint in load(FREEZE / "artifact-index.json").items():
            assert sha(ROOT / name) == fingerprint, f"freeze artifact changed: {name}"
    c = load(FREEZE / "benchmark.json")
    assert c["version"] == "phase4-v1" and c["status"] == "scientifically_frozen_execution_not_authorized"
    assert c["seeds"] == [101, 102, 103, 104, 105]
    assert c["action_pool"]["systems"] == ["B-C-Ti", "B-C-V", "B-N-Ti", "B-N-V"]
    assert c["budget"] == dict(rounds=4, generation_per_round=16, evaluation_per_round=4,
                               generation_slots=64, evaluation_slots=16)
    e = load(FREEZE / "elements.json")
    a, b = set(e["allowed_elements"]), set(e["forbidden_elements"])
    assert len(a) == 45 and len(b) == 73 and not a & b and len(a | b) == 118
    assert "Re" not in a and "Re" in b and {"B", "C", "N", "Ti", "V"} <= a
    assert c["api"]["sdk_retries"] == 0 and c["api"]["max_attempts_per_required_decision"] == 2
    assert c["api"]["model"] == "gpt-4.1-mini-2025-04-14"
    assert c["physical"]["element_config"] == "benchmark/phase4-v1/elements.json"
    assert c["physical"]["stability_threshold_ev_atom"] == 0.1
    assert c["physical"]["bulk_modulus_threshold_gpa"] == 200
    for manifest in ["models.json", "references.json", "source-manifest.json"]:
        for row in load(FREEZE / manifest)["files"]:
            assert sha(ROOT / row["path"]) == row["sha256"], f"{manifest}: {row['path']}"
    definitions = load(FREEZE / "methods.json")
    assert len(definitions) == 6
    assert sum(d["comparison"] == "main_controlled" for d in definitions.values()) == 5
    manifests = [load(p) for p in sorted((FREEZE / "experiments").glob("*.json"))]
    assert len(manifests) == 30
    assert {(m["seed"], m["method"]) for m in manifests} == {
        (s, method) for s in c["seeds"] for method in definitions}
    for m in manifests:
        assert m["benchmark_sha256"] == sha(FREEZE / "benchmark.json")
        assert m["model_manifest_sha256"] == sha(FREEZE / "models.json")
        assert m["reference_manifest_sha256"] == sha(FREEZE / "references.json")
        assert m["prompt_manifest_sha256"] == sha(FREEZE / "prompts.json")
        assert m["logical_budget"] == c["budget"] and m["status"] == "planned_not_authorized"
        assert m["generation_seeds"] == [m["seed"] * 1000 + r for r in range(4)]
        assert m["config"]["seed"] == m["generation_seeds"][0]
        assert m["config"]["physical"] == c["physical"]
        assert (m["config"]["rounds"], m["config"]["generation_per_round"],
                m["config"]["evaluation_per_round"]) == (4, 16, 4)
        assert m["config"]["action_pool"] == c["action_pool"]["source"]
        assert m["output_dir"].startswith("results/formal_phase4_v1/")
        assert not m["fallback_allowed"] and not m["selective_restart_allowed"]
        assert m["comparison"] == definitions[m["method"]]["comparison"]
        if m["method"] in ("scalar", "diagnostic"):
            assert m["config"]["variants"] == ["scalar", "diagnostic"]
        else:
            assert m["config"]["variants"] == [m["method"]]
    for seed in c["seeds"]:
        pair = [m for m in manifests if m["seed"] == seed and m["method"] in ("scalar", "diagnostic")]
        assert pair[0]["output_dir"] == pair[1]["output_dir"] and pair[0]["config"] == pair[1]["config"]
    # Package metadata only: importing a model is not necessary to validate versions.
    from importlib.metadata import version
    for name, expected in c["required_runtime_versions"].items():
        assert version(name) == expected, f"dependency drift: {name}"
    for name, fingerprint in load(FREEZE / "dependencies.json")["external_source_files"].items():
        assert sha(name) == fingerprint, f"external model source drift: {name}"
    assert load(FREEZE / "authorization-template.json")["approved"] is False
    print("PASS: frozen parameters, hashes, dependencies, and all 30 manifests; no API/physics.")
    return c, manifests


class RequestStopped(BaseException):
    """Deliberately bypass the legacy planner's catch-and-retry of Exception."""


class DurableClient:
    """One durable dispatch per call; transport exceptions NEVER reach retry loops."""
    def __init__(self, raw, ledger_path, limit_usd, snapshot, decision_limit):
        self.raw = raw
        self.path = Path(ledger_path)
        self.limit_usd = limit_usd
        self.snapshot = snapshot
        self.decision_limit = decision_limit
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **params):
        from materials_agent.search.journal import Journal, save, digest
        assert params["model"] == self.snapshot
        assert params["temperature"] == 0 and params["max_output_tokens"] == 2600
        assert params["text"]["format"]["type"] == "json_schema" and params["text"]["format"]["strict"]
        body_bytes = len(json.dumps(params, ensure_ascii=False).encode())
        if body_bytes > 200000:
            raise RequestStopped("bounded request exceeded; no dispatch")
        with Journal(self.path.parent / "api_lock").lock():
            data = load(self.path) if self.path.exists() else {"requests": [], "actual_invoice_usd": None}
            rows = data["requests"]
            if any(r["state"] == "dispatch_pending_or_indeterminate" for r in rows):
                raise RequestStopped("indeterminate dispatched request exists; never retry")
            # The pair has 7 decisions, One-Shot 1, at most 2 attempts each.
            if len(rows) >= self.decision_limit:
                raise RequestStopped("application request ceiling reached")
            reserve = ((body_bytes + 8192) * 0.4 + 2600 * 1.6) / 1e6
            charged = sum(r["estimated_usd"] if r["estimated_usd"] is not None else r["reserved_usd"] for r in rows)
            if charged + reserve > self.limit_usd:
                raise RequestStopped("owner-approved budget ceiling reached; no dispatch")
            request_path = self.path.parent / "requests" / f"{self.path.stem}-{len(rows)+1:02d}.json"
            save(request_path, params)
            row = {"request_sha256": digest(params), "request_path": str(request_path),
                   "state": "dispatch_pending_or_indeterminate", "reserved_usd": reserve,
                   "estimated_usd": None, "input_tokens": None, "output_tokens": None}
            rows.append(row)
            save(self.path, data)  # durable BEFORE dispatch; interruption fails closed
            tick = perf_counter()
            try:
                response = self.raw.responses.create(**params)
                row.update(state="response_received", response_model=response.model,
                           response_id=response.id, response_status=response.status)
                usage = getattr(response, "usage", None)
                if usage is not None:
                    cached = getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0) or 0
                    row.update(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                               cached_input_tokens=cached)
                    row["estimated_usd"] = ((usage.input_tokens - cached) * .4 + cached * .1 + usage.output_tokens * 1.6) / 1e6
                save(request_path.with_suffix(".response.json"), response.model_dump(mode="json"))
                if response.model != self.snapshot:
                    raise RequestStopped("returned snapshot drift; no replacement model")
                if response.status != "completed":
                    if response.status not in ("failed", "incomplete", "cancelled"):
                        row["state"] = "dispatch_pending_or_indeterminate"
                    raise RequestStopped("non-completed response; do not dispatch another request")
                return response
            except BaseException as exc:
                row["error_type"] = type(exc).__name__
                # An HTTP rejection is recorded, but conservatively not retried either.
                status = getattr(exc, "status_code", None)
                if status is not None:
                    row["http_status"] = status
                    if 400 <= status < 500 and status != 408:
                        row["state"] = "http_rejected_no_retry"
                raise RequestStopped("API decision unavailable; preserve partial run, no retry of uncertain dispatch") from exc
            finally:
                row["elapsed_seconds"] = perf_counter() - tick
                save(self.path, data)


def run_group(manifest, stage, authorization):
    """Only protocol plumbing; all physics, rewards, prompts, seals are reused."""
    from materials_agent.search.journal import Journal, save
    from materials_agent.search.runtime import ExperimentRunner
    from materials_agent.search.physics import PhysicalPipeline
    from materials_agent.search.baseline_experiment import BaselinePipeline
    from materials_agent.search.baseline_policies import RandomSystem, LinUCB, MatterGenDirect, GPTOneShot
    from materials_agent.search.api_reliability import NoFallbackPlanner
    from materials_agent.agent.openai_planner import PlannerConfig
    c = load(FREEZE / "benchmark.json")
    root = ROOT / manifest["output_dir"]
    config = manifest["config"]
    pool = load(ROOT / config["action_pool"])
    method = manifest["method"]
    j = Journal(root)
    with j.lock(), ExitStack() as stack:
        status_path = root / "formal_status.json"
        old = load(status_path) if status_path.exists() else {}
        if old.get("status") == "incomplete":
            raise RuntimeError("incomplete run: no selective restart or replacement seed")
        if stage == "search" and old.get("search") == "completed":
            return
        if stage == "mattersim" and old.get("mattersim") == "completed":
            return
        # Intent also protects interrupted Python invocations before a status is saved.
        intent = root / f"{stage}_started.json"
        if intent.exists():
            raise RuntimeError("interrupted stage; do not silently restart")
        save(intent, {"stage": stage, "benchmark_sha256": manifest["benchmark_sha256"]})
        tick = perf_counter()
        pipeline = None
        try:
            planner = None
            if stage == "search":
                if method in ("scalar", "diagnostic", "oneshot"):
                    import httpx
                    from openai import OpenAI
                    from dotenv import load_dotenv
                    load_dotenv(ROOT / ".env")
                    pc = PlannerConfig(**c["planner_config"])
                    # Read-only availability gate is repeated at authorized launch, not paid reliability.
                    from materials_agent.search.api_reliability import preflight
                    check = preflight(pc.proxy_url, pc.model, authenticated=True)
                    save(root / "model_preflight.json", check)
                    if check.get("status_code") != 200 or check.get("model_available") is not True:
                        raise RuntimeError("pinned snapshot unavailable; no substitution")
                    http = stack.enter_context(httpx.Client(http2=False, proxy=pc.proxy_url))
                    raw = stack.enter_context(OpenAI(
                        api_key=os.environ["OPENAI_API_KEY"], http_client=http, max_retries=0,
                        timeout=httpx.Timeout(120, connect=10)))
                    # Per-seed cap is partitioned in the authorization, never inferred.
                    cap = authorization["pair_api_limit_usd"] if method in ("scalar", "diagnostic") else authorization["oneshot_api_limit_usd"]
                    client = DurableClient(raw, root / "api_ledger.json", cap, pc.model,
                                           14 if method in ("scalar", "diagnostic") else 2)
                    if method == "oneshot":
                        # Keep the existing One-Shot prompt and strict schema. One attempt
                        # is deliberately <= the two-attempt maximum, as in Phase 3.3R.
                        planner = GPTOneShot(client, pc, root / "complete_plan.json", rounds=4)
                    else:
                        planner = NoFallbackPlanner(pc, client=client, request_log_path=root / "api_requests.jsonl")
                else:
                    planner = {"random": lambda: RandomSystem(manifest["seed"]),
                               "linucb": lambda: LinUCB(1., manifest["seed"]),
                               "direct": MatterGenDirect}[method]()
            cls = BaselinePipeline if method == "direct" else PhysicalPipeline
            kwargs = {"generation_slots": 16, "evaluation_slots": 4, "direct": True} if method == "direct" else {}
            pipeline = cls(root, pool, config["physical"], c["paths"], j, **kwargs)
            runner = ExperimentRunner(root, config, pool, planner, pipeline, j)
            if stage == "search":
                runner.search()
            else:
                # Original all-variants-complete AND hash-seal gate is unchanged.
                summary = runner.final_evaluate()
                save(root / "formal_summary.json", {
                    "protocol_version": c["version"], "benchmark_sha256": manifest["benchmark_sha256"],
                    "scientific_protocol_frozen": True, "methods": summary,
                    "elemental_policy_sha256": c["elemental_policy"]["sha256"],
                    "interpretation": "Operational approximate-local-hull results, not confirmed complete-reference stability.",
                    "compatibility_note": "summary.json is untouched legacy-runner output with hard-coded development metadata; this formal wrapper and final analysis define the protocol status."})
            save(status_path, {**old, stage: "completed", "status": "completed" if stage == "mattersim" else "search_sealed",
                               "methods": config["variants"], "selective_restart_allowed": False})
        except BaseException as exc:
            message = str(exc)
            if os.getenv("OPENAI_API_KEY"):
                message = message.replace(os.environ["OPENAI_API_KEY"], "[REDACTED]")
            save(status_path, {**old, "status": "incomplete", "failed_stage": stage,
                               "error_type": type(exc).__name__, "failure_cause": message,
                               "methods": config["variants"],
                               "partial_results_preserved": True, "selective_restart_allowed": False,
                               "unknown_costs": "inspect api_ledger.json and operations; never impute zero"})
            raise
        finally:
            if pipeline is not None:
                pipeline.close()
            save(root / f"{stage}_timing.json", {"wall_seconds": perf_counter() - tick,
                                                "gpu_kernel_seconds": None})


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["validate", "search", "mattersim"], nargs="?", default="validate")
    p.add_argument("--seeds", type=int, nargs="+", default=[101])
    p.add_argument("--authorization-json", type=Path)
    args = p.parse_args()
    c, manifests = validate()
    if args.stage == "validate":
        return
    if not args.authorization_json:
        p.error("explicit owner authorization file required; no formal execution is currently authorized")
    auth = load(args.authorization_json)
    assert auth["approved"] is True and auth["protocol_version"] == c["version"]
    assert auth["benchmark_sha256"] == sha(FREEZE / "benchmark.json") and auth["approved_by"].strip()
    assert set(args.seeds) <= set(auth["seeds"]) <= set(c["seeds"])
    assert args.stage in auth["stages"] and set(auth["methods"]) == set(load(FREEZE / "methods.json"))
    assert auth["pair_api_limit_usd"] > 0 and auth["oneshot_api_limit_usd"] > 0
    failures = []
    for seed in args.seeds:
        block = [m for m in manifests if m["seed"] == seed]
        # A seed-block lock prevents simultaneous search/evaluation invocations.
        from materials_agent.search.journal import Journal
        with Journal(ROOT / f"results/formal_phase4_v1/seed{seed}").lock():
            for method in ["random", "linucb", "oneshot", "scalar", "direct"]:
                m = next(m for m in block if m["method"] == method)
                try:
                    run_group(m, args.stage, auth)
                except (KeyboardInterrupt, SystemExit):
                    raise
                except BaseException as exc:
                    failures.append({"seed": seed, "group": m["execution_group"], "error_type": type(exc).__name__})
                    # Other preplanned methods/seeds are retained, never replacement runs.
                    print("INCOMPLETE", failures[-1], flush=True)
    if failures:
        raise SystemExit("Incomplete groups preserved; include every planned run in final accounting.")


if __name__ == "__main__":
    main()
