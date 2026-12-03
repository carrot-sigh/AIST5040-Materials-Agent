"""Single-episode entry point. Only `run` opens the live V2 science session."""

import argparse
import json
import os
from pathlib import Path

from materials_agent.search.crn_pool import sha
from materials_agent.search.journal import save

from .matched import METHODS, PURCHASES_PER_STAGE, ROOT, SEEDS, MatchedBuffer, MatchedInputs
from .policy import RNG_NAMESPACE, choose, rng_key


def budget(session):
    with session.lock():
        return {key: {"used": used, "remaining": getattr(session.obj.limits, key) - used}
                for key, used in session.s["ledger"].items()}


def search(session, batches, method, seed):
    key = rng_key(method, seed)
    path = session.root / "selection.json"
    trace = {"method": method, "experiment_seed": seed, "rng_namespace": RNG_NAMESPACE,
             "rng_key_sha256": key, "decisions": []}
    save(path, trace)
    for batch in batches:
        stage = batch["stage"]
        session.checked("generate", batch["request"])
        for cid in session.unscreened_cifs():
            session.checked("screen", {"candidate_id": cid})
        for offset in range(PURCHASES_PER_STAGE):
            decision = stage * PURCHASES_PER_STAGE + offset
            legal = session.eligible_cifs()
            chosen = choose(tuple(legal), key, decision)
            before = budget(session)
            entry = {"stage": stage, "decision": decision, "eligible_candidate_ids": list(legal),
                     "eligible_original_cif_sha256": legal, "selected_candidate_id": chosen,
                     "selected_original_cif_sha256": legal.get(chosen), "budget_before": before,
                     "sampling_probability": {"numerator": 1, "denominator": len(legal)} if chosen else None,
                     "status": "selected_pending_purchase" if chosen else "empty"}
            trace["decisions"].append(entry)
            save(path, trace)
            if chosen is not None:
                try:
                    result = session.checked("evaluate", {"candidate_id": chosen})
                    entry["chgnet_evidence_sha256"] = result.get("evidence_ref")
                    entry["status"] = "purchased"
                except Exception:
                    entry["status"] = "evaluation_interrupted_or_rejected"
                    raise
                finally:
                    entry["budget_after"] = budget(session)
                    save(path, trace)
            else:
                entry["budget_after"] = before
                save(path, trace)

    final = session.checked("seal", {})
    by_id = {c["candidate_id"]: c for c in final["candidates"]}
    for entry in trace["decisions"]:
        cid = entry["selected_candidate_id"]
        if cid is None:
            continue
        for backend in ("chgnet", "mattersim"):
            evidence = by_id[cid][backend]
            evidence_hash = evidence.get("evidence_ref")
            entry[backend + "_evidence"] = {
                "availability": evidence["availability"], "sha256": evidence_hash,
                "path": f"evidence/{backend}/{cid}.json" if evidence_hash else None,
            }
    trace["seal_sha256"] = final["seal"]
    trace["final_budget"] = budget(session)
    save(path, trace)
    return final


def live(inputs, method, seed):
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not device or "," in device:
        raise ValueError("set_CUDA_VISIBLE_DEVICES_to_one_allocated_GPU")
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("exactly_one_CUDA_device_required")
    os.chdir(ROOT)
    root = inputs.folder / "episodes" / inputs.label
    root.mkdir(parents=True, exist_ok=False)
    save(root / "launch.json", {"allocation": inputs.label, "seed": seed, "device": device,
                               "pid": os.getpid(), "inputs_sha256": sha(inputs.folder / "execution_manifest.json")})
    session = MatchedBuffer(root, method, seed, inputs)
    status = "failed_or_interrupted"
    try:
        session.verify_science(inputs.science)
        save(root / "final.json", search(session, inputs.schedule, method, seed))
        status = "validated"
    finally:
        with session.lock():
            ledger = dict(session.s["ledger"])
            actual = dict(session.s["actual"])
            cache_hits = session.s["replay_hits"]
        save(root / "cost.json", {"status": status, "logical": ledger,
                                 "archived_generator_attempts_reserved": ledger["generation"],
                                 "new_generator_attempts": 0,
                                 "new_physics_dispatches": {k: actual[k] for k in ("spe", "chgnet", "mattersim")},
                                 "exact_physics_cache_hits": cache_hits})
        session.engine.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--delivery", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--seed", required=True, choices=SEEDS, type=int)
    args = parser.parse_args(argv)
    inputs = MatchedInputs(args.delivery, args.method, args.seed)
    inputs.verify_sources()
    if args.action == "plan":
        print(json.dumps({"allocation": inputs.label, "generator": inputs.generator,
                          "reference": inputs.reference, "budget": inputs.obj.limits.model_dump(),
                          "schedule": inputs.schedule}, indent=2))
    else:
        live(inputs, args.method, args.seed)


if __name__ == "__main__":
    main()
