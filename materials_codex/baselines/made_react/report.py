"""Read future allocation receipts and retain coverage and cost limitations."""
from collections import Counter
from pathlib import Path

from .runner import BUNDLE, METHODS, read, sha


def native_usage(events):
    import json

    usage = None
    for line in events:
        event = json.loads(line)
        if event.get("method") == "thread/tokenUsage/updated":
            usage = event["params"]["tokenUsage"]["total"]
    return usage


def react_usage(events):
    import json

    total = Counter()
    count = 0
    reports = 0
    for line in events:
        event = json.loads(line)
        count += event["event"] == "model_request"
        if event["event"] != "model_receipt" or event["usage"] is None:
            continue
        reports += 1
        usage = event["usage"]
        for name, value in usage.items():
            if type(value) is int:
                total[name] += value
        for group in ("prompt_tokens_details", "input_tokens_details", "completion_tokens_details",
                      "output_tokens_details"):
            for name, value in (usage.get(group) or {}).items():
                if type(value) is int:
                    total[f"{group}.{name}"] += value
    return {"dispatched_calls": count, "receipts_with_usage": reports,
            "reported_tokens": dict(total) if reports else None}


def episode(root):
    exit_path = root / "exit.json"
    if not exit_path.is_file():
        return {"status": "incomplete" if root.exists() else "not_started"}
    result = read(exit_path)
    result.update(sunp16=None, nauc16=None, discovery_curve=None,
                  gpu_kernel_seconds=None, actual_price_usd=None)
    state_path = root / "episode/state.json"
    if not state_path.is_file():
        return result
    state = read(state_path)
    result.update(logical=state["ledger"], dispatched_science=state["actual"],
                  cache_hits=state["replay_hits"])
    native = root / "native_events.jsonl"
    tool_log = root / "tool_events.jsonl"
    if native.is_file():
        with native.open(encoding="utf-8") as events:
            result["model_usage"] = native_usage(events)
    elif tool_log.is_file():
        with tool_log.open(encoding="utf-8") as events:
            result["model_usage"] = react_usage(events)
    terminal = root / "seal_receipt.json"
    if result["status"] != "sealed" or not terminal.is_file():
        return result
    receipt = read(terminal)["data"]
    seal = root / "episode/seal.json"
    ordered = [[cid, state["candidates"][cid]["original_cif_hash"]] for cid in state["order"]]
    if receipt["seal"] != sha(seal) or ordered != read(seal)["order"]:
        raise ValueError("independent seal identity mismatch")
    seen = []
    for cid, expected_hash in ordered:
        candidate = state["candidates"][cid]
        original = root / "episode/cifs" / f"{expected_hash}.cif"
        if sha(original) != expected_hash:
            raise ValueError("original CIF identity mismatch")
        record = {}
        for backend in ("chgnet", "mattersim"):
            finding = candidate[backend]
            if (finding or {}).get("availability") != "evaluated":
                continue
            evidence = Path(candidate[f"raw_{backend}"])
            if (not evidence.resolve().is_relative_to(root.resolve()) or
                    sha(evidence) != finding["evidence_ref"] or
                    finding["cif_sha256"] != expected_hash):
                raise ValueError("candidate evidence identity mismatch")
            raw = read(evidence)["row"]
            if raw["original_cif_sha256"] != expected_hash or raw["backend"] != backend:
                raise ValueError("paired physical evidence mismatch")
            record[backend] = {"finding": finding, "path": str(evidence.relative_to(root)),
                               "status": raw["endpoints"]["operational"]["status"]}
        seen.append({"candidate_id": cid, "original_cif_sha256": expected_hash, "evidence": record})
    result["candidate_evidence"] = seen
    metrics = receipt["metrics"]
    complete = state["stage"] == "validated" and metrics is not None and all(
        len(c["evidence"]) == 2 and c["evidence"]["mattersim"]["status"] != "unresolved" for c in seen)
    if complete:
        result.update(sunp16=metrics["operational_sunp"], nauc16=metrics["operational_nAUC"],
                      discovery_curve=metrics["discovery_curve"])
    return result


def summarize(plan, root):
    future = (BUNDLE / "future_runs").resolve()
    if plan["status"] != "approved" or root.resolve().parent != future:
        raise ValueError("report requires an approved future benchmark directory")
    methods = {m: {seed: episode(root / f"{m}-{seed}") for seed in plan["seeds"]} for m in METHODS}
    contrasts = {}
    for a, b in (("R4","R3"),("R2","R1"),("R3","R1"),("R4","R2"),("R4","R0")):
        contrasts[f"{a}-{b}"] = {
            key: [{"seed":s, "delta":methods[a][s][key]-methods[b][s][key]} for s in plan["seeds"]
                  if methods[a][s].get(key) is not None and methods[b][s].get(key) is not None]
            for key in ("sunp16", "nauc16")
        }
    return {"methods":methods,"paired_seed_contrasts":contrasts}
