"""Compare an actual Codex report to released receipts, the seal and on-disk physics."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/codex_materials_agent_mvp"


def read(path):
    return json.loads(path.read_text())


def check(dest):
    raw = [json.loads(line) for line in (dest / "events.jsonl").read_text().splitlines()]
    assert raw[-1]["params"]["turn"]["status"] == "completed"
    report = read(dest / "final.txt")
    run = OUT / "runs" / report["run_id"]
    ledger, seal, sources = [read(run / name) for name in ("ledger.json","seal.json","sources.json")]
    output = lambda backend: [row for path in (run/"published"/backend).glob("*.json")
                              for row in read(path)["findings"]]
    candidate = report["paired_candidate"]
    checked = {}
    for backend in ("chgnet","mattersim"):
        rows = output(backend)
        value = candidate[backend]
        selected = next(r for r in rows if r["evidence_ref"] == value["evidence_ref"])
        assert sum(r["discovery_credited"] for r in rows) == report["credited_counts"][backend]
        assert candidate["original_cif_sha256"] == selected["cif_sha256"] and candidate["formula"] == selected["formula"]
        assert candidate["chemical_system"] == read(run/"published/generation"/next(
            p.name for p in (run/"published"/backend).glob("*.json") if selected in read(p)["findings"]))["pool_key"]["chemical_system"]
        assert value["discovery_credited"] is selected["discovery_credited"]
        src = sources[value["evidence_ref"]]["source"]
        path = ROOT / src["relative_path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == src["file_sha256"]
        phys = read(path)[int(src["record_pointer"][1:])]
        assert value["relaxed_signed_local_hull_ev_per_atom"] == selected["relaxed_hull"]["value"] == phys[
            "hull_sensitivity"]["expanded_all"]["signed_reference_hull_distance_ev_atom"]
        assert value["birch_murnaghan_eos_bulk_modulus_gpa"] == selected["bulk_modulus"]["value"] == phys["eos"]["bulk_modulus_gpa"]
        checked[backend] = {"source":src,"observed":value,"total_credits":report["credited_counts"][backend]}
    assert report["mode"] == ledger["mode"] == "replay"
    assert {k:ledger["logical"][k] for k in ("generation","chgnet","mattersim")} == report["logical_totals"]
    assert ledger["new_physical_compute"] == 0 and ledger["stage"] == "final"
    items = [e["params"]["item"] for e in raw if e.get("method") == "item/completed"]
    calls = [i for i in items if i["type"] == "mcpToolCall"]
    assert all(c["server"] == "materials" for c in calls)
    assert not any(i["type"] in ("commandExecution","fileChange") for i in items)
    assert report["systems_chosen"] == [c["arguments"]["chemical_system"] for c in calls if c["tool"]=="generate_candidates"]
    first_feedback = next(n for n,c in enumerate(calls) if c["tool"]=="inspect_evidence" and c["arguments"]["view"]=="chgnet")
    generates = [n for n,c in enumerate(calls) if c["tool"]=="generate_candidates"]
    assert generates[0] < first_feedback < generates[1]
    assert all(c["status"]=="completed" or c["tool"]=="seal_and_validate" for c in calls)
    receipts = [json.loads(c["result"]["content"][0]["text"]) for c in calls]
    successful_seal = next(n for n,r in enumerate(receipts) if r["stage"]=="final")
    assert receipts[successful_seal]["data"]["seal_sha256"] == hashlib.sha256((run/"seal.json").read_bytes()).hexdigest()
    assert all(r["logical"]["mattersim"]==0 for r in receipts[:successful_seal])
    for rd in seal["ordered_pools"]:
        chg = read(run / "published/chgnet" / (rd["pool_id"]+".json"))["findings"]
        ms = read(run / "published/mattersim" / (rd["pool_id"]+".json"))["findings"]
        assert [[r["candidate_ref"],r["cif_sha256"]] for r in chg] == rd["selected"] == [[r["candidate_ref"],r["cif_sha256"]] for r in ms]
    first = read(run / "published/chgnet" / (seal["ordered_pools"][0]["pool_id"] + ".json"))["findings"]
    first_credits = [r for r in first if r["discovery_credited"]]
    assert len(first_credits)==3 and sum(200 < r["bulk_modulus"]["value"] <=220 for r in first_credits)==2
    summary = {"status":"pass","run_id":report["run_id"],"model":read(dest/"launch.json")["model"],
               "skill":read(dest/"launch.json")["skill"],"logical":ledger["logical"],"paired_original_inputs":len(output("chgnet")),
               "actual_new_physical_compute":ledger["new_physical_compute"],"systems":report["systems_chosen"],
               "first_feedback_precedes_next_arm":True,"original_and_published_values_identical":checked,
               "calls":[{"tool":c["tool"],"status":r["status"],"reason":r["reason"]} for c,r in zip(calls,receipts)],
               "client_runtime":read(dest/"runtime.json"),"client_report":"final.txt"}
    (dest / "verification.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary["status"],summary["systems"],summary["logical"])

def replay_transcript(dest):
    """Re-send the model's original public calls to a fresh final-version server, without a model."""
    from test_tools import Tools
    client = Tools("test_archive_trajectory_and_scientific_boundary")
    client.setUp()
    events = [json.loads(line) for line in (dest/"events.jsonl").read_text().splitlines()]
    calls = [e["params"]["item"] for e in events if e.get("method")=="item/completed"
             and e["params"]["item"]["type"]=="mcpToolCall"]
    def science(obj):
        if isinstance(obj, dict):
            # These identity fields include the new execution ID by construction.
            return {k:science(v) for k,v in obj.items() if k not in ("run_id","evidence_ref","seal_sha256")}
        if isinstance(obj,list):
            return [science(v) for v in obj]
        return obj
    checked = []
    try:
        for call in calls:
            old = json.loads(call["result"]["content"][0]["text"])
            args = dict(call["arguments"])
            if "run_id" in args:
                args["run_id"] = client.run_id
            new = client.call(call["tool"],old["status"],**args)
            client.run_id = new["run_id"]
            assert science(old) == science(new), call["tool"]
            checked.append(call["tool"])
    finally:
        client.tearDown()
    run = OUT/"runs"/client.run_id
    (dest/"final-version-replay.json").write_text(json.dumps({"status":"pass","mode":"offline transcript comparison",
        "model_calls":0,"run_id":client.run_id,"matching_receipts":checked,
        "excluded_execution_derived_fields":["run_id","evidence_ref","seal_sha256"],
        "seal_compute_guard":read(run/"seal_compute_guard.json"),
        "logical":read(run/"ledger.json")["logical"]},indent=2)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("execution",type=Path)
    parser.add_argument("--compare-current-tools",action="store_true")
    args=parser.parse_args()
    check(args.execution)
    if args.compare_current_tools:
        replay_transcript(args.execution)

