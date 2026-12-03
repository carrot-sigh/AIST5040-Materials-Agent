"""Read sealed @16 artifacts and build the tables' single evidence snapshot."""
import csv
import hashlib
import io
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
OLD = ROOT / "results/codex_made_plus_v2/run_5voKGNpX"
EXT = ROOT / "results/codex_made_plus_v2_extension/terminal_medium_v22/prep_etvxjigu"
RANDOM = ROOT / "results/codex_made_plus_random_selectors/run_v2_matched_selectors"
OLD_METHODS = ("M1", "M2", "M3", "M4", "M5")
METHODS = (*OLD_METHODS, "R-MG", "R-CH", "M7", "M8")
SEEDS = tuple(range(79601, 79606))
PAIRS = (("M5", "M4"), ("M8", "M5"), ("M8", "M3"), ("M8", "M7"),
         ("M1", "R-MG"), ("M2", "R-CH"), ("M3", "M1"))
NATIVE = ("M4", "M5", "M8")
CAPS = {"generation": 64, "spe": 64, "chgnet": 16, "mattersim": 16}
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from materials_agent.search.runtime import aggregate
from materials_agent.evaluation.v3.search_reward import dual_endpoints
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

SOURCES = {}


def rel(path):
    return str(path.relative_to(ROOT))


def source(path):
    path = path.resolve()
    assert path.is_relative_to(ROOT) and "budget50" not in path.parts
    assert not any(part.startswith(".env") or part == ".secrets" for part in path.parts)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    fingerprint = {"sha256": digest, "bytes": len(data)}
    assert SOURCES.setdefault(rel(path), fingerprint) == fingerprint, rel(path)
    return data


def sha(path):
    source(path)
    return SOURCES[rel(path.resolve())]["sha256"]


def read(path):
    return json.loads(source(path))


def csv_read(path):
    return list(csv.DictReader(io.StringIO(source(path).decode())))


def csv_write(path, rows):
    assert rows, path
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def number(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def classify(mark, state, verified):
    mark = (mark or "").upper()
    if mark == "COMPLETED":
        return "COMPLETED_AND_SCORED" if verified else "COMPLETED_BUT_UNVERIFIED"
    if mark.startswith("SKIP"):
        return "SKIPPED"
    if mark.startswith("FAIL") or mark in ("ERROR", "ABORTED", "TIMED_OUT"):
        return "FAILED"
    if mark in ("PENDING", "NOT_STARTED", "") and not state:
        return "PENDING"
    return "INCOMPLETE"


def read_tool_trace(path, method):
    requests = {}
    calls = []
    usage = {}
    turns = 0
    for index, line in enumerate(source(path).decode().splitlines(), 1):
        event = json.loads(line)
        if method == "M7":
            kind = event.get("event")
            if kind == "model_request":
                turns += 1
            elif kind == "tool_request":
                requests[event["sequence"]] = event["arguments"]
            elif kind == "tool_receipt":
                calls.append((event["sequence"], event["tool"], requests.get(event["request"], {}), event["receipt"]))
            continue
        kind, params = event.get("method"), event.get("params", {})
        if kind == "thread/tokenUsage/updated":
            usage = params["tokenUsage"]["total"]
        elif kind == "turn/started":
            turns += 1
        elif kind == "item/completed":
            item = params["item"]
            if item["type"] != "mcpToolCall":
                continue
            blocks = (item.get("result") or {}).get("content", [])
            try:
                receipt = json.loads(blocks[0]["text"]) if blocks else {}
            except (ValueError, KeyError, TypeError):
                receipt = {}
            calls.append((index, item["tool"], item.get("arguments") or {}, receipt))
    return calls, usage, turns


def compact_trace(method, seed, path, calls):
    rows = []
    for event, tool, args, receipt in calls:
        data = receipt.get("data") or {}
        ledger = receipt.get("ledger") or data.get("ledger") or {}
        if not isinstance(data, dict):
            data = {}
        candidates = data.get("candidates") or []
        if not isinstance(candidates, list):
            candidates = []
        rows.append(dict(method=method, seed=seed, event=event, tool=tool,
                         status=receipt.get("status"), generator=args.get("generator_id"),
                         system=args.get("system"), formula=args.get("formula"), attempts=args.get("num_attempts"),
                         batch=data.get("batch"), candidate_id=args.get("candidate_id") or data.get("candidate_ref"),
                         inventory_count=len(candidates) if "candidates" in data else None,
                         eligible_in_receipt=sum(c.get("status") == "eligible" for c in candidates) if "candidates" in data else None,
                         hull_chgnet=(data.get("relaxed_hull") or {}).get("value"),
                         k_chgnet=(data.get("bulk_modulus") or {}).get("value"),
                         evidence_ref=data.get("evidence_ref"), generation_used=ledger.get("generation"),
                         full_used=ledger.get("chgnet"), source=rel(path)))
    return rows


def check(condition, note):
    if not condition:
        raise ValueError(note)


def read_endpoint(home, candidate, slot, backend, seal, refs, registry):
    cid, digest = candidate["candidate_id"], candidate["original_cif_hash"]
    rpath = home / "evidence" / backend / (cid + ".json")
    finding = candidate[backend]
    check(Path(candidate["raw_" + backend]).resolve() == rpath.resolve(), "receipt path")
    check(sha(rpath) == finding["evidence_ref"], "receipt digest")
    r = read(rpath)
    row, proof = r["row"], r["proof"]
    reference = refs[candidate["chemical_system"]][backend]
    check(row["backend"] == backend and row["physical_candidate_id"] == cid
          and row["slot"] == finding["slot"] == slot, "receipt slot or backend")
    check(digest == row["original_cif_sha256"] == finding["cif_sha256"] == proof["original_cif"],
          "original CIF identity")
    check(proof["protocol"] == seal["protocol"] and proof["reference_sha256"] == reference["identity"]
          and proof["weight_sha256"] == reference["model"]["checkpoint_sha256"]
          and row["energy_record"]["calculation_identity"]["model"] == reference["model"], "protocol/reference/weight")
    orig = Path(row["original_cif"])
    original_measurement = orig.parents[2] / (backend + "_candidate_results.json")
    check(home.resolve() in orig.resolve().parents and sha(orig) == digest
          and sha(original_measurement) == proof["raw_sha256"], "raw measurement/CIF digest")
    hull, eos = row["hull_sensitivity"]["expanded_all"], row.get("eos") or {}
    if hull.get("valid"):
        check(hull["reference_hull_version"] == reference["hull_version"], "local hull version")
    recomputed = dual_endpoints(row)
    for endpoint in ("operational", "conservative"):
        check(all(recomputed[endpoint][k] == row["endpoints"][endpoint][k] for k in ("status", "sunp", "components")),
              f"{endpoint} endpoint")
    event = row.get("registry")
    if event:
        check(registry["events"][row["candidate_id"]] == event, "structural registry event")
        check(bool(event["discovery_credit"]["operational"]) == bool(finding["discovery_credited"]), "credit match")
        check(not any(credit and recomputed[name]["status"] != "hit"
                      for name, credit in event["discovery_credit"].items()), "credit eligibility")
    if eos.get("status") != "success":
        check(finding["bulk_modulus"]["value"] is None, "missing EOS incorrectly populated")
    return row, proof, rpath, original_measurement


def audited(home, label, state, refs, protocol, expected):
    caps = {**CAPS, "decisions": int(label.split("-")[0] in (*NATIVE, "M7"))}
    obj = state["identity"]["objective"]
    check(obj["limits"] == caps and obj["systems"] == protocol["systems"]
          and obj["max_hull"] == .1 and obj["min_gpa"] == 200, "objective/budget")
    check(state["identity"]["method"] == label.rsplit("-", 1)[0]
          and state["identity"]["episode"] == int(label.rsplit("-", 1)[1]), "method/seed")
    op = state["operations"]
    charges = Counter()
    for operation in op:
        charges.update(operation["charged"])
    check(all(charges[key] == n <= caps[key] for key, n in state["ledger"].items())
          and all(x["status"] != "started" for x in op), "logical ledger")
    seal_path = home / "seal.json"
    seal = read(seal_path)
    order, candidates = state["order"], state["candidates"]
    check(seal["protocol"] == expected and seal["order"] == [[cid, candidates[cid]["original_cif_hash"]] for cid in order]
          and len(set(order)) == len(order)
          and seal["ledger"] == {**state["ledger"], "mattersim": 0}, "seal ledger/input identity")
    for backend in ("chgnet", "mattersim"):
        check([x["params"]["candidate_id"] for x in op if x["action"] == backend] == order, "backend purchase order")
    check(not order or all(x["action"] == "mattersim" for x in op[-len(order):]), "terminal embargo")
    registries = {b: read(home / "registries" / f"multi_{b}.json") for b in ("chgnet", "mattersim")}
    terminal, measures, evidence = [], {}, []
    for slot, cid in enumerate(order, 1):
        c = candidates[cid]
        digest = c["original_cif_hash"]
        check(sha(home / "cifs" / f"{digest}.cif") == digest, "candidate buffer CIF digest")
        result = {}
        e = dict(slot=slot, candidate=cid, original_cif_sha256=digest)
        for b in ("chgnet", "mattersim"):
            row, proof, path, raw_path = read_endpoint(home, c, slot, b, seal, refs, registries[b])
            if b == "mattersim":
                terminal.append(row)
            result[b] = row, proof, path, raw_path
            e[b] = sha(path)
        evidence.append(e)
        measures[cid] = result
    return aggregate(terminal, 16), measures, evidence, registries["mattersim"]["matcher"]


def candidate_row(label, method, seed, path, candidate, measurements, slot):
    c = candidate
    spe = c.get("spe") or {}
    record = dict(label=label, method=method, seed=seed, candidate_id=c["candidate_id"], batch=c["batch"],
                  generator=c["generator_id"], checkpoint_sha256=c["checkpoint"], formula=c.get("formula"),
                  chemical_system=c.get("chemical_system"), buffer_status=c["status"], duplicate_of=c["duplicate_of"],
                  original_cif_sha256=c["original_cif_hash"], spe_hull=spe.get("spe_signed_hull_distance_ev_atom"),
                  spe_force=spe.get("spe_max_force_ev_ang"), spe_energy=spe.get("spe_total_energy_ev"),
                  spe_score=spe.get("funnel_score"), spe_status=spe.get("spe_status"), slot=slot,
                  state_source=rel(path))
    for backend, (raw, proof, receipt, original) in (measurements or {}).items():
        finding = c[backend]
        op = raw["endpoints"]["operational"]
        cons = raw["endpoints"]["conservative"]
        e = raw["energy_record"]
        reg = raw.get("registry") or {}
        credit = reg.get("discovery_credit") or {}
        values = dict(hull=finding["relaxed_hull"]["value"], bulk=finding["bulk_modulus"]["value"],
                      hull_pass=op["components"]["near_hull_local"], k_pass=op["components"]["bulk_modulus"],
                      novelty=op["components"]["novel"], uniqueness=op["components"]["unique"],
                      element=op["components"]["element"], eos_valid=(raw.get("eos") or {}).get("status") == "success",
                      relaxed=e["status"] == "success", operational_credit=bool(credit.get("operational")),
                      conservative_credit=bool(credit.get("conservative")), conservative_status=cons["status"],
                      conservative_missing="|".join(cons.get("missing", [])),
                      failed_or_missing_references=raw["hull_sensitivity"]["expanded_all"].get("failed_or_missing_references"),
                      missing_subsystems="|".join(raw["hull_sensitivity"]["expanded_all"].get("coverage", {}).get("missing_subsystems", [])),
                      local_cluster=reg.get("cluster_id"), relaxed_sha256=e.get("relaxed_cif_sha256"),
                      relaxed_cif=rel(Path(e["relaxed_cif"])) if e.get("relaxed_cif") else None,
                      reference_sha256=proof["reference_sha256"], weight_sha256=proof["weight_sha256"],
                      compatible_protocol=proof["protocol"], evidence_sha256=finding["evidence_ref"],
                      evidence_source=rel(receipt), measurement_source=rel(original),
                      gpu_seconds=e.get("gpu_compute_seconds"), energy_cache_hit=e.get("cache_hit"))
        record.update({f"{backend}_{key}": value for key, value in values.items()})
    return record


def cluster(rows, matcher_conf, scope):
    representatives = defaultdict(list)
    seen = {}
    result = []
    matcher = StructureMatcher(**matcher_conf)
    for row in rows:
        digest, path = row["mattersim_relaxed_sha256"], row["mattersim_relaxed_cif"]
        check(bool(digest and path) and sha(ROOT / path) == digest, "relaxed CIF digest for pooled matching")
        if digest not in seen:
            structure = Structure.from_str(source(ROOT / path).decode(), fmt="cif")
            group = representatives[structure.composition.reduced_formula]
            matched = next((label for label, rep in group if matcher.fit(structure, rep)), None)
            if matched is None:
                matched = 1 + sum(map(len, representatives.values()))
                group.append((matched, structure))
            seen[digest] = matched
        result.append(dict(scope=scope, label=row["label"], slot=row["slot"], candidate_id=row["candidate_id"],
                           original_cif_sha256=row["original_cif_sha256"], relaxed_cif_sha256=digest,
                           pooled_cluster=seen[digest], relaxed_cif_source=path))
    return result


def get_recorded():
    old_rows = {(row["method"], int(row["seed"])): row for row in csv_read(OLD / "method_results.csv")}
    ext_rows = {(row["method"], int(row["seed"])): row for row in csv_read(EXT / "budget16/results.csv")}
    original_curves = {(row["label"], int(row["slot"])): int(row["discoveries"])
                       for row in csv_read(OLD / "discovery_curves.csv")}
    return old_rows, ext_rows, original_curves


def view(root, label, method):
    is_original = method in OLD_METHODS
    home = root / "episodes" / label if is_original else root / label / "science"
    job = root / "launch" / label if is_original else root / label
    status = job / ("exit.json" if is_original else "status.json")
    trace = root / "models" / label / "events.jsonl" if is_original else job / ("gateway.jsonl" if method == "M7" else "events.jsonl")
    return home, job, status, trace


def fraction(rows, key):
    return sum(row.get(key) is True for row in rows)


def main():
    protocol = read(OLD / "protocol_frozen.json")
    extension = read(EXT / "scheduler_config.json")
    random_config = read(RANDOM / "method_configs.json")
    reference = read(OLD / "gpu_preflight.json")["reference_coverage"]
    extensions = ("R-MG", "R-CH", "M7", "M8")
    check(tuple(protocol["seeds"]) == tuple(extension["seeds"]) == SEEDS and protocol["limits"] == CAPS
          and extension["phases"]["16"]["limits"] == CAPS
          and set(extension["phases"]["16"]["methods"]) == set(extensions), "frozen allocation expectations")
    manifest_diffs = {}
    for label, manifest in (("original", protocol["files"]), ("extension", extension["config_source_sha256"])):
        manifest_diffs[label] = []
        for name, digest in manifest.items():
            path = ROOT / name
            if path.is_file() and path.stat().st_size < 20_000_000:
                if sha(path) == digest:
                    continue
                manifest_diffs[label].append(name)
            else:
                manifest_diffs[label].append(name + " (missing or over the audit size limit)")
    for system in reference.values():
        for item in system.values():
            ref = item["source"]
            check(sha(ROOT / ref["relative_path"]) == ref["file_sha256"], "reference receipt digest")
    source(ROOT / "src/materials_agent/search/runtime.py")
    source(ROOT / "src/materials_agent/evaluation/v3/search_reward.py")
    old_receipts = read(OLD / "terminal_integrity.json")
    old_cost = read(OLD / "cost_accounting.json")["episodes"]
    old_rows, ext_rows, recorded_curves = get_recorded()
    states, selection, result, cand_rows, curves, trace_rows, issues = {}, {}, [], [], [], [], []
    conf = None
    for method in METHODS:
        original = method in OLD_METHODS
        for seed in SEEDS:
            label = f"{method}-{seed}"
            home, job, status_file, trace = view(OLD if original else EXT / "budget16", label, method)
            status = read(status_file) if status_file.is_file() else {}
            state_path = home / "state.json"
            state = read(state_path) if state_path.is_file() else {}
            if state:
                states[method, seed] = state
            row = dict(method=method, seed=seed, label=label, source_group="original_v2" if original else "extension",
                       source_state=rel(state_path), source_status=rel(status_file))
            mark = status.get("status" if original else "state")
            verified = False
            if mark and mark.upper() == "COMPLETED":
                try:
                    check(state.get("stage") == "validated", "terminal state missing")
                    metrics, measured, links, matcher_conf = audited(
                        home, label, state, reference, protocol, random_config["science"]["protocol"])
                    if conf is None:
                        conf = matcher_conf
                    check(matcher_conf == conf, "MatterSim matcher mismatch")
                    if original:
                        v = old_receipts[label]
                        check(v["identities_and_costs"] and v["terminal_MLIP_outcome"] == metrics["operational_sunp"]
                              and v["verified"]["verified_mattersim"] == v["verified"]["verified_chgnet"] == len(links),
                              "original verification receipt")
                        row["source_verified"] = rel(OLD / "terminal_integrity.json")
                    else:
                        proof = job / "verified.json"
                        v = read(proof)
                        check(sha(proof) == status["verified_sha256"] and v["state_sha256"] == sha(state_path)
                              and v["seal_sha256"] == sha(home / "seal.json") and v["evidence"] == links, "extension receipt digest")
                        check(v["sunp"] == metrics["operational_sunp"] and math.isclose(v["nauc"], metrics["operational_nAUC"], abs_tol=1e-14),
                              "extension primary receipt")
                        row["source_verified"] = rel(proof)
                    rec = (old_rows if original else ext_rows)[method, seed]
                    old_hits, old_auc = ("sunp16", "nauc16") if original else ("sunp", "nauc")
                    check(int(rec[old_hits]) == metrics["operational_sunp"] and
                          math.isclose(float(rec[old_auc]), metrics["operational_nAUC"], abs_tol=1e-12),
                          f"recorded primary mismatch ({rec[old_hits]}, {rec[old_auc]})")
                    if original:
                        check(all(recorded_curves[label, k["slot"]] == k["operational_hits"]
                                  for k in metrics["discovery_curve"] if k["slot"] in (2, 4, 8, 16)), "archived curve mismatch")
                    if method.startswith("R-"):
                        select = read(home / "selection.json")
                        order = [d["selected_original_cif_sha256"] for d in select["decisions"] if d["status"] == "purchased"]
                        check(order == [e["original_cif_sha256"] for e in links]
                              and select["seal_sha256"] == sha(home / "seal.json"), "random selection/receipt order")
                        selection[method, seed] = rel(home / "selection.json")
                    verified = True
                except (ValueError, KeyError, TypeError, OSError, AssertionError) as e:
                    issues.append(dict(label=label, issue=str(e)))
            row["status"] = classify(mark, state, verified)
            if not verified:
                result.append(row)
                continue
            calls, usage, turns = read_tool_trace(trace, method) if trace.is_file() else ([], {}, 0)
            if method == "M7":
                cost = status["cost"]
                usage = dict(inputTokens=cost["observed_input_tokens"], outputTokens=cost["observed_output_tokens"],
                             cachedInputTokens=cost["cached_input_tokens"])
                check(turns == cost["requests"], "M7 request accounting")
            if trace.is_file():
                trace_rows.extend(compact_trace(method, seed, trace, calls))
            cs = state["candidates"]
            ordinal = {cid: slot for slot, cid in enumerate(state["order"], 1)}
            cand = [candidate_row(label, method, seed, state_path, c, measured.get(cid), ordinal.get(cid))
                    for cid, c in cs.items()]
            cand_rows.extend(cand)
            dt = old_cost[label]["wall_seconds"] if original else read(job / "process_exit.json")["end"] - read(job / "process.json")["start"]
            dispatch = state["actual"] if original else v["dispatched"]
            gpu_seconds = [r.get(f"{b}_gpu_seconds") for r in cand for b in ("chgnet", "mattersim")
                           if r.get(f"{b}_gpu_seconds") is not None]
            row.update(generated_attempts=state["ledger"]["generation"], generated_actual=dispatch["generation"],
                       raw_cifs=sum(bool(c["original_cif_hash"]) for c in cs.values()),
                       valid_candidates=sum(c["status"] in ("eligible", "duplicate") for c in cs.values()),
                       unique_eligible=sum(c["status"] == "eligible" for c in cs.values()),
                       spe_slots=state["ledger"]["spe"], chgnet_slots=state["ledger"]["chgnet"],
                       chgnet_discoveries=fraction(cand, "chgnet_operational_credit"),
                       mattersim_slots=metrics["attempted_slots"], mattersim_relax_success=metrics["relaxation_successes"],
                       mattersim_valid_eos=metrics["eos_valid"], sunp=metrics["operational_sunp"],
                       recorded_sunp=int(rec[old_hits]), recorded_nauc=float(rec[old_auc]),
                       conservative_confirmed=metrics["conservative_confirmed"],
                       conservative_sunp=metrics["conservative_sunp"],
                       conservative_unresolved_clusters=metrics["unresolved_potential_hits"],
                       nauc=metrics["operational_nAUC"],
                       first_discovery_slot=next((p["slot"] for p in metrics["discovery_curve"] if p["operational_hits"]), None),
                       scientific_ledger_operations=len(state["operations"]), agent_tool_calls=len(calls),
                       successful_agent_tool_calls=sum(c[3].get("status") == "ok" for c in calls),
                       outer_decisions=state["ledger"]["decisions"],
                       native_turns=turns if method in NATIVE else None,
                       private_api_requests=turns if method == "M7" else None,
                       input_tokens=usage.get("inputTokens"), output_tokens=usage.get("outputTokens"),
                       cached_input_tokens=usage.get("cachedInputTokens"), exact_observation_replays=state["replay_hits"],
                       dispatch_spe=dispatch["spe"], dispatch_chgnet=dispatch["chgnet"], dispatch_mattersim=dispatch["mattersim"],
                       energy_cache_hits=sum(fraction(cand, f"{b}_energy_cache_hit") for b in ("chgnet", "mattersim")),
                       reported_gpu_compute_seconds=sum(gpu_seconds) if gpu_seconds else None,
                       gpu_timing_records=len(gpu_seconds), wall_seconds=dt,
                       source_seal=rel(home / "seal.json"), source_trace=rel(trace) if trace.is_file() else None,
                       source_recorded_scores=rel((OLD / "method_results.csv") if original else (EXT / "budget16/results.csv")))
            curves.extend([dict(method=method, seed=seed, slot=0, operational_hits=0, candidate_present=False)]
                          + [dict(method=method, seed=seed, **x) for x in metrics["discovery_curve"]])
            result.append(row)
    csv_write(OUT / "data/results_normalized.csv", result)
    csv_write(OUT / "data/candidate_evidence_summary.csv", cand_rows)
    csv_write(OUT / "data/agent_tool_evidence.csv", trace_rows)
    (OUT / "figures/plotting_data").mkdir(parents=True, exist_ok=True)
    csv_write(OUT / "figures/plotting_data/discovery_curve_slots.csv", curves)
    scored = {(row["method"], row["seed"]): row for row in result if row["status"] == "COMPLETED_AND_SCORED"}
    pair_rows, pair_summary, random_rows = [], [], []
    for a, b in PAIRS:
        delta = {"sunp": [], "nauc": []}
        for seed in SEEDS:
            if (a, seed) not in scored or (b, seed) not in scored:
                continue
            left, right = scored[a, seed], scored[b, seed]
            lstate, rstate = states[a, seed], states[b, seed]
            pools = [Counter(c["original_cif_hash"] for c in s["candidates"].values() if c["original_cif_hash"])
                     for s in (lstate, rstate)]
            selected = [[s["candidates"][k]["original_cif_hash"] for k in s["order"]] for s in (lstate, rstate)]
            row = dict(comparison=f"{a} - {b}", seed=seed, raw_cif_multiset_match=pools[0] == pools[1],
                       selected_a=len(selected[0]), selected_b=len(selected[1]),
                       intersection=len(set(selected[0]) & set(selected[1])),
                       same_selected_multiset=Counter(selected[0]) == Counter(selected[1]),
                       same_selected_order=selected[0] == selected[1])
            for key in delta:
                diff = left[key] - right[key]
                diff = 0 if abs(diff) < 1e-12 else diff
                delta[key].append(diff)
                row[key + "_delta"] = diff
            pair_rows.append(row)
            if b.startswith("R-"):
                attempts = lambda s: [(c["batch"], c["attempt"], c["original_cif_hash"], c["dispatch_seed"])
                                      for c in s["candidates"].values()]
                random_rows.append({**row, "same_ordered_attempt_cif_and_seed": attempts(lstate) == attempts(rstate),
                                    "selection_source": selection[b, seed]})
        for metric, differences in delta.items():
            pair_summary.append(dict(comparison=f"{a} - {b}", metric=metric, n=len(differences),
                                     mean_delta=statistics.mean(differences) if differences else None,
                                     wins=sum(x > 0 for x in differences), ties=differences.count(0),
                                     losses=sum(x < 0 for x in differences)))
    csv_write(OUT / "data/paired_differences.csv", pair_rows)
    csv_write(OUT / "data/paired_summary.csv", pair_summary)
    csv_write(OUT / "data/random_pool_audit.csv", random_rows)
    terminal = [x for x in cand_rows if x["slot"] is not None]
    by_scope = {"original_v2": [x for x in terminal if x["method"] in OLD_METHODS], "all_methods": terminal}
    tallies, cluster_rows, funnels = {}, [], []
    for scope, rows in by_scope.items():
        credits = [x for x in rows if x["mattersim_operational_credit"]]
        clusters = cluster(credits, conf, scope)
        cluster_rows.extend(clusters)
        joint = [x for x in rows if x["mattersim_hull_pass"] is True and x["mattersim_k_pass"] is True]
        novel = [x for x in joint if x["mattersim_novelty"] is True]
        levels = {"terminal": rows, "valid_eos": [x for x in rows if x["mattersim_eos_valid"]],
                  "hull_pass": [x for x in rows if x["mattersim_hull_pass"] is True],
                  "k_pass": [x for x in rows if x["mattersim_eos_valid"] and x["mattersim_k_pass"] is True],
                  "joint_pass": joint, "novel_joint": novel, "operational_credit": credits,
                  "conservative_credit": [x for x in rows if x["mattersim_conservative_credit"]]}
        for stage, members in levels.items():
            funnels.append(dict(scope=scope, stage=stage, trajectory_slots=len(members),
                                exact_original_cif_hashes=len({x["original_cif_sha256"] for x in members})))
        tallies[scope] = dict(terminal=len(rows), credits=len(credits),
                              credited_systems=dict(Counter(x["chemical_system"] for x in credits)),
                              exact_credited_original_cifs=len({x["original_cif_sha256"] for x in credits}),
                              distinct_relaxed_structure_clusters=len({x["pooled_cluster"] for x in clusters}),
                              conservative_confirmed=fraction(rows, "mattersim_conservative_credit"),
                              conservative_status=dict(Counter(x["mattersim_conservative_status"] for x in credits)),
                              operational_credit_missing_subsystems=dict(Counter(x["mattersim_missing_subsystems"] for x in credits)),
                              failed_or_missing_references_on_credits=dict(Counter(x["mattersim_failed_or_missing_references"] for x in credits)))
    csv_write(OUT / "data/credited_structure_clusters.csv", cluster_rows)
    csv_write(OUT / "figures/plotting_data/physics_funnel_counts.csv", funnels)
    seen = set()
    pairing_data = []
    for row in terminal:
        check(row["chgnet_compatible_protocol"] == row["mattersim_compatible_protocol"], "incompatible paired protocol")
        for prop, key in (("hull", "hull"), ("bulk", "bulk")):
            x, y = (number(row[f"{b}_{key}"]) for b in ("chgnet", "mattersim"))
            identity = (prop, row["original_cif_sha256"], row["chgnet_compatible_protocol"],
                        row["chgnet_reference_sha256"], row["mattersim_reference_sha256"],
                        row["chgnet_weight_sha256"], row["mattersim_weight_sha256"])
            if (x is None or y is None or identity in seen or
                    prop == "bulk" and not (row["chgnet_eos_valid"] and row["mattersim_eos_valid"])):
                continue
            seen.add(identity)
            pairing_data.append(dict(property=prop, chgnet=x, mattersim=y, label=row["label"], slot=row["slot"],
                                     formula=row["formula"], chemical_system=row["chemical_system"], original_cif_sha256=identity[1],
                                     protocol=identity[2], chgnet_reference_sha256=identity[3], mattersim_reference_sha256=identity[4],
                                     chgnet_weight_sha256=identity[5], mattersim_weight_sha256=identity[6],
                                     chgnet_source=row["chgnet_evidence_source"], mattersim_source=row["mattersim_evidence_source"]))
    csv_write(OUT / "figures/plotting_data/cross_backend_pairs.csv", pairing_data)
    stats = {}
    for method in METHODS:
        rs = [row for row in scored.values() if row["method"] == method]
        stats[method] = dict(n=len(rs), sunp=statistics.mean(row["sunp"] for row in rs) if rs else None,
                             hits=sum(row["sunp"] for row in rs) if rs else None,
                             nauc=statistics.mean(row["nauc"] for row in rs) if rs else None)
    save(OUT / "audit/statistics.json", dict(status_counts=dict(Counter(x["status"] for x in result)),
                                       methods=stats, discoveries=tallies, matcher=conf,
                                       checkpoints={g: sorted({x["checkpoint_sha256"] for x in cand_rows if x["generator"] == g})
                                                    for g in ("mattergen", "chemeleon")},
                                       exact_match_pairs_by_property=dict(Counter(x["property"] for x in pairing_data)),
                                       manifest_diffs=manifest_diffs, issues=issues))
    save(OUT / "audit/source_manifest.json", SOURCES)
    print(json.dumps(dict(scored=len(scored), methods=stats, discoveries=tallies,
                          issues=issues, manifest_diffs=manifest_diffs), indent=2))


if __name__ == "__main__":
    main()
