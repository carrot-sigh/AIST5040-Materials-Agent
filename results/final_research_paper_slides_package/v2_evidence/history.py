"""Read-only verification of the historical experiments and a separate @50 snapshot."""
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import io
import csv
import json
import math
from pathlib import Path
import statistics

from extract import (ROOT, OUT, OLD, EXT, RANDOM, SOURCES, aggregate, read, source,
                     sha, rel, check, csv_read, csv_write, save, OLD_METHODS)

RESULTS = ROOT / "results"
PHASE8 = RESULTS / "phase8_report_assets/formal_results.csv"
WORK = RESULTS / "workflow_bench_step2_candidate_Wy0R7VS9"
FEEDBACK = RESULTS / "workflow_bench_feedback_mechanism_cbornlko/experiment"
REPLAY = RESULTS / "codex_materials_agent_eval/run_3jyf3lmY"
COMPLEX = RESULTS / "codex_materials_complex_tasks/run_nCpb4BYY"
PILOT = RESULTS / "codex_materials_multigenerator/run_sh8n4MNC"
ORACLE = RESULTS / "pool_diagnosis/20261202_sh8n4MNC"


def csv_data(name, rows):
    csv_write(OUT / f"data/{name}.csv", rows)


def historical_search():
    normalized = []
    for record in csv_read(PHASE8):
        run = RESULTS / record["run"] / f"seed{record['seed']}" / record["method"]
        row = {**record, "source": rel(PHASE8), "oracle_receipt": None}
        state = record["evaluation_status"]
        if state != "completed":
            status = "FAILED" if record["search_status"] == "failed" else "SKIPPED" if state in ("ineligible", "not_scheduled") else "INCOMPLETE"
            row.update(audit_status=status,
                       recomputed_sunp=None, recomputed_nauc=None)
        else:
            receipt_path = run / "oracle-receipt.json"
            receipt = read(receipt_path)
            for name, digest in receipt.items():
                check(sha(run / name) == digest, f"Phase 8 oracle hash {name}")
            data = [d for name in sorted(receipt) if name.startswith("final/") for d in read(run / name)]
            score = aggregate(data, 16)
            ok = (score["operational_sunp"] == int(record["mattersim_sunp_at_16"])
                  and math.isclose(score["operational_nAUC"], float(record["mattersim_nauc"]), abs_tol=1e-12))
            row.update(audit_status="COMPLETED_AND_VERIFIED" if ok else "COMPLETED_BUT_UNVERIFIED",
                       recomputed_sunp=score["operational_sunp"], recomputed_nauc=score["operational_nAUC"],
                       actual_terminal_slots=score["attempted_slots"], conservative_confirmed=score["conservative_confirmed"],
                       unresolved_clusters=score["unresolved_potential_hits"], oracle_receipt=rel(receipt_path))
        normalized.append(row)
    csv_data("original_search_results", normalized)
    return normalized


def workflow_results():
    ref = WORK / "formal_summary.json"
    saved = read(ref)["results"]
    rows = []
    for result in saved:
        method, task = result["method"], result["task"]
        path = Path(result["artifacts"])
        check((WORK / "formal_results").resolve() in path.resolve().parents, "workflow execution path")
        mark = read(path / "grade.json")
        check(mark["execution_valid"] and mark["environment_valid"]
              and mark["sar"] == result["sar"] == int(mark["scientific_accepted"])
              and bool(mark["sar"]) == all(c["passed"] for c in mark["checks"]), "workflow grade mismatch")
        rows.append(dict(method=method, task=task, stratum=result["stratum"], mode=result["mode"],
                         status="COMPLETED_AND_VERIFIED", sar=mark["sar"],
                         failed_checks="|".join(x["check_id"] + ":" + x["reason_code"] for x in mark["checks"] if not x["passed"]),
                         decisions=result["outer_decisions"], tool_calls=result["tool_calls"],
                         input_tokens=result["input_tokens"], output_tokens=result["output_tokens"],
                         cached_input_tokens=result["cached_input_tokens"], wall_seconds=result["elapsed_seconds"],
                         observed_revision=result["interactions"]["observed_revision_using_new_feedback"],
                         source=rel(path / "grade.json"), archive_summary=rel(ref)))
    csv_data("workflow_results", rows)
    return rows


def feedback_results():
    output = []
    for row in csv_read(FEEDBACK / "outcomes.csv"):
        location = FEEDBACK / row["case"] / row["condition"] / "supplement_grade.json"
        grade = read(location)
        for key in ("scientific", "contract", "strict"):
            value = row[key] in ("True", "true", "1")
            check(str(row[key]).lower() in ("true", "false", "0", "1") and value == grade[key],
                  f"controlled feedback {key}")
        check(grade["strict"] == (grade["scientific"] and grade["contract"]), "controlled strict grade")
        output.append({**row, "source_grade": rel(location), "science_issues": "|".join(map(str, grade["science_issues"])),
                       "contract_issues": "|".join(map(str, grade["contract_issues"]))})
    csv_data("feedback_results", output)
    csv_data("feedback_paired_differences", csv_read(FEEDBACK / "paired.csv"))
    return output


def budget50():
    from materials_codex.experiment_scheduler_v2_2_terminal.science import finalize
    path = EXT / "budget50/results.csv"
    contents = path.read_bytes()
    snapshot = datetime.now().astimezone().isoformat(timespec="seconds")
    csv_digest = hashlib.sha256(contents).hexdigest()
    observed = []
    for r in csv.DictReader(io.StringIO(contents.decode())):
        label = f"{r['method']}-{r['seed']}"
        job = EXT / "budget50" / label
        # Freeze eligibility at the CSV read. Only published, completed immutable jobs are recomputed.
        row = dict(method=r["method"], seed=int(r["seed"]), published_state=r["state"],
                   audit_status=r["state"], sunp=None, nauc=None, verified_source=None,
                   verified_sha256=None, error=None, snapshot=snapshot, published_source=rel(path),
                   published_csv_sha256=csv_digest)
        if r["state"] == "COMPLETED":
            try:
                science = job / "science"
                verified = job / "verified.json"
                status = json.loads((job / "status.json").read_bytes())
                data = verified.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                receipt = json.loads(data)
                check(status["state"] == "COMPLETED" and status["verified_sha256"] == digest, "lifecycle receipt")
                score = finalize(science, 50, r["method"], int(r["seed"]))
                check(all(receipt[k] == v for k, v in score.items()), "stored 50-slot scientific receipt")
                check(int(r["sunp"]) == score["sunp"] and math.isclose(float(r["nauc"]), score["nauc"], abs_tol=1e-12),
                      "published 50-slot score")
                row.update(sunp=score["sunp"], nauc=score["nauc"], audit_status="COMPLETED_AND_VERIFIED",
                           verified_source=rel(verified), verified_sha256=digest, state_sha256=receipt["state_sha256"],
                           seal_sha256=receipt["seal_sha256"], selected_slots=len(receipt["evidence"]))
            except (ValueError, TypeError, KeyError, OSError, AssertionError) as error:
                row.update(audit_status="COMPLETED_BUT_UNVERIFIED", error=type(error).__name__ + ": " + str(error))
        observed.append(row)
    csv_data("budget50_snapshot_separate", observed)
    save(OUT / "audit/budget50_snapshot.json",
         dict(observed_at=snapshot, published_csv_sha256=csv_digest,
              states=dict(Counter(x["audit_status"] for x in observed)), published_source=rel(path)))
    return observed


def paired_summary(name, groups):
    rows = []
    for group, values in groups.items():
        metric, a, b = group
        ds = [left - right for left, right in values]
        check(bool(ds), "empty paired group")
        rows.append(dict(experiment=name, metric=metric, left=a, right=b, n=len(ds), mean_delta=statistics.mean(ds),
                         wins=sum(x > 0 for x in ds), ties=sum(x == 0 for x in ds), losses=sum(x < 0 for x in ds)))
    return rows


def main():
    a = historical_search()
    b = workflow_results()
    c = feedback_results()
    d = budget50()
    for name, path in (
        ("codex_replay_search", REPLAY / "search_results.csv"), ("codex_skill_workflow", REPLAY / "workflow_results.csv"),
        ("codex_complex_tasks", COMPLEX / "results.csv"), ("multigenerator_pilot", PILOT / "results.csv"),
        ("legacy_hull_margin", RESULTS / "phase8_margin_audit/margin_retention.csv"),
        ("legacy_phase8_candidate_pairs", RESULTS / "phase8_margin_audit/candidate_pairs.csv"),
        ("legacy_physical_inputs", RESULTS / "phase8_physical_signal_audit/physical_inputs.csv"),
        ("legacy_margin_reward_ab", RESULTS / "phase8_margin_ab_dev/paired_results.csv"),
        ("pilot_fixed_pool_oracle", ORACLE / "oracle_eval.csv"),
        ("legacy_physical_signal", RESULTS / "phase8_physical_signal_audit/signal_concordance.csv"),
    ):
        rows = [{**x, "source": rel(path)} for x in csv_read(path)]
        csv_data(name, rows)
    pilot_source = PILOT / "candidate_evidence.json"
    pilot_rows = []
    for x in read(pilot_source):
        if not (x["chgnet"] and x["mattersim"]):
            continue
        check(x["cif_sha256"] == x["chgnet"]["cif_sha256"] == x["mattersim"]["cif_sha256"],
              "dual-generator pilot CIF mismatch")
        row = {k: x[k] for k in ("method", "candidate", "generator", "seed", "cif_sha256", "formula", "system")}
        row.update(spe_hull=(x["spe"] or {}).get("spe_signed_hull_distance_ev_atom"), scope="smoke" if x["method"]=="smoke" else "pilot",
                   source=rel(pilot_source))
        for backend in ("chgnet", "mattersim"):
            f=x[backend]
            row.update({f"{backend}_hull":f["relaxed_hull"]["value"],f"{backend}_bulk":f["bulk_modulus"]["value"],
                        f"{backend}_operational":f["discovery_credited"],f"{backend}_evidence_sha256":f["evidence_ref"]})
        pilot_rows.append(row)
    csv_data("multigenerator_pilot_physics", pilot_rows)
    for path in (ROOT / "README.md", ROOT / "workflow_bench/README.md",
                 ROOT / "materials_codex/multigenerator/README.md", ROOT / "materials_codex/made_plus_v2/README.md",
                 RESULTS / "codex_materials_agent_mvp/HANDOFF.md", REPLAY / "freeze_receipt.json",
                 COMPLEX / "freeze_receipt.json", PILOT / "freeze.json", PILOT / "protocol.json",
                 WORK / "freeze_receipt.json", WORK / "formal_evidence_verification.json",
                 FEEDBACK / "freeze_receipt.json", FEEDBACK / "execution_verification.json", FEEDBACK / "summary.json",
                 ORACLE / "input_identity.json", ORACLE / "diagnosis_summary.md",
                 RESULTS / "phase8_margin_audit/audit_summary.md", RESULTS / "phase8_physical_signal_audit/audit_summary.md",
                 RESULTS / "phase8_margin_ab_dev/ab_report.md",
                 RESULTS / "phase7_development_v1/REPORT.md", RESULTS / "phase77_qualification/REPORT.md",
                 RESULTS / "benchmark_v31_20261127_final/summary_v31.json", RESULTS / "exp006_20261128/summary.json",
                 RESULTS / "workflow_bench_step2_claim_audit_4srPRdoX/audit_conclusion.md",
                 RESULTS / "codex_skill_self_improvement/20261202_materials_discovery_v2/summary.md"):
        source(path)
    out = []
    search = {(x["method"], x["seed"]): x for x in a if x["audit_status"] == "COMPLETED_AND_VERIFIED"}
    controls = ("random", "linucb", "non_llm_prior", "direct_llm_diagnostic")
    for i, left in enumerate(controls):
        for right in controls[i + 1:]:
            group = {}
            for key in ("recomputed_sunp", "recomputed_nauc"):
                group[key, left, right] = [(search[left, seed][key], search[right, seed][key])
                                           for method, seed in search if method == left and (right, seed) in search]
            out.extend(paired_summary("Phase 8",group))
    tasks = {(x["method"], x["task"]):x["sar"] for x in b}
    methods = list(dict.fromkeys(x["method"] for x in b))
    for i,left in enumerate(methods):
        for right in methods[i+1:]:
            group = {("SAR",left,right): [(tasks[left, task],tasks[right,task])
                                          for m,task in tasks if m == left and (right,task) in tasks]}
            out.extend(paired_summary("Frozen workflow",group))
    csv_data("historical_paired_comparisons",out)
    stage_summary = {}
    for name, rows, method_key, status_key, value in (
        ("Phase 8",a,"method","audit_status","recomputed_sunp"), ("Workflow",b,"method","status","sar"),
        ("Feedback",c,"condition","status","strict"), ("Budget 50 snapshot",d,"method","audit_status","sunp")
    ):
        s = {}
        for method in dict.fromkeys(row[method_key] for row in rows):
            group = [row for row in rows if row[method_key] == method]
            scores = [row.get(value) for row in group if row.get(value) is not None]
            if name == "Feedback":
                scores = [int(str(v).lower() in ("true","1")) for v in scores]
            s[method] = dict(n=len(scores), total=sum(scores) if scores else None, mean=statistics.mean(scores) if scores else None,
                             states=dict(Counter(row[status_key] for row in group)))
        stage_summary[name] = s
    save(OUT / "audit/historical_statistics.json",stage_summary)
    save(OUT / "audit/historical_source_manifest.json", SOURCES)
    print(json.dumps(stage_summary,indent=2))


if __name__ == "__main__":
    main()
