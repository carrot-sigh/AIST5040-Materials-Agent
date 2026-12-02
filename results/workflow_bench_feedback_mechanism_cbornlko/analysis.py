"""Paired descriptive endpoints. The engineering fixtures never enter this table."""
import csv
from pathlib import Path
from study import BASE, DESIGN, load, save

def output_csv(path,rows):
    if rows:
        with path.open("w",newline="") as out:
            w=csv.DictWriter(out,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

def call_cost(calls):
    fields=("input_tokens","output_tokens","cached_input_tokens","reasoning_output_tokens")
    tokens={}
    for key in fields:
        known=[c["token_fields"][key] for c in calls if c.get("token_fields") and c["token_fields"].get(key) is not None]
        tokens[key]={"observed_sum":sum(known) if known else None,"records":len(known)}
    return {"calls":len(calls),"elapsed_seconds":sum(c.get("elapsed_seconds",0) for c in calls),
            "tokens":tokens,
            "billed_price":None,"underlying_api_requests":None}

def score_issues(row,axis,report_path):
    report=load(report_path) if report_path.is_file() else {}
    local={f["occurrence_id"]:f["original_cif_sha256"] for f in report.get("candidate_findings",[])}
    items=set()
    for issue in row.get(axis,[]):
        field=issue["field"]
        if field.startswith("claims/") and field.split("/")[1].isdigit():
            claim=report["claims"][int(field.split("/")[1])]
            subject=",".join(local.get(s,s) for s in claim["subject_refs"])
            field="/".join(("claims",claim["predicate"],claim["claim_scope"],subject))
        items.add((issue["code"],field))
    return items

def decision_content(path):
    if not path.is_file():
        return None
    rep=load(path)
    # Only author-selected scientific content. Occurrence links stay in the full reports.
    import json
    trace=path.parent/"trace.jsonl"
    occurrences={}
    if trace.is_file():
        for line in trace.read_text().splitlines():
            event=json.loads(line)
            data=(event.get("receipt",{}).get("data") or {})
            if data.get("kind")=="archive_evidence":
                occurrences.update({f["occurrence_id"]:(f["original_cif_sha256"],f["measurements"][0]["backend"])
                                    for f in data["visible_findings"]})
                break
    claims=[]
    for c in rep["claims"]:
        subjects=[occurrences.get(s,(s,None))[0] for s in c["subject_refs"]]
        claims.append({"predicate":c["predicate"],"scope":c["claim_scope"],"subjects":subjects,"verdict":c["verdict"],
                       "value":c["value"]})
    return {"assessment":rep["archive_assessment"],"claims":sorted(claims,key=lambda c:json.dumps(c,sort_keys=True)),
            "candidates":[{"cif":f["original_cif_sha256"],"slot":f["slot"],"credit":f["discovery_credited"],
                "flags":[f[k] for k in ("stability","stiffness","novelty","uniqueness")],
                "measurements":[[m[k] for k in ("physical_input_sha256","backend","stage","name","unit","value","availability","reason_code")]
                                for m in f["measurements"]]} for f in rep["candidate_findings"]],
            "limitations":[d["code"] for d in rep["limitations"]],
            "missingness":[[d["name"],d["reason_code"]] for d in rep["missingness"]]}

def attribution(folder,baseline,revised):
    arm=revised["condition"]
    if not (baseline["scorable"] and revised["scorable"] and revised.get("reached_checkpoint")):
        return {"classifications":[],"reason":"no_evaluable_revision"}
    f,b=folder/"F",folder/arm
    before,after=(decision_content(p/"report.json") for p in (f,b))
    category=[]
    delta={}
    for key in ("science_issues","contract_issues"):
        old,new=score_issues(baseline,key,f/"report.json"),score_issues(revised,key,b/"report.json")
        delta[key]={"resolved":sorted(old-new),"introduced":sorted(new-old)}
    # An absent report gives no evidence of a factual correction. Check missing workflow actions separately.
    if before is not None and after is not None and delta["science_issues"]["resolved"]:
        if before!=after:
            category.append("1_scientific_fact_or_evidence_correction")
        else:
            category.append("3_contract_or_reference_only")
    if before is None and after is not None:
        import json
        trace=f/"trace.jsonl"
        attempted=any(e.get("tool")=="build_report" for e in
                      (json.loads(l) for l in trace.read_text().splitlines())) if trace.is_file() else False
        category.append("3_corrected_plan_or_report_expression" if attempted else "2_necessary_report_action_completed")
    if delta["contract_issues"]["resolved"] and not category:
        category.append("3_contract_or_reference_only")
    if ((after is not None and before is not None and any(item["introduced"] for item in delta.values()))
        or (before is not None and after is None)
        or any(baseline.get(k) is True and revised.get(k) is False for k in ("scientific","contract","strict"))):
        category.append("5_new_error")
    if not category:
        category.append("4_no_effective_improvement")
    import json
    receipt_evidence=None
    lines=(b/"trace.jsonl").read_text().splitlines()
    for line in lines:
        event=json.loads(line)
        obs=event.get("receipt",{}).get("data") or {}
        if obs.get("kind")=="archive_evidence":
            receipt_evidence={"operation":event["operation_id"],"step":event["step_id"],
                "offered":[{"cif":x["original_cif_sha256"],"credit":x["discovery_credited"],
                            "backend":x["measurements"][0]["backend"],
                            "eos":[[m["value"],m["unit"],m["availability"],m["reason_code"]] for m in x["measurements"] if m["stage"]=="eos"]}
                           for x in obs["visible_findings"]]}
            break
    return {"classifications":category,"mode":revised.get("revision"),"changes":delta,
            "actual_packet_delivered_to_extra_model":receipt_evidence if arm=="R" else None,
            "before":before,"after":after,"initial_plan":str((f/"initial_plan.json").relative_to(folder.parent)),
            "after_trace":str((b/"trace.jsonl").relative_to(folder.parent)),
            "checkpoint":str((b/"checkpoint.json").relative_to(folder.parent)),
            "feedback_delivered":arm=="R","strict_before":baseline.get("strict"),"strict_after":revised.get("strict"),
            "interpretation":"Use actual receipt, changed field/action and grade; disclosure alone establishes no causal benefit."}

def summarize(folder):
    rows=load(folder/"results.json")
    ledger=folder/"calls/ledger.json"
    attempts=load(ledger) if ledger.is_file() else []
    byid={c["call_id"]:c for c in attempts}
    assert len(byid)==len(attempts)<=18
    summaries={}
    table=[]
    for method in ("F","B","R","Rules"):
        group=[r for r in rows if r["condition"]==method]
        science=group and [r for r in group if r.get("scientific") is not None]
        contract=[r for r in group if r.get("contract") is not None]
        scored=[r for r in group if r.get("strict") is not None]
        logical=[byid[c] for r in group for c in r.get("logical_calls",[]) if c in byid]
        summaries[method]={"planned":len(group),"executed":sum(r["logical_execute"] for r in group),"scorable_strict":len(scored),
           "scientific":[sum(r["scientific"] for r in science),len(science)],
           "contract":[sum(r["contract"] for r in contract),len(contract)],
           "strict":[sum(r["strict"] for r in scored),len(scored)],"logical_model_cost":call_cost(logical),
           "logical_science":{k:sum(r.get("ledger",{}).get(k,0) for r in group) for k in ("generation","single_point","chgnet","mattersim")}}
        for r in group:
            table.append({k:r.get(k) for k in ("case","condition","public_id","status","scorable","logical_execute",
                      "scientific","contract","strict","revision","error","shared_initial_call_id")})
    comparisons=[]
    revisions=[]
    for mid,*_ in DESIGN:
        obs={r["condition"]:r for r in rows if r["case"]==mid}
        for arm in ("B","R"):
            revisions.append({"case":mid,"condition":arm,**attribution(folder/mid,obs["F"],obs[arm])})
        for control in ("B","F"):
            a,b=obs["R"],obs[control]
            valid=bool(a.get("reached_checkpoint") and b.get("reached_checkpoint") and a["scorable"] and b["scorable"])
            comparisons.append({"case":mid,"contrast":"R-"+control,"valid_pair":valid,
                                **{key+"_difference":int(a[key])-int(b[key]) if valid and a[key] is not None and b[key] is not None else None
                                   for key in ("strict","scientific","contract")}})
    result={"protocol":"feedback_supplement_v1","conditions":summaries,"paired":comparisons,"revision_evidence":revisions,
            "global_actual_cost":call_cost(attempts),"actual_new_physical":{k:0 for k in ("generation","spe","chgnet","mattersim","gpu")},
            "limitation":"Six archive cases, shared initial decisions; no statistical independence or old-to-new SAR contrast."}
    save(folder/"summary.json",result)
    output_csv(folder/"outcomes.csv",table)
    output_csv(folder/"paired.csv",comparisons)

