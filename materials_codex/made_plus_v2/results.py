"""Report actual purchased inputs in seal order. Incomplete endpoints remain missing."""
import csv, json, statistics
from collections import Counter
from pathlib import Path
from scipy.stats import t
from materials_agent.search.runtime import aggregate
from materials_agent.search.crn_pool import sha
from materials_agent.search.journal import save
from .acquisition import geometry,Feature,rank
from .study import read

def csvout(p,rows,base):
    fields=list(base)+sorted(set().union(*(r.keys() for r in rows))-set(base))
    with p.open("w") as f:
        writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(rows)

def native_record(run,label):
    dest=run/"models"/label
    if not (dest/"events.jsonl").exists():return {},{}
    evidence=[];messages=[];actions=[];pending=None;last_usage=None;turns=0
    for i,line in enumerate((dest/"events.jsonl").open(),1):
        e=json.loads(line);p=e.get("params",{});kind=e.get("method")
        if kind=="thread/tokenUsage/updated":last_usage=p["tokenUsage"]["total"]
        if kind=="turn/started":turns+=1
        if kind!="item/completed":continue
        item=p["item"]
        if item["type"]=="agentMessage" and item.get("phase")!="final_answer":
            messages.append({"event":i,"text":item.get("text")})
        if item["type"]!="mcpToolCall":continue
        blocks=(item.get("result") or {}).get("content",[])
        try:r=json.loads(blocks[0]["text"]) if blocks else {}
        except (ValueError,KeyError):r={}
        tool=item["tool"];info={"event":i,"tool":tool,"status":r.get("status"),"reason":r.get("reason"),"args":item["arguments"]}
        actions.append(info)
        if r.get("status")!="ok":continue
        if pending and tool in ("generate","evaluate","seal"):
            evidence.append({**pending,"next_action":info,"ordered":item.get("startedAtMs",0)>=pending["end_ms"],
                "model_comments":[m for m in messages if pending["event"]<m["event"]<i]})
            pending=None
        if tool=="evaluate":
            pending={"event":i,"end_ms":item.get("completedAtMs",0),"receipt":r["data"].get("evidence_ref"),"remaining":16-r["ledger"]["chgnet"]}
    return {"actions":actions,"post_receipt":evidence,"reported_usage":last_usage,"model_identity":read(dest/"identity.json") if (dest/"identity.json").exists() else None,
            "status":read(dest/"status.json") if (dest/"status.json").exists() else None},{"outer_turns":turns,"tool_calls":len(actions),"usage":last_usage}

def audit_episode(run,label,s):
    home=run/"episodes"/label;by=s["candidates"];eligible={};used=[];screened=set();batches=[];choices=[];physical=[];terminal=[]
    for op in s["operations"]:
        if op["action"]=="generate" and op["status"]=="completed":
            batches.append(op["index"])
            for k,c in by.items():
                if c["batch"]==op["index"] and c["status"]=="eligible":eligible[k]=c
        if op["action"]=="spe" and op["status"]=="completed":screened.add(op["params"]["candidate_id"])
        if op["action"]=="chgnet":
            cid=op["params"]["candidate_id"]
            feats={k:Feature.from_candidate({**c,"spe":c.get("spe") if k in screened else None},geometry(home/"cifs"/(c["original_cif_hash"]+".cif"),c["original_cif_hash"])) for k,c in eligible.items()}
            available=[f for k,f in feats.items() if k not in used]
            ranks={p:1+[f.cid for f in rank(available,p,[feats[k] for k in used])].index(cid) for p in ("original","stability","pareto")}
            choices.append({"candidate":cid,"ranks":ranks,"earlier_batch":by[cid]["batch"]<batches[-1]})
            used.append(cid)
    if s["stage"]=="validated":
        assert read(home/"seal.json")["order"]==[[k,by[k]["original_cif_hash"]] for k in used]
        assert [o["params"]["candidate_id"] for o in s["operations"] if o["action"]=="mattersim"]==used
    for slot,cid in enumerate(used,1):
        c=by[cid];h=c["original_cif_hash"];p=home/"cifs"/(h+".cif");assert sha(p)==h
        evidence={"label":label,"slot":slot,"candidate":cid,"cif":h,"formula":c["formula"],"system":c["chemical_system"],"generator":c["generator_id"],"spe":c["spe"],"selection":choices[slot-1]}
        for b in ("chgnet","mattersim"):
            finding=c.get(b);evidence[b]=finding
            if c.get("raw_"+b):
                src=Path(c["raw_"+b]);rec=read(src)
                assert finding["evidence_ref"]==sha(src) and rec["row"]["original_cif_sha256"]==h and rec["proof"]["original_cif"]==h
                evidence[b+"_source"]=str(src.relative_to(run));evidence[b+"_protocol"]=rec["proof"]
                if b=="mattersim":terminal.append(rec["row"])
        physical.append(evidence)
    return physical,choices,terminal

def export(run):
    protocol=read(run/"protocol_frozen.json")
    table=[];allphys=[];traces={};curves=[];costs={};pairs={}
    for label,(method,seed) in protocol["allocations"].items():
        methodrow=dict(label=label,seed=seed,method=method,status="not_started",sunp16=None,nauc16=None)
        table.append(methodrow)
        state=run/"episodes"/label/"state.json";exitfile=run/"launch"/label/"exit.json"
        if not state.exists():
            if exitfile.exists():methodrow["status"]=read(exitfile)["status"]
            continue
        s=read(state);ph,choices,terminal=audit_episode(run,label,s);allphys+=ph
        done=s["stage"]=="validated" and len(terminal)==len(s["order"])
        status=read(exitfile) if exitfile.exists() else {}
        # A correctly sealed science trajectory remains distinguishable from a report/process failure.
        methodrow.update(status=status.get("status",s["stage"]),science_stage=s["stage"],scorable=done)
        metric=aggregate(terminal,16) if done else None
        if metric:
            methodrow.update(sunp16=metric["operational_sunp"],nauc16=metric["operational_nAUC"])
            for k in (2,4,8,16):
                curves.append(dict(label=label,seed=seed,method=method,slot=k,discoveries=metric["discovery_curve"][k-1]["operational_hits"]))
        cs=list(s["candidates"].values())
        methodrow.update(raw_cif=sum(bool(c["original_cif_hash"]) for c in cs),valid=sum(c["status"] in ("eligible","duplicate") for c in cs),
              unique=sum(c["status"]=="eligible" for c in cs),unique_formulae=len({c["formula"] for c in cs if c["status"]=="eligible"}),
              earlier_inventory=sum(c["earlier_batch"] for c in choices),chgnet_credits=sum(bool((c["chgnet"] or {}).get("discovery_credited")) for c in cs),
              independent_observed=len(terminal),wall_seconds=status.get("elapsed_seconds"))
        for k in ("near_hull_local","bulk_modulus","novel","unique"):
            vals=[(p.get("mattersim") or {}).get("criteria",{}).get(k) for p in ph]
            methodrow["ms_"+k+"_pass"]=sum(v=="pass" for v in vals);methodrow["ms_"+k+"_known"]=sum(v in ("pass","fail") for v in vals)
        methodrow["ms_joint_pass"]=sum(all((p.get("mattersim") or {}).get("criteria",{}).get(k)=="pass" for k in ("near_hull_local","bulk_modulus")) for p in ph)
        model,mc=native_record(run,label);generations=[o for o in s["operations"] if o["action"]=="generate"]
        lineage=[]
        for op in generations:
            q=op["params"]
            if q["generator_id"]=="chemeleon":
                from pymatgen.core import Composition
                lineage.append({"operation":op["index"],"requested_formula":q.get("formula"),"visible_broad_parents":[c["candidate_id"] for c in cs if c["batch"]<op["index"] and c["status"]=="eligible" and c["generator_id"]=="mattergen" and q.get("formula") and Composition(q["formula"]).reduced_composition==Composition(c["formula"]).reduced_composition]})
        gs=[o["params"]["generator_id"] for o in generations]
        methodrow["generator_switches"]=sum(a!=b for a,b in zip(gs,gs[1:]))
        methodrow["visible_formula_refinements"]=sum(bool(x["visible_broad_parents"]) for x in lineage)
        routing=state.parent/"routing.json"
        traces[label]={"purchases":choices,"target_lineage":lineage,"routing":read(routing) if routing.is_file() else None,"native":model or None,
                      "operation_state":str(state.relative_to(run))}
        costs[label]={"logical":s["ledger"],"dispatched":s["actual"],"exact_cache_hits":s["replay_hits"],"model":mc,"wall_seconds":status.get("elapsed_seconds")}
    csvout(run/"method_results.csv",table,["method","seed","status","sunp16","nauc16"])
    csvout(run/"discovery_curves.csv",curves,["method","seed","slot","discoveries"])
    save(run/"candidate_evidence.json",allphys);save(run/"decision_traces.json",traces)
    scores={(r["method"],r["seed"]):r for r in table if r["sunp16"] is not None}
    lines=["# Paired seed-level analysis",""]
    for baseline in ("M3","M4"):
        for metric in ("sunp16","nauc16"):
            ds=[(s,scores["M5",s][metric]-scores[baseline,s][metric]) for s in protocol["seeds"] if ("M5",s) in scores and (baseline,s) in scores]
            vals=[x[1] for x in ds];n=len(vals);mean=statistics.mean(vals) if n else None
            sd=statistics.stdev(vals) if n>=2 else None
            half=t.ppf(.975,n-1)*sd/n**.5 if n>=2 else None
            pairs[baseline,metric]=(mean,sd)
            lines.append(f"- M5 minus {baseline}, {metric}. Paired seeds and differences {ds}. Mean {mean}, sample SD {sd}, descriptive t interval {None if half is None else [mean-half,mean+half]}, W/T/L {sum(x>0 for x in vals)}/{sum(x==0 for x in vals)}/{sum(x<0 for x in vals)}.")
    (run/"paired_comparison.md").write_text("\n".join(lines)+"\n")
    stats={}
    for m in protocol["method_ids"]:
        rs=[r for r in table if r["method"]==m and r["sunp16"] is not None]
        stats[m]={"completed":len(rs),"mean_sunp":statistics.mean(r["sunp16"] for r in rs) if rs else None,"mean_nauc":statistics.mean(r["nauc16"] for r in rs) if rs else None}
    logical=Counter();actual=Counter();tokens=Counter()
    for c in costs.values():
        logical.update(c["logical"]);actual.update(c["dispatched"]);tokens.update(c["model"].get("usage") or {})
    save(run/"cost_accounting.json",{"episodes":costs,"logical":dict(logical),"dispatched":dict(actual),"reported_tokens":dict(tokens),
         "cache_hits":sum(c["exact_cache_hits"] for c in costs.values()),"active_job_seconds":sum(c["wall_seconds"] or 0 for c in costs.values()),
         "actual_gpu_kernel_seconds":None,"pricing":None})
    save(run/"delivery.json",{"run_id":run.name,"formal_status":dict(Counter(r["status"] for r in table)),"scorable":len(scores),"method_summary":stats,
        "evidence_rows":len(allphys),"freeze_sha256":sha(run/"protocol_frozen.json"),"paired_unit":"seed","authorized_ceilings":[1600,1600,400,400]})
    return table

