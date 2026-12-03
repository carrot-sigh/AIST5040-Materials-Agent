"""Build manuscript tables, comparison summaries and the experiment inventory."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics as st

import numpy as np
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DATA = OUT / "data"
ORIG = "results/codex_made_plus_v2/run_5voKGNpX"
EXT = "results/codex_made_plus_v2_extension/terminal_medium_v22/prep_etvxjigu"
PH8 = "results/phase8_report_assets"
WB = "results/workflow_bench_step2_candidate_Wy0R7VS9"
FB = "results/workflow_bench_feedback_mechanism_cbornlko/experiment"
REPLAY = "results/codex_materials_agent_eval/run_3jyf3lmY"
COMPLEX = "results/codex_materials_complex_tasks/run_nCpb4BYY"
PILOT = "results/codex_materials_multigenerator/run_sh8n4MNC"
POOL = "results/pool_diagnosis/20261202_sh8n4MNC"
METHODS = {
    "M1": ("MatterGen deterministic", "MatterGen", "Frozen acquisition ranking"),
    "M2": ("Chemeleon deterministic", "Chemeleon", "Frozen acquisition ranking"),
    "M3": ("Deterministic hierarchy", "Both", "Rule-based feedback routing and ranking"),
    "M4": ("Codex, no Skill", "Both", "Native model selects generator and CIF"),
    "M5": ("Codex, original Skill", "Both", "Native model with original guidance"),
    "R-MG": ("MatterGen random", "MatterGen replay", "Uniform over available eligible CIFs"),
    "R-CH": ("Chemeleon random", "Chemeleon replay", "Uniform over available eligible CIFs"),
    "M7": ("MADE-style ReAct", "Both", "DSPy ReAct on private Responses API"),
    "M8": ("Codex, Skill v2.1", "Both", "Native model with versioned feedback guidance"),
}


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def write_csv(path, table):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(dict.fromkeys(key for r in table for key in r)))
        writer.writeheader()
        writer.writerows(table)


def table_markdown(headers, body):
    return "\n".join(("| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str,row)) + " |" for row in body)))


def tex(v):
    return str(v).replace("&",r"\&").replace("%",r"\%").replace("_",r"\_").replace("#",r"\#")


def table_tex(caption, label, headers, body, spec=None):
    spec = spec or "l" + "r" * (len(headers)-1)
    def line(row):
        return " & ".join(map(tex,row)) + r" \\"
    return "\n".join((r"\begin{table}[t]",r"\centering",r"\small",
                      r"\caption{" + caption + "}",r"\label{tab:" + label + "}",
                      r"\begin{tabular}{" + spec + "}",r"\toprule",line(headers),r"\midrule",
                      *(line(row) for row in body),r"\bottomrule",r"\end{tabular}",r"\end{table}"))


def fmt(val, decimals=4):
    return "NA" if val is None or val=="" else f"{float(val):.{decimals}f}"


def physics_statistics():
    candidates = read(DATA / "candidate_evidence_summary.csv")
    paired = read(OUT / "figures/plotting_data/cross_backend_pairs.csv")
    rows = []
    for prop, cutoff in (("hull",.10),("bulk",200)):
        for system in ("all","B-N-V","Al-B-C"):
            pair = [r for r in paired if r["property"]==prop and (system=="all" or r["chemical_system"]==system)]
            c, m = [np.array([float(r[key]) for r in pair]) for key in ("chgnet","mattersim")]
            c_pass = c<cutoff if prop=="hull" else c>cutoff
            m_pass = m<cutoff if prop=="hull" else m>cutoff
            rows.append(dict(property=prop,chemical_system=system,n=len(pair),
                             bias_ms_minus_chgnet=float(np.mean(m-c)),mae=float(np.mean(abs(m-c))),
                             pearson=float(np.corrcoef(c,m)[0,1]),spearman=float(spearmanr(c,m).statistic),
                             both_pass=int(sum(c_pass & m_pass)),chgnet_only=int(sum(c_pass & ~m_pass)),
                             mattersim_only=int(sum(~c_pass & m_pass)),neither=int(sum(~c_pass & ~m_pass))))
    write_csv(DATA / "cross_backend_agreement.csv",rows)
    funnel = []
    for method in METHODS:
        measured = [x for x in candidates if x["method"]==method and x["slot"]]
        both = lambda r, prefix: r[prefix+"_hull_pass"]=="True" and r[prefix+"_k_pass"]=="True"
        funnel.append(dict(method=method, n=len(measured),
                           chgnet_joint=sum(both(r,"chgnet") for r in measured),
                           mattersim_joint=sum(both(r,"mattersim") for r in measured),
                           both_joint=sum(both(r,"chgnet") and both(r,"mattersim") for r in measured),
                           chgnet_credited=sum(r["chgnet_operational_credit"]=="True" for r in measured),
                           retained_credits=sum(r["chgnet_operational_credit"]==r["mattersim_operational_credit"]=="True" for r in measured),
                           mattersim_credited=sum(r["mattersim_operational_credit"]=="True" for r in measured),
                           finite_mattersim_eos=sum(r["mattersim_eos_valid"]=="True" for r in measured)))
    write_csv(DATA / "transfer_by_method.csv",funnel)
    paths = defaultdict(Counter)
    formulae = defaultdict(set)
    for c in candidates:
        key=(c["method"],c["generator"])
        paths[key][c["buffer_status"]]+=1
        if c["buffer_status"]=="eligible":
            formulae[key].add((c["chemical_system"],c["formula"]))
    generation = []
    for (method, generator), counts in sorted(paths.items()):
        generation.append(dict(method=method,generator=generator,attempts=sum(counts.values()),
                               valid=counts["eligible"]+counts["duplicate"],unique_eligible=counts["eligible"],
                               duplicates=counts["duplicate"],other=sum(counts.values())-counts["eligible"]-counts["duplicate"],
                               distinct_eligible_formulas=len(formulae[method,generator]),
                               statuses=json.dumps(counts,sort_keys=True)))
    write_csv(DATA / "generator_yield.csv",generation)


def build_inventory(main, historical):
    phase = historical["Phase 8"]
    snapshot = json.loads((OUT/"audit/budget50_snapshot.json").read_text())
    n50 = snapshot["states"].get("COMPLETED_AND_VERIFIED",0)
    inventory = [
        ("A","Phase 8 frozen CRN","Does active selection improve discovery?","Random, LinUCB, Prior, Direct LLM diagnostic","77001–77005", "19/30 verified; 1 failed, 10 skipped", PH8+"/formal_results.csv","results/v36_crn_formal5"),
        ("A2","Physical signal and margin studies","How does CHGNet transfer to MatterSim?","Hull, force, margin; replay/audit","See candidate and trajectory locators","Completed audits on selected records","results/phase8_margin_audit/audit_summary.md","results/phase8_physical_signal_audit"),
        ("B","Frozen scientific workflow","Can plans meet evidence and acceptance requirements?","Rules; One-Shot; Agent","A1–A4, B1–B4, C1–C4","36/36 execution grades verified",WB+"/formal_summary.json",WB),
        ("C","Controlled feedback supplement","Does information improve a continuation beyond another inference call?","F initial, B extra without, R extra with, Rules","Cases M1–M6","24/24 grades verified",FB+"/summary.json",FB),
        ("D1","Codex-native MCP MVP","Can the client complete an auditable replay?","Codex native tools and archived replay","See delivery engineering/real-model receipts","Engineering and real-model replay evidence","results/codex_materials_agent_mvp/delivery.json","results/codex_materials_agent_mvp"),
        ("D2","Native Skill replay","Does Skill change search yield or tool costs?","Skill; no Skill; Direct port; LinUCB; Prior","76001–76002; four workflow tasks","10 search and 8 workflow rows archived",REPLAY+"/freeze_receipt.json",REPLAY),
        ("D3","Complex task suite","How do skills, guard-oriented baselines and difficulty interact?","Actual method IDs retained in data","Task and difficulty IDs in table","48 main executions plus 4 smoke rows; mixed task objectives",COMPLEX+"/freeze_receipt.json",COMPLEX),
        ("E","Live dual-generator pilot","Does exact-CIF feedback control improve tiny-budget yield?","Five pilot methods plus separate smoke","79212 main; 79211 smoke","5 main + 1 smoke archived and validated",PILOT+"/freeze.json",PILOT),
        ("E2","Fixed pool upper-bound diagnosis","Could any generated pilot input hit both thresholds?","Oracle over valid frozen CIFs","79212 only","37 valid inputs; completed diagnostic",POOL+"/input_identity.json",POOL),
        ("F","Original Codex-MADE+","Compare live deterministic and native control on matched seed IDs","M1–M5, as in V2","79601–79605","25/25 independently verified",ORIG+"/protocol_frozen.json",ORIG),
        ("G","V2.2 extension @16","Compare matched selectors, ReAct and revised Skill","R-MG, R-CH, M7, M8","79601–79605","20/20 independently verified",EXT+"/scheduler_config.json",EXT+"/budget16"),
        ("G0","Development and prepared integrations","Check launch, credentials, adaptation and Skill identity","ReAct repair, earlier @16/@50 preparations, private smoke","Smoke/fixture/plan only","Engineering evidence; no comparative scores","results/codex_made_react_m7_repair/20261202_v1/model_access_gate.json","results/codex_made_plus_v2_extension"),
        ("H","V2.2 budget scaling","Inspect separate longer-budget endpoint","Nine V2 methods","79601–79605",f"{n50}/45 independently verified in snapshot",EXT+"/scheduler_config.json",EXT+"/budget50"),
    ]
    fields=("stage","experiment","question","methods","unit_ids","status","configuration","source_directory")
    inventory=[dict(zip(fields,item)) for item in inventory]
    for entry in inventory:
        path=ROOT/entry["configuration"]
        entry["configuration_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    write_csv(OUT/"experiment_inventory.csv",inventory)
    protocol=[
        ("A","semantic config/CRN","MatterGen","CHGNet; separate MatterSim","Archived common-random-number streams","64 proposals/16 full slots; see run identity","LinUCB/Prior automated; Direct diagnostic budget per round","Operational at 16, nAUC"),
        ("B","frozen tasks A/B/C","Archived proposal fixtures","Recorded CHGNet/MatterSim","Frozen public task plus private deterministic grader","Task-dependent; no new calculation in replay","Typed plans; initial feedback and host branches distinguished","SAR"),
        ("C","matched checkpoints","Archived inputs","Existing authentic scientific receipts","Same initial plan and checkpoint; R reveals designated receipt","0 new physical calls","F 1 call, B/R 2 per condition with shared initial; Rules 0","Science/contract/strict"),
        ("D1–D3","replay/complex tasks","Archived MatterGen pools","Archived CHGNet/MatterSim","Task-level immutable sources","D2 search 32 draws, 8 full per backend; D3 per task","Native tools; archive-grounded scoring","Discovery @8 or SAR/constraint checks separately"),
        ("E","B–C–Ti; B–C–V","MatterGen + Chemeleon","CHGNet SPE/full; sealed MatterSim","Per-method live draws; chemistries fixed","8/7/2/2","One native outer turn where applicable","Operational @2, nAUC"),
        ("E2","Pilot pool only","Archived fixed CIFs","Compatible cache and fixed-pool MatterSim","Byte-hash lots; evaluated all valid stability rows","37 valid; conditional EOS","No Agent","Oracle upper bound"),
        ("F/G","Al–B–C; B–N–V","MatterGen and composition Chemeleon; exact digests in statistics","Frozen CHGNet SPE/relax/EOS; separate MatterSim","Backend-local frozen references; randomized selectors replay baseline pools","64/64/16/16","At most one native outer turn; M7 has iterative DSPy requests","Operational @16, nAUC and conservative bounds"),
        ("H","Al–B–C; B–N–V","Same family; pending methods do not earn scores","Same endpoint protocol with enlarged budget","@50-only immutable snapshot, per-trajectory receipts","200/200/50/50","Configured trajectory cap 7200 seconds","Operational @50, nAUC@50"),
    ]
    protocol_fields=("stage","space_or_task","generator","physics","references_or_matching","budget_gen_spe_chg_ms","decision_limits","metric")
    write_csv(OUT/"protocol_matrix.csv",[dict(zip(protocol_fields,row)) for row in protocol])


def main():
    traj=read(DATA/"results_normalized.csv")
    histories=json.loads((OUT/"audit/historical_statistics.json").read_text())
    pairs=read(DATA/"paired_summary.csv")
    physics_statistics()
    build_inventory(traj,histories)
    base=[r for r in traj if r["source_group"]=="original_v2"]
    extension=[r for r in traj if r["source_group"]=="extension"]
    write_csv(DATA/"v2_results.csv",base)
    write_csv(DATA/"v2_extension_results.csv",extension)
    cost_keys=("method","seed","status","generated_attempts","generated_actual","spe_slots","chgnet_slots","mattersim_slots","scientific_ledger_operations","agent_tool_calls","native_turns","private_api_requests","input_tokens","output_tokens","cached_input_tokens","exact_observation_replays","energy_cache_hits","reported_gpu_compute_seconds","wall_seconds","source_state","source_trace")
    write_csv(DATA/"cost_and_budget.csv",[{k:r.get(k) for k in cost_keys} for r in traj])
    score_rows=[]
    for method,(description,_,_) in METHODS.items():
        group=[r for r in traj if r["method"]==method and r["status"]=="COMPLETED_AND_SCORED"]
        data={key:[float(r[key]) for r in group] for key in ("sunp","nauc")}
        score_rows.append(dict(method=method,description=description,verified=len(group),expected=5,
                               sunp_mean=st.mean(data["sunp"]) if group else None,
                               sunp_total=sum(map(int,data["sunp"])) if group else None,
                               nauc_mean=st.mean(data["nauc"]) if group else None,
                               sunp_sd=st.stdev(data["sunp"]) if len(group)>1 else None,
                               nauc_sd=st.stdev(data["nauc"]) if len(group)>1 else None))
    write_csv(DATA/"main_comparison.csv",score_rows)
    settings=([("ID","Method","Generator","Controller / acquisition")],
              [(m,*detail) for m,detail in METHODS.items()])
    main_headers=("Method","Mean S.U.N.P.","Total hits","Mean nAUC","Valid seeds")
    main_results=[(r["method"],fmt(r["sunp_mean"],2),r["sunp_total"] if r["sunp_total"] is not None else "NA",
                   fmt(r["nauc_mean"]),f"{r['verified']}/{r['expected']}") for r in score_rows]
    paired=defaultdict(dict)
    for r in pairs: paired[r["comparison"]][r["metric"]]=r
    wtl=lambda r: "/".join(r[k] for k in ("wins","ties","losses"))
    contrasts=[(name,rs["sunp"]["n"],fmt(rs["sunp"]["mean_delta"],2),wtl(rs["sunp"]),
                fmt(rs["nauc"]["mean_delta"]),wtl(rs["nauc"])) for name,rs in paired.items()]
    hist_rows=[(family,method,f"{r['total']}/{r['n']}") for family in ("Workflow","Feedback") for method,r in histories[family].items()]
    specs=[
        ("method_configs","Scientific task and method configurations",
         "Method configurations. Shared caps are 64 draws, 64 single points, 16 CHGNet full and 16 terminal MatterSim evaluations.",
         settings[0][0],settings[1],r"llp{2.0cm}p{4.8cm}"),
        ("main_results","Main materials discovery results",
         "Verified development-seed results at budget 16. Hits are trajectory credits and the unit of replication is the seed.",
         main_headers,main_results,"lrrrr"),
        ("paired","Paired differences at budget 16",
         "Left-minus-right differences over jointly verified seeds. W/T/L is wins, ties and losses on the stated endpoint.",
         ("Contrast","Pairs","S.U.N.P. diff.","W/T/L","nAUC diff.","W/T/L"),contrasts,"lrrrrr"),
        ("workflows","Frozen workflow and controlled feedback",
         "Separate acceptance experiments. Workflow uses scientific acceptance rate. Feedback uses strict success.",
         ("Study","Condition","Accepted / scored"),hist_rows,"llr"),
    ]
    mdocs,tdocs=[],[]
    for label,title,caption,heads,body,align in specs:
        mdocs.append(f"## {title}\n\n"+caption+"\n\n"+table_markdown(heads,body))
        tdocs.append(table_tex(caption,label,heads,body,align))
    (OUT/"tables/paper_tables.md").write_text("# Manuscript tables\n\n"+"\n\n".join(mdocs)+"\n")
    (OUT/"tables/paper_tables.tex").write_text("% Preamble: \\usepackage{booktabs}\n\n"+"\n\n".join(tdocs)+"\n")
    supplement=[]
    for r in score_rows:
        supplement.append((r["method"],fmt(r["sunp_sd"],3),fmt(r["nauc_sd"]),r["verified"]))
    per=[(r["method"],r["seed"],r["sunp"] or "NA",fmt(r["nauc"]),r["conservative_confirmed"] or "NA",
          r["first_discovery_slot"] or "NA",r["mattersim_slots"] or "NA") for r in traj]
    tables=[table_tex("Sample standard deviations across the five development seeds.","seed_sd",
                      ("Method","S.U.N.P. SD","nAUC SD","Scored"),supplement)]
    for part,start in enumerate(range(0,len(per),15),1):
        tables.append(table_tex(f"Per-seed endpoints and terminal evaluation accounting, part {part}.",f"per_seed_{part}",
                                ("Method","Seed","Hits","nAUC","Conservative","First hit","MS slots"),per[start:start+15]))
    (OUT/"tables/supplementary_tables.tex").write_text("% Preamble: \\usepackage{booktabs}\n\n"+"\n\n".join(tables)+"\n")
    (OUT/"tables/supplementary_tables.md").write_text("# Supplementary tables\n\n"+table_markdown(
        ("Method","Seed","Hits","nAUC","Conservative","First hit","MS slots"),per)+"\n")


if __name__=="__main__":
    main()
