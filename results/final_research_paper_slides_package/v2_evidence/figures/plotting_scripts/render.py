"""Render the paper and slides asset suite using only the exported CSV files."""
from collections import defaultdict
import csv
import math
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"
DATA = FIG / "plotting_data"
RAW = ROOT / "data"
INK, MUTE, NAVY = "#15243b", "#4a5a71", "#26445b"
TEAL, GREEN, RED, GOLD = "#007c83", "#2d7254", "#b34b45", "#9c6613"
COLORS = {"M1":"#77796d", "M2":"#a0a9ac", "M3":"#234970", "M4":"#a34b45",
          "M5":"#a87616", "R-MG":"#7e678d", "R-CH":"#b890a0", "M7":"#547d60", "M8":"#008991"}
STYLES = {"M1":"--", "M2":"--", "M3":"-", "M4":":", "M5":"--",
          "R-MG":"-.", "R-CH":":", "M7":"-.", "M8":"-"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.labelcolor":INK,"text.color":INK,
                     "xtick.color":MUTE,"ytick.color":MUTE,"pdf.fonttype":42,"svg.fonttype":"none"})


def rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def csv_out(path, records):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save(fig, name):
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(FIG / f"{name}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=.16)
    plt.close(fig)


def graph_axes(title, subtitle):
    fig, ax = plt.subplots(figsize=(12.8, 6.3))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.03,.97,title,size=22,weight="bold",va="top")
    ax.text(.031,.896,subtitle,size=11.3,color=MUTE,va="top")
    return fig, ax


def box(ax, x, y, title, content, color=NAVY, width=.13):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x-width/2,y-.088),width,.176,boxstyle="round,pad=.01,rounding_size=.016",
                                fc="white",ec=color,lw=1.6))
    ax.text(x,y+.038,title,ha="center",va="center",size=10.9,weight="bold",color=color)
    ax.text(x,y-.031,content,ha="center",va="center",size=9.15,linespacing=1.36)


def arrow(ax, start, end, color=NAVY, curve=0):
    ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>",color=color,lw=1.38,
                shrinkA=0,shrinkB=0,connectionstyle=f"arc3,rad={curve}"))


def architecture():
    nodes = [
        (.12,.69,"Objective","Chemistry · stiffness\nnear-hull · novelty","environment"),
        (.36,.69,"Codex + Skill","Choose tool, budget,\nchemistry and CIF","agent"),
        (.61,.69,"Generators","MatterGen explores\nChemeleon refines ratios","environment"),
        (.86,.69,"Candidate Buffer","CIF hash · identity\nshared retained inventory","environment"),
        (.86,.30,"CHGNet SPE","Screen eligible CIFs\nand expose evidence","environment"),
        (.62,.30,"CHGNet full","Selected CIF · relax\nsigned hull · EOS","environment"),
        (.37,.30,"Irreversible seal","Freeze purchased CIFs\nand terminal order","boundary"),
        (.12,.30,"MatterSim","Re-evaluate original CIFs\ncredit qualifying clusters","boundary"),
    ]
    csv_out(DATA/"architecture.csv",[dict(x=x,y=y,title=t,description=d,control=c) for x,y,t,d,c in nodes])
    fig, ax = graph_axes("A budgeted discovery loop", "The policy chooses scientific actions. The environment charges slots, controls evidence and scores the sealed path.")
    palette = {"agent":TEAL,"environment":NAVY,"boundary":RED}
    for x,y,title,detail,control in nodes:
        box(ax,x,y,title,detail,palette[control],.18)
    for start,end in [((.221,.69),(.257,.69)),((.46,.69),(.508,.69)),((.71,.69),(.757,.69)),
                      ((.86,.587),(.86,.403)),((.756,.30),(.724,.30)),((.518,.30),(.474,.30)),
                      ((.267,.30),(.222,.30))]:
        arrow(ax,start,end)
    arrow(ax,(.59,.404),(.40,.588),TEAL,0)
    ax.text(.47,.49,"CHGNet feedback",color=TEAL,size=10.2,ha="center",va="bottom",rotation=-22)
    ax.text(.21,.105,"Red outline marks the seal boundary and terminal evaluation.",color=RED,size=10,ha="left")
    save(fig,"A_architecture")


def discovery():
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows(DATA / "discovery_curve_slots.csv"):
        groups[row["method"]][int(row["slot"])].append(float(row["operational_hits"]))
    series = [dict(method=method,slot=k,n=len(values),mean=st.mean(values),sample_sd=st.stdev(values) if len(values)>1 else "")
              for method in COLORS for k,values in sorted(groups[method].items())]
    csv_out(DATA/"discovery_curve_means.csv",series)
    for methods, name in ((("M3","M4","M5","M7","M8"),"B_discovery_curves"),
                          (tuple(COLORS),"B_discovery_curves_all")):
        fig, ax = plt.subplots(figsize=(12.3,6.1))
        fig.subplots_adjust(right=.82,top=.89)
        if len(methods)==5:
            m8=[row for row in series if row["method"]=="M8"]
            yy=np.array([row["mean"] for row in m8]); sd=np.array([row["sample_sd"] for row in m8])
            ax.fill_between(np.arange(17),np.maximum(yy-sd,0),yy+sd,step="post",color=TEAL,alpha=.13,label="M8 ± 1 sample SD")
        for method in methods:
            vals=[row["mean"] for row in series if row["method"]==method]
            if method == "R-CH" and groups["R-CH"]==groups["M2"]:
                ax.plot([],[],color=COLORS[method],ls=STYLES[method],label="R-CH (overlaps M2)")
                continue
            ax.step(range(17),vals,where="post",lw=2.6 if method in ("M3","M8") else 1.9,
                    color=COLORS[method],linestyle=STYLES[method],label=method)
        ax.set(xlim=(0,16),ylim=(-.055,3.6),xlabel="Full-evaluation slot in sealed search order",
               ylabel="Mean cumulative MatterSim credits",xticks=range(0,17,2))
        ax.set_title("Independent discovery across the evaluation budget",loc="left",size=17,weight="bold",pad=17)
        ax.grid(axis="y",color="#e2e8ee")
        ax.legend(bbox_to_anchor=(1.02,1),loc="upper left",frameon=False,fontsize=10.6)
        save(fig,name)


def funnel():
    table = {r["stage"]:r for r in rows(DATA/"physics_funnel_counts.csv") if r["scope"]=="all_methods"}
    stages=("terminal","valid_eos","k_pass","hull_pass","joint_pass","novel_joint","operational_credit","conservative_credit")
    names=("Terminal attempts","Valid EOS","Bulk modulus > 200 GPa","Signed local hull < 0.10 eV/atom",
           "Both property gates","Both gates + novelty","Operational cluster credit","Conservative credit")
    count=np.array([int(table[k]["trajectory_slots"]) for k in stages])
    fig,ax=plt.subplots(figsize=(11.8,6.2))
    y=np.arange(len(stages))
    ax.barh(y,count,color=["#bbc8d4","#8aa0b6","#517697","#517697",TEAL,TEAL,GREEN,RED],height=.63)
    ax.set(yticks=y,yticklabels=names,xlim=(0,814),xlabel="Trajectory-slot observations")
    ax.invert_yaxis()
    for i,n in enumerate(count):
        ax.text(n+11,i,f"{n}  ({n/count[0]:.1%})",va="center",weight="bold")
    ax.set_title("The stability gate is more selective",loc="left",size=18,weight="bold",pad=18)
    ax.grid(axis="x",color="#ecf1f4")
    ax.set_axisbelow(True)
    save(fig,"C_physics_funnel")


def physics_plot():
    data=rows(DATA/"cross_backend_pairs.csv")
    specs=[("hull",.10,"Signed local hull (eV/atom)"),
           ("bulk",200,"EOS bulk modulus (GPa)")]
    for selected,name in ((specs,"D_chgnet_vs_mattersim"),([specs[0]],"D_hull_slide"),([specs[1]],"D_bulk_slide")):
        fig,axs=plt.subplots(1,len(selected),figsize=(6.15*len(selected),5.35),squeeze=False)
        for ax,(prop,threshold,label) in zip(axs[0],selected):
            subset=[r for r in data if r["property"]==prop]
            x=np.array([float(r["chgnet"]) for r in subset]); y=np.array([float(r["mattersim"]) for r in subset])
            low,high=min(x.min(),y.min()),max(x.max(),y.max()); margin=(high-low)*.037
            ax.plot([low,high],[low,high],color="#7c8b98",lw=1,ls=":",label="Identity")
            ax.axvline(threshold,color=RED,alpha=.8,ls="--",lw=1)
            ax.axhline(threshold,color=RED,alpha=.8,ls="--",lw=1,label="Property threshold")
            is_bnv=np.array([r["chemical_system"]=="B-N-V" for r in subset])
            for mask,color,system in ((~is_bnv,"#8090a0","Al–B–C"),(is_bnv,TEAL,"B–N–V")):
                ax.scatter(x[mask],y[mask],s=14,c=color,alpha=.59,edgecolor="none",label=system)
            ax.set(xlim=(low-margin,high+margin),ylim=(low-margin,high+margin),aspect="equal",
                   xlabel=f"CHGNet {label}",ylabel=f"MatterSim {label}")
            ax.set_title(f"{label}\n{len(subset)} compatible CIF pairs",loc="left",weight="bold")
            ax.legend(fontsize=8.5,frameon=False,loc="upper left")
        fig.tight_layout(w_pad=3)
        save(fig,name)


def ablation():
    pairs=rows(RAW/"paired_differences.csv")
    contrasts=list(dict.fromkeys(x["comparison"] for x in pairs))
    detail=[]
    for contrast in contrasts:
        for metric in ("sunp","nauc"):
            d=[float(r[metric+"_delta"]) for r in pairs if r["comparison"]==contrast]
            mean=st.mean(d)
            sd=st.stdev(d) if len(d)>1 else 0
            half=float(t.ppf(.975,len(d)-1))*sd/math.sqrt(len(d)) if len(d)>1 else 0
            detail.append(dict(comparison=contrast,metric=metric,n=len(d),mean=mean,sample_sd=sd,
                               descriptive_95_t_low=mean-half,descriptive_95_t_high=mean+half))
    csv_out(DATA/"paired_uncertainty.csv",detail)
    fig,axs=plt.subplots(1,2,figsize=(12.4,5.5),sharey=True)
    yt=np.arange(len(contrasts))
    for ax,metric,label in zip(axs,("sunp","nauc"),("Difference in operational S.U.N.P.","Difference in nAUC")):
        dd=[r for r in detail if r["metric"]==metric]
        ax.axvline(0,color="#9ca9b6",lw=1)
        for i,d in enumerate(dd):
            mean=d["mean"]
            ax.errorbar(mean,i,xerr=[[mean-d["descriptive_95_t_low"]],[d["descriptive_95_t_high"]-mean]],
                        fmt="o",color=TEAL if mean>0 else NAVY,capsize=3)
            dx=[float(row[metric+"_delta"]) for row in pairs if row["comparison"]==d["comparison"]]
            ax.scatter(dx,np.linspace(i-.13,i+.13,len(dx)),c="#667f8e",alpha=.55,s=8,zorder=2)
        ax.set(yticks=yt,yticklabels=contrasts,xlabel=label)
        ax.grid(axis="y",color="#f0f2f5")
    axs[0].invert_yaxis()
    fig.suptitle("Paired contrasts on common completed seeds",size=17,weight="bold",x=.13,ha="left")
    fig.tight_layout(rect=(0,0,1,.94))
    save(fig,"E_method_ablation")


def evolution():
    items=[
        (.15,.65,"A · Search","Phase 8 · fixed-budget\nCRN search and MLIP transfer","data/original_search_results.csv"),
        (.39,.65,"B · Workflows","Frozen reports and\nscientific acceptance","data/workflow_results.csv"),
        (.63,.65,"C · Feedback","Controlled information\nat matched checkpoints","data/feedback_results.csv"),
        (.87,.65,"D · Native tools","Codex MCP tools and\nSkill/no-Skill replay","data/codex_replay_search.csv"),
        (.15,.28,"E · Dual gen.","Shared buffer and\nlive artifact-level audit","data/multigenerator_pilot.csv"),
        (.39,.28,"F · Original V2","Live, independent @16\nvalidation and sealing","data/v2_results.csv"),
        (.63,.28,"G · Extension","Matched random, ReAct\nand revised Skill @16","data/v2_extension_results.csv"),
        (.87,.28,"H · Scaling","Separate @50 snapshot\ncoverage varies by method","data/budget50_snapshot_separate.csv"),
    ]
    csv_out(DATA/"research_evolution.csv",[dict(x=x,y=y,title=t,description=d,source=s) for x,y,t,d,s in items])
    fig,ax=graph_axes("Research evolution", "The archived studies answer different questions. Keep workflow acceptance, physical yield and scaling on their own denominators.")
    for x,y,title,desc,_ in items:
        box(ax,x,y,title,desc,RED if title.startswith("H") else NAVY,.17)
    for y in (.65,.28):
        for x in (.15,.39,.63):
            arrow(ax,(x+.096,y),(x+.144,y))
    ax.plot([.866,.866,.15],[.538,.462,.462],lw=1.25,color=NAVY)
    arrow(ax,(.15,.462),(.15,.385))
    save(fig,"F_research_evolution")


def trajectory():
    traces=rows(RAW/"agent_tool_evidence.csv")
    record={int(r["event"]):r for r in traces if r["method"]=="M8" and r["seed"]=="79601"}
    cs={r["candidate_id"]:r for r in rows(RAW/"candidate_evidence_summary.csv") if r["label"]=="M8-79601"}
    chosen=[92,132,164,204]
    candidate=cs[record[204]["candidate_id"]]
    seal=next(r for r in record.values() if r["tool"]=="seal" and r["status"]=="ok")
    evidence=[]
    for i in chosen:
        e=record[i]
        evidence.append(dict(step=e["tool"],event=i,source=e["source"],candidate=e["candidate_id"],
                             generator=e["generator"],formula=e["formula"],attempts=e["attempts"],
                             eligible_in_receipt=e["eligible_in_receipt"],batch=e["batch"],
                             hull=e["hull_chgnet"],bulk=e["k_chgnet"],original_cif_sha256=""))
    evidence.extend([dict(step="seal",event=seal["event"],source=seal["source"],candidate="",generator="",formula="",
                          attempts="",eligible_in_receipt="",batch="",hull="",bulk="",original_cif_sha256=""),
                     dict(step="terminal_slot_8",event="",source=candidate["mattersim_evidence_source"],
                          candidate=candidate["candidate_id"],generator=candidate["generator"],formula=candidate["formula"],
                          attempts="",eligible_in_receipt="",batch=candidate["batch"],hull=candidate["mattersim_hull"],
                          bulk=candidate["mattersim_bulk"],original_cif_sha256=candidate["original_cif_sha256"])])
    csv_out(DATA/"agent_trajectory_case.csv",evidence)
    first=record[92]; follow=record[132]
    def pair(row, h, k):
        return f"h={float(row[h]):.4f} eV/atom\nK={float(row[k]):.1f} GPa"
    boxes=[(.16,.66,"Search receipt",f"{first['candidate_id']}\n"+pair(first,"hull_chgnet","k_chgnet")),
           (.50,.66,"Agent changes generator",f"Chemeleon · {follow['formula']}\n{follow['attempts']} draws, {follow['eligible_in_receipt']} eligible"),
           (.84,.66,"Agent retains alternatives","Later MatterGen batch\nInventory remains available"),
           (.84,.27,"Agent returns to batch 37",f"{candidate['candidate_id']} at slot 8\n"+pair(record[204],"hull_chgnet","k_chgnet")),
           (.50,.27,"Seal","Freeze original CIFs\nand their evaluation order"),
           (.16,.27,"Independent result",pair(candidate,"mattersim_hull","mattersim_bulk")+"\nOperational credit")]
    fig,ax=graph_axes("One recorded M8 search path", "Seed 79601. The sequence shows decisions after receipts. It does not identify the counterfactual action without feedback.")
    for i,(x,y,title,label) in enumerate(boxes):
        box(ax,x,y,title,label,RED if i>=4 else TEAL if i in (1,2,3) else NAVY,.25)
    for start,end in [((.298,.66),(.362,.66)),((.637,.66),(.702,.66)),((.84,.555),(.84,.375)),
                      ((.702,.27),(.638,.27)),((.363,.27),(.299,.27))]:
        arrow(ax,start,end)
    save(fig,"G_agent_trajectory")


if __name__=="__main__":
    architecture()
    discovery()
    funnel()
    physics_plot()
    ablation()
    evolution()
    trajectory()
