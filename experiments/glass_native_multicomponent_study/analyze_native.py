"""CPU-only attempt-joined SUN analysis. Uses only existing scores and manifests."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

OUT = Path(__file__).resolve().parent
ARMS = ("base","grpo")
GROUPS = ("Unary","Binary","Ternary","Quaternary","Five or more","Unknown")
FAMILIES = {"Oxides":"O","Nitrides":"N","Carbides":"C","Borides":"B"}
COMPONENTS = ("novel","stable","unique","sun")

def group(row):
    return GROUPS[min(row["element_count"]-1,4)] if row.get("element_count") else "Unknown"

def compounds(row):
    es = (row.get("elements") or "").split("-")
    if len(es) == 1 and not es[0]:
        return {"Unknown"}
    return {k for k,e in FAMILIES.items() if e in es and len(es)>1} or {"Other"}

def dump(path, rows, header=None):
    fields = header or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer=csv.DictWriter(file,fields)
        writer.writeheader()
        writer.writerows(rows)

def rows_from(job):
    from monty.serialization import loadfn
    from ase.io import read as read_atoms

    rows = json.loads((job/"attempts.json").read_text())
    assert [row["attempt_index"] for row in rows] == list(range(len(rows)))
    source=job/"samples.extxyz"
    structures=read_atoms(source,index=":",format="extxyz") if source.stat().st_size else []
    ordered=[row["attempt_index"] for row in rows if row["valid"]]
    assert [int(atoms.info["sample_index"]) for atoms in structures] == ordered
    report=json.loads((job/"evaluation/summary.json").read_text())
    assert report["attempted"] == len(rows)
    assert report["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    p=job/"evaluation/detailed_metrics.json"
    detail=loadfn(p) if p.exists() else {"benchmark_input_index":[]}
    idx=[int(i) for i in detail["benchmark_input_index"]]
    assert len(idx)==len(set(idx))==report["scored"]
    assert all(0<=i<len(ordered) for i in idx)
    for row in rows:
        row["scored"]=False
        row["scope"]=job.parent.parent.name
        for n in (*COMPONENTS,"hull_ev_atom","reference_system_explored"):
            row[n]=None
        row["complexity"]=group(row)
        row["families"]=";".join(sorted(compounds(row)))
        if row.get("cif"):
            cif=job/row["cif"]
            assert hashlib.sha256(cif.read_bytes()).hexdigest()==row["cif_sha256"]
            row["cif"]=str(cif.relative_to(OUT))
    for j,i in enumerate(idx):
        row=rows[ordered[i]]
        row.update(scored=True,novel=bool(detail["novel"][j]),stable=bool(detail["stable"][j]),
                   unique=bool(detail["unique"][j]),sun=bool(detail["novel_unique_stable"][j]),
                   hull_ev_atom=float(detail["energy_above_hull_per_atom"][j]),
                   reference_system_explored=(bool(detail["is_explored"][j]) if "is_explored" in detail else None))
        assert math.isfinite(row["hull_ev_atom"])
        assert row["stable"]==(row["hull_ev_atom"]<=.1)
        assert row["sun"]==(row["novel"] and row["stable"] and row["unique"])
    assert sum(r["sun"] is True for r in rows)==report["sun_count"]
    return rows

def summarize(group_rows, n_all):
    n=len(group_rows)
    scored=sum(r["scored"] for r in group_rows)
    counts=dict(attempts_all=n_all,group_attempts=n,valid=sum(r["valid"] for r in group_rows),scored=scored,
                physically_unscored=n-scored)
    for k in COMPONENTS:
        kcount=sum(r[k] is True for r in group_rows)
        counts[k]=kcount
        counts[f"{k}_among_scored"]=kcount/scored if scored else None
        counts[f"{k}_among_group"]=kcount/n if n else None
        counts[f"{k}_per_100_attempts"]=100*kcount/n_all
    counts["group_share"]=n/n_all
    return counts

def compare(stats,seeds):
    from scipy.stats import t
    pairs=[]
    for view,group_name in sorted({(r["view"],r["group"]) for r in stats}):
        lookup={(r["arm"],r["seed"]):r for r in stats if (r["view"],r["group"])==(view,group_name)}
        for measure in ("group_share","sun_among_group","sun_per_100_attempts",*(f"{c}_among_scored" for c in COMPONENTS)):
            deltas=[]
            for seed in seeds:
                l,r=(lookup[arm,seed][measure] for arm in ARMS)
                delta=None if l is None or r is None else r-l
                pairs.append(dict(view=view,group=group_name,measure=measure,seed=seed,base=l,grpo=r,delta=delta))
                if delta is not None: deltas.append(delta)
            n=len(deltas)
            m=mean(deltas) if n else None
            w=float(t.ppf(.975,n-1))*stdev(deltas)/math.sqrt(n) if n>1 else None
            pairs.append(dict(view=view,group=group_name,measure=measure,seed="paired_mean",delta=m,n_pairs=n,
                              lo95=m-w if w is not None else None,hi95=m+w if w is not None else None))
        for seed in seeds:
            l,r=(lookup[arm,seed] for arm in ARMS)
            q0,q1=l["sun_among_group"],r["sun_among_group"]
            p0,p1=l["group_share"],r["group_share"]
            usable=q0 is not None and q1 is not None
            pairs.append(dict(view=view,group=group_name,measure="sun_yield_decomposition_per_100",seed=seed,
                              delta=r["sun_per_100_attempts"]-l["sun_per_100_attempts"],
                              mixture_term=100*(p1-p0)*(q1+q0)/2 if usable else None,
                              within_group_term=100*(q1-q0)*(p1+p0)/2 if usable else None))
    return pairs

def figures(stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    overall={(r["arm"],r["view"],r["group"]):r for r in stats if r["seed"]=="pooled"}
    for i,(field,label) in enumerate((("group_share","% of all generation attempts"),
                 ("sun_among_group","SUN % of generated group"),("sun_per_100_attempts","SUN per 100 total draws")),1):
        f,ax=plt.subplots(figsize=(7.2,3.6),layout="constrained")
        view_groups=GROUPS if field=="group_share" else GROUPS[:-1]
        for j,arm in enumerate(ARMS):
            x=[k+(j-.5)*.36 for k in range(len(view_groups))]
            vals=[overall[arm,"complexity",name][field] for name in view_groups]
            ax.bar(x,[0 if v is None else v*(1 if field.endswith("_attempts") else 100) for v in vals],.34,label=arm)
            for pos,val in zip(x,vals):
                if val is None:ax.annotate("NA",(pos,0),ha="center",xytext=(0,3),textcoords="offset points")
        ax.set_xticks(range(len(view_groups)),view_groups)
        ax.set_ylabel(label);ax.legend(frameon=False)
        f.savefig(OUT/"figures"/f"figure_{i}_native.pdf")
        plt.close(f)
    f,ax=plt.subplots(figsize=(6.8,3.6),layout="constrained")
    measures=("novel_among_scored","stable_among_group","unique_among_scored","sun_among_group")
    for j,arm in enumerate(ARMS):
        values=[overall[arm,"overall","all"][k] for k in measures]
        ax.bar([i+(j-.5)*.36 for i in range(4)],[100*v for v in values],.34,label=arm)
    ax.set_xticks(range(4),["Novel / scored","Stable / attempts","Unique / scored","SUN / attempts"])
    ax.set_ylabel("%");ax.legend(frameon=False)
    f.savefig(OUT/"figures"/"figure_4_native_components.pdf")
    plt.close(f)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("smoke","formal"))
    args=p.parse_args()
    plan=json.loads((OUT/"sampling_manifest.json").read_text())
    stage=plan[args.stage]
    home=OUT/args.stage
    receipt=json.loads((home/"complete.json").read_text())
    assert receipt["manifest_sha256"]==hashlib.sha256((OUT/"sampling_manifest.json").read_bytes()).hexdigest()
    samples=[]
    for seed in stage["seeds"]:
        pair=[rows_from(home/str(seed)/arm) for arm in ARMS]
        assert all(len(rs)==stage["attempts_per_arm_seed"] for rs in pair)
        assert [r["noise_sha256"] for r in pair[0]]==[r["noise_sha256"] for r in pair[1]]
        samples.extend(pair[0]+pair[1])
    dest=OUT if args.stage=="formal" else home
    stats=[]
    for arm in ARMS:
        for seed in (*stage["seeds"],"pooled"):
            sub=[r for r in samples if r["arm"]==arm and (seed=="pooled" or r["seed"]==seed)]
            specs=[("overall","all",sub),
                   ("complexity","Quaternary or above",[r for r in sub if group(r) in GROUPS[3:5]])]
            specs.extend(("complexity",k,[r for r in sub if group(r)==k]) for k in GROUPS)
            specs.extend(("family",k,[r for r in sub if k in compounds(r)])
                         for k in (*FAMILIES,"Other","Unknown"))
            specs.extend(("formula",k,[r for r in sub if r.get("formula")==k])
                         for k in sorted({r["formula"] for r in samples if r.get("formula")}))
            stats.extend(dict(arm=arm,seed=seed,view=v,group=k,**summarize(rs,len(sub))) for v,k,rs in specs)
    dump(dest/"generated_samples.csv",samples)
    dump(dest/"composition_breakdown.csv",[r for r in stats if r["view"] in ("complexity","family")])
    dump(dest/"sun_breakdown.csv",stats)
    dump(dest/"base_vs_grpo.csv",compare(stats,stage["seeds"]))
    if args.stage=="formal":
        figures(stats)

if __name__ == "__main__":
    main()
