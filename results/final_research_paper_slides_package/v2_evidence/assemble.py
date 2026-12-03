"""Assemble exact evidence locators, run portable quality checks, and archive."""
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import zipfile

from PIL import Image

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
AUDIT=OUT/"audit"
DATA=OUT/"data"
ORIG="results/codex_made_plus_v2/run_5voKGNpX"
EXT="results/codex_made_plus_v2_extension/terminal_medium_v22/prep_etvxjigu"
WF="results/workflow_bench_step2_candidate_Wy0R7VS9"
FB="results/workflow_bench_feedback_mechanism_cbornlko/experiment"
PILOT="results/codex_materials_multigenerator/run_sh8n4MNC"
ORACLE="results/pool_diagnosis/20261202_sh8n4MNC"
RUNTIME="src/materials_agent/search/runtime.py"
REWARD="src/materials_agent/evaluation/v3/search_reward.py"


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer=csv.DictWriter(file,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence():
    stats=read_json(AUDIT/"statistics.json")
    h=read_json(AUDIT/"historical_statistics.json")
    scale=read_json(AUDIT/"budget50_snapshot.json")
    one=stats["discoveries"]["original_v2"]
    all_=stats["discoveries"]["all_methods"]
    claims=[
        ("C01","All 45 budget-16 paths score. The original contributes 25 and the extension 20.",ORIG+"/protocol_frozen.json; "+EXT+"/budget16/results.csv","frozen allocations; source column and verified receipt links","data/results_normalized.csv","recomputed","Five reused development IDs."),
        ("C02","M3 leads terminal count with 13 hits and mean 2.60; M8 leads nAUC at 0.2191.",ORIG+"/method_results.csv; "+EXT+"/budget16/results.csv","method groups M3 and M8","data/main_comparison.csv","recomputed","Different endpoints; observed methods and seeds."),
        ("C03","The original Skill contrast M5−M4 is +0.40 operational credits and +0.0412 nAUC.",ORIG+"/method_results.csv","pair method=M5 and M4 by seed","data/paired_summary.csv","paired descriptive","5 pairs; policies can generate different CIFs."),
        ("C04","M8−M5 is −0.20 operational credits and +0.0029 nAUC.",ORIG+"/method_results.csv; "+EXT+"/budget16/results.csv","pair M8 and M5 by seed; Task source index","data/paired_differences.csv","paired descriptive","Revised guidance was informed by V2 evidence; differences are small and mixed."),
        ("C05","MatterGen ranking wins all five matched random-selector contrasts and produces 12 versus 3 credits.",ORIG+"/method_results.csv; "+EXT+"/budget16/results.csv","M1 and R-MG; actual attempts and selected sets","data/random_pool_audit.csv","exact archived pool contrast","CIF intersections range from 2 to 7. The evaluated sets differ."),
        ("C06","Chemeleon selectors have zero credits on both sides and evaluate the same per-seed sets in different orders.",ORIG+"/method_results.csv; "+EXT+"/budget16/results.csv","M2 and R-CH; same_selected_multiset and same_selected_order","data/random_pool_audit.csv","exact archived pool contrast","Shows no yield difference from reordering these available candidates."),
        ("C07","Adapted M7 scores 2.00 and 0.1882; M8−M7 is +0.20 and +0.0309.",EXT+"/budget16/results.csv; "+EXT+"/scheduler_config.json","M7/M8 scored rows, native/model effort fields","data/paired_summary.csv","system comparison","Harness and provider route differ. M7 is not a reproduction of original MADE."),
        ("C08",f"All methods have {all_['terminal']} independent post-seal observations and {all_['credits']} operational credits; 77 pass local hull and 360 pass modulus.",ORIG+"/terminal_integrity.json; "+EXT+"/budget16/results.csv","verified terminal receipts and the plots' counting unit","figures/plotting_data/physics_funnel_counts.csv","recomputed candidate observations","Trajectory slots permit repeated hashes across methods; the pooled count is not a structure count."),
        ("C09","Phase 8 verified means: Random 2.60, LinUCB 3.60, Prior 3.80, Direct diagnostic 1.50 (4 verified seeds).","results/phase8_report_assets/formal_results.csv","method, seed, evaluation_status and related oracle receipt","data/original_search_results.csv","recomputed receipts","Use common pairs for contrasts; One failed Direct request and ten unscheduled rows have missing endpoints."),
        ("C10","Frozen workflow SAR is Rules 12/12, One-Shot 6/12 and Agent 6/12.",WF+"/formal_summary.json; "+WF+"/formal_evidence_verification.json","results[].artifacts/grade.json and environment/execution validity","data/workflow_results.csv","36 cross-checked grades","The observed Agent paths did not use a new post-plan revision."),
        ("C11","Strict feedback success is 3/6 in F and B, 6/6 in R and Rules.",FB+"/outcomes.csv; "+FB+"/execution_verification.json","case × condition; supplement_grade records; shared-initial and input checks","data/feedback_results.csv","24 cross-checked grades","Purposive archive cases, no new physics and no claim of live search benefit."),
        ("C12","Controlled R corrected scientific judgments in M1, M3 and M5; R versus B is 3 wins and 3 ties.",FB+"/paired.csv; "+FB+"/HANDOFF.md","contrast R-B, outcome and report change for M1/M3/M5","data/feedback_paired_differences.csv","paired controlled reveal","Only the specified observations at selected checkpoints were changed."),
        ("C13","@16 limits are 64/64/16/16 in Al–B–C and B–N–V.",ORIG+"/protocol_frozen.json; "+EXT+"/scheduler_config.json","limits; systems; phases.16","protocol_matrix.csv","source and ledger verified","Charges are logical quotas, not counts of successful measurements."),
        ("C14","The physical gate uses signed hull < 0.10 eV/atom and Birch–Murnaghan K > 200 GPa.","benchmark/phase4-v2/frozen/benchmark.json; src/materials_agent/evaluation/v3/eos.py","physical.eos; V2 objective identity; frozen endpoint functions","method/scientific_objective.md","frozen definition","Each backend uses its own reference energies."),
        ("C15","Sealed original CIFs are independently evaluated by MatterSim in purchased order.",ORIG+"/verify_final_evidence.py; materials_codex/experiment_scheduler_v2_2_terminal/science.py","seal.order, exact CIF and receipt hash identity, charged ledger, terminal embargo","data/results_normalized.csv","source and each receipt chain verified","Validation is MLIP-based; the word independent refers to backend and search visibility."),
        ("C16","nAUC@16 uses cumulative operational credits divided by 136, with unused slots retaining prior credits.",RUNTIME,"aggregate(rows, slots); discovery_curve loop and fixed-size normalization","figures/plotting_data/discovery_curve_slots.csv","frozen function and archive checked","One credit per qualifying cluster, at its qualifying slot."),
        ("C17","M8 seed 79601 returns to Chemeleon batch 37, evaluates c037_006 and earns the slot-8 operational credit.",EXT+"/budget16/M8-79601/events.jsonl; "+EXT+"/budget16/M8-79601/science/evidence/mattersim/c037_006.json","events 92, 132, 164, 204; original CIF hash and MatterSim slot 8","figures/plotting_data/agent_trajectory_case.csv","direct event and receipt chain","Temporal order; causal effect of feedback or Skill text untested."),
        ("C18","An earlier ranked-outside-Top-4 purchase is observed, and M4 c003_010 loses the stability gate between backends.",ORIG+"/decision_traces.json; "+ORIG+"/episodes/M4-79601/evidence/mattersim/c003_010.json","M4-79601 purchases[4] original rank 13; slot 1 case for different failure CIF","method/agent_tools_and_skills.md","case-level trace and receipt","The ranking example and instability example are different choices."),
        ("C19","There are 583 compatible hull pairs, with 118 CHGNet-only passes; there are 554 observed paired EOS values.",ORIG+"/terminal_integrity.json; "+EXT+"/budget16/results.csv","per-row original CIF hash; joined CHGNet/MatterSim receipt and reference identifiers","data/cross_backend_agreement.csv","exact-digest observed pairs","Selection bias. Panels use first compatible measured pair per original input and identity."),
        ("C20",f"Original V2's {one['credits']} operational credits are all B–N–V. They represent {one['exact_credited_original_cifs']} original hashes and {one['distinct_relaxed_structure_clusters']} pooled relaxed clusters. Zero conservative credits.",ORIG+"/candidate_evidence.json; src/materials_agent/evaluation/v3/discovery_pilot.py; "+REWARD,"candidate endpoints, registry credit, failed_or_missing_references, classify_near_hull","data/credited_structure_clusters.csv","receipt audit and CPU matcher","Ten required reference entries failed or are missing for credited rows. Pooled matcher count is descriptive."),
        ("C21",f"@50 has {scale['states'].get('COMPLETED_AND_VERIFIED',0)}/45 verified endpoints in the separate captured snapshot.",EXT+"/budget50/results.csv","snapshot digest and individually verified completed receipt hashes","data/budget50_snapshot_separate.csv","read-only provisional snapshot","Coverage varies by method. Nothing from @50 enters @16 analysis."),
        ("C22","The five scored M7 trajectories account for 183 private Responses requests and 10,245,183 reported input tokens.",EXT+"/budget16/M7-79601/status.json; "+EXT+"/budget16/M7-79605/status.json","all five M7 cost receipts and model_request counts; standalone smoke not included","data/cost_and_budget.csv","actual logs and counters","Cached input is included in input; API and native accounting differ."),
        ("C23","The earlier live dual-generator pilot had zero operational credits in ten terminal evaluations; the finite-pool oracle found zero joint passes in 37 valid inputs.",PILOT+"/results.csv; "+ORACLE+"/diagnosis_summary.md","main M1–M5 exclude smoke; diagnostic oracle funnel","data/multigenerator_pilot.csv","archived individual run and finite-pool diagnosis","Specific budget and chemistry. Does not identify the cause of every later non-hit."),
    ]
    records=[]
    manifests={**read_json(AUDIT/"source_manifest.json"),**read_json(AUDIT/"historical_source_manifest.json")}
    for stage_row in read_csv(OUT/"experiment_inventory.csv"):
        name=stage_row["configuration"]
        path=ROOT/name
        manifests.setdefault(name,{"sha256":digest(path),"bytes":path.stat().st_size})
    for id_,claim,sources,pointer,artifact,strength,qualification in claims:
        evidence_paths=sources.split("; ")
        hashes=[]
        for name in evidence_paths:
            if name==EXT+"/budget50/results.csv":
                hashes.append(scale["published_csv_sha256"])
                continue
            path=ROOT/name
            hashes.append(digest(path))
            manifests.setdefault(name,{"sha256":hashes[-1],"bytes":path.stat().st_size})
        records.append(dict(claim_id=id_,claim=claim,experiment=id_+" / "+evidence_paths[0].split("/")[1],
                            original_source=sources,locator=pointer,source_sha256="; ".join(hashes),
                            asset=artifact,strength=strength,qualification=qualification))
    write_csv(AUDIT/"claims_and_sources.csv",records)
    sections=["# Claim-to-evidence registry","",
              "The CSV contains full original paths, locator fields and SHA-256 digests. The table below links to the portable evidence.",
              "", "| ID | Claim | Evidence | Qualification |","|---|---|---|---|"]
    for r in records:
        sections.append(f"| {r['claim_id']} | {r['claim']} | [{r['strength']}](../{r['asset']}) | {r['qualification']} |")
    (AUDIT/"claims_and_sources.md").write_text("\n".join(sections)+"\n")
    p=OUT/"experiment_inventory.csv"
    rules=[
        ("materials_codex/multigenerator/backend.py","capabilities"),
        ("materials_codex/experiment_scheduler_v2_2_terminal/science.py","finalize"),
        ("src/materials_agent/evaluation/v3/discovery_pilot.py","classify_near_hull"),
        (RUNTIME,"aggregate"),(REWARD,"dual_endpoints"),
        ("workflow_bench/grading.py","grade"),
    ]
    snippets=[]
    for path,name in rules:
        text=(ROOT/path).read_text()
        entry=next(n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.FunctionDef) and n.name==name)
        chunk="\n".join(text.splitlines()[entry.lineno-1:entry.end_lineno])
        snippets.append(dict(source=path,start_line=entry.lineno,end_line=entry.end_lineno,sha256=digest(ROOT/path),
                             symbol=name,excerpt=chunk if len(chunk)<6000 else "\n".join(chunk.splitlines()[:30])+"\n# excerpt truncated"))
        manifests.setdefault(path, {"sha256":digest(ROOT/path),"bytes":(ROOT/path).stat().st_size})
    write_json(AUDIT/"scientific_source_excerpts.json",snippets)
    write_csv(AUDIT/"evidence_index.csv",
              [dict(source=path,bytes=attr["bytes"],sha256=attr["sha256"]) for path,attr in sorted(manifests.items())])
    return manifests


def validate(manifests):
    checks={}
    data=read_csv(DATA/"results_normalized.csv")
    assert len(data)==45 and len({(r["method"],r["seed"]) for r in data})==45
    assert all(r["status"]=="COMPLETED_AND_SCORED" and r["sunp"]==r["recorded_sunp"]
               and abs(float(r["nauc"])-float(r["recorded_nauc"]))<1e-12
               and r["conservative_confirmed"]=="0" for r in data)
    checks["verified_at16"]=len(data)
    assert not any("budget50" in row["source_state"] for row in data)
    scale=read_csv(DATA/"budget50_snapshot_separate.csv")
    assert len(scale)==45 and all(
        r["audit_status"]=="COMPLETED_AND_VERIFIED" or not (r["sunp"] or r["nauc"]) for r in scale)
    checks["budget50_snapshot_terminal_verified"]=sum(r["audit_status"]=="COMPLETED_AND_VERIFIED" for r in scale)
    cand=read_csv(DATA/"candidate_evidence_summary.csv")
    terminal=[c for c in cand if c["slot"]]
    assert len(terminal)==660
    assert sum(r["mattersim_k_pass"]=="True" for r in terminal)==360
    assert sum(r["mattersim_hull_pass"]=="True" for r in terminal)==77
    assert all(digest(ROOT/r["mattersim_evidence_source"])==r["mattersim_evidence_sha256"]
               and r["chgnet_compatible_protocol"]==r["mattersim_compatible_protocol"] for r in terminal)
    checks["compatible_terminal_observations"]=len(terminal)
    workflow=read_csv(DATA/"workflow_results.csv")
    feedback=read_csv(DATA/"feedback_results.csv")
    assert len(workflow)==36 and len(feedback)==24
    verified_controls=Counter(r["method"] for r in workflow if r["sar"]=="1")
    assert verified_controls=={"rules":12,"one-shot":6,"agent":6}
    checks["workflow_grades"]=len(workflow)
    checks["feedback_grades"]=len(feedback)
    figures=sorted((OUT/"figures").glob("*.png"))
    assert len(figures)==10
    dpi={}
    for png in figures:
        with Image.open(png) as image:
            assert min(image.size)>=1000 and image.info.get("dpi",(0,0))[0]>=299
            dpi[png.stem]=list(image.size)
            image.verify()
        assert png.with_suffix(".svg").read_text()[:200].find("<svg")>=0
        assert png.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    checks["illustration_pixels"]=dpi
    tex=(OUT/"tables/paper_tables.tex").read_text()
    assert tex.count(r"\begin{table}")==tex.count(r"\end{table}")==tex.count(r"\toprule")==4
    checks["main_latex_tables"]=4
    checks["latex_engine_validation"]="structural checks only; no TeX engine"
    bib=(OUT/"literature/references.bib").read_text()
    ids=re.findall(r"(?m)^@\w+\{([^,]+),",bib)
    assert len(set(ids))==len(ids)==9 and bib.count("{")==bib.count("}")
    checks["bibliography_entries"]=len(ids)
    for p in OUT.rglob("*.md"):
        for target in re.findall(r"\]\(([^ )]+)\)",p.read_text()):
            if target.startswith(("https://","http://","#")):
                continue
            assert (p.parent/target.split("#",1)[0]).exists(),f"{p.name}: {target}"
    checks["portable_markdown_links"]="verified"
    checks["original_paths_indexed"]=len(manifests)
    secret=re.compile(rb"(?i)(?:sk-(?:proj-|svcacct-)?[0-9a-zA-Z_-]{24,}|gh[pousr]_[0-9a-z]{32,}|-----BEGIN (?:OPENSSH|RSA|EC|DSA) PRIVATE KEY-----|Bearer [A-Za-z0-9_-]{32,})")
    allowed={".md",".csv",".json",".py",".svg",".pdf",".png",".tex",".bib",".log"}
    for path in OUT.rglob("*"):
        if not path.is_file() or path.suffix==".zip":
            continue
        assert path.suffix in allowed and path.name[0]!="." and path.suffix!=".pyc", path.name
        if path.suffix not in (".png",".pdf"):
            assert not secret.search(path.read_bytes()), f"potential credential pattern in {path.name}"
    checks["credential_scan"]="file allowlist and common secret formats checked; no credential sources in export"
    write_json(AUDIT/"quality_checks.json",checks)


def archive(manifests):
    destination=OUT/"paper_slides_evidence_bundle.zip"
    manifest=AUDIT/"snapshot_manifest.json"
    paths=[p for p in sorted(OUT.rglob("*")) if p.is_file() and p not in {manifest,destination}]
    write_json(manifest,dict(
        artifacts={p.relative_to(OUT).as_posix():{"sha256":digest(p),"bytes":p.stat().st_size} for p in paths},
        original_evidence_index="audit/evidence_index.csv", original_evidence_entries=len(manifests),
        active_scope="@50 CSV snapshot is separate; @16 archive immutable",
        sealed_at16_sources=[ORIG,EXT+"/budget16"]))
    with zipfile.ZipFile(destination,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
        for path in sorted([*paths,manifest]):
            bundle.write(path,path.relative_to(OUT).as_posix())
    with zipfile.ZipFile(destination) as bundle:
        assert bundle.testzip() is None
        assert len(bundle.namelist())==len(paths)+1
        archived=json.loads(bundle.read("audit/snapshot_manifest.json"))
        for name in bundle.namelist():
            assert not Path(name).is_absolute() and ".." not in Path(name).parts
            if name in archived["artifacts"]:
                assert hashlib.sha256(bundle.read(name)).hexdigest()==archived["artifacts"][name]["sha256"]
    print(f"Verified ZIP reopening and payload hashes, {destination.stat().st_size:,} bytes")


if __name__=="__main__":
    sources=evidence()
    validate(sources)
    archive(sources)
