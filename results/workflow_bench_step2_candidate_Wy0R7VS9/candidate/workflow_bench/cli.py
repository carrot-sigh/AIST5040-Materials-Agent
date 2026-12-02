"""Step 1A offline inventory, development verification and grading."""
import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import json
import os
import sys
import tempfile
import time
from unittest.mock import patch

from materials_agent.search.journal import digest,save
from . import contracts as c
from .archive import Archive,ArchiveError,BENCH,FORMAL,METHODS,MODE,PRESET,ROOT,SEEDS,load,require,sha,source
from .executor import Executor, initialize
from .grading import grade
from .rules import RuleBackend,assemble
from .tools import Session,publish_accepted_report

OUT=ROOT/"results/workflow_bench_step1a"
TASKS=Path(__file__).parent/"tasks/dev"
IDS=("A0","B0","C0")
SCENARIOS={"A0":(77001,False),"B0":(77002,True),"C0":(77001,False)}


def protected(*, exclude_results=("workflow_bench_step1a",)):
    roots=[ROOT/"src",ROOT/"scripts",ROOT/"tests",ROOT/"configs",ROOT/"benchmark",
           ROOT/"v35_overlay",ROOT/"v36_overlay",ROOT/"phase8_overlay"]
    roots.extend(p for p in (ROOT/"results").iterdir() if p.name not in exclude_results)
    paths=[p for p in ROOT.iterdir() if p.is_file() and not p.name.startswith(".env")]
    for root in roots:
        if root.is_file():
            paths.append(root)
        elif root.exists():
            for folder,dirs,files in os.walk(root):
                dirs[:]=[name for name in dirs if name not in {"seed78001","seed78002","seed78003","seed78004","seed78005",
                                                              "78001","78002","78003","78004","78005"}]
                paths.extend(Path(folder)/name for name in files)
    result={}
    for path in paths:
        st=path.lstat()
        result[str(path.relative_to(ROOT))]=[st.st_size,st.st_mtime_ns,st.st_ctime_ns]
    return result


@contextmanager
def compute_guard(destination):
    """The experiment fails if any guarded execution or MLIP entry point is invoked."""
    import torch
    from materials_agent.evaluation.v3 import pilot_v31
    attempts=[]
    active=True
    def deny(name):
        attempts.append(name)
        raise RuntimeError("offline_compute_guard:"+name)
    def hook(name,args):
        if active and name in ("subprocess.Popen","os.system","os.exec","os.posix_spawn","socket.connect",
                               "socket.getaddrinfo"):
            deny(name)
    sys.addaudithook(hook)
    active_temp=tempfile.tempdir
    tempfile.tempdir=str(destination)
    try:
        with ExitStack() as stack:
            for name,target in (("make_calculator","materials_agent.search.physics.make_calculator"),
                ("model_load","torch.load"),("torch_module","torch.nn.Module.__init__"),
                ("gpu_init","torch.cuda._lazy_init"),
                ("mattergen_generate","materials_agent.search.crn_physics.generate_conditioned"),
                ("physical_generate","materials_agent.search.physics.generate_conditioned")):
                stack.enter_context(patch(target,side_effect=lambda *a,name=name,**k:deny(name)))
            stack.enter_context(patch.object(pilot_v31,"make_calculator",side_effect=lambda *a,**k:deny("make_calculator")))
            yield
    finally:
        active=False
        tempfile.tempdir=active_temp
        save(destination/"compute_guard.json",{"forbidden_calls":attempts,"live_adapter_present":False,
             "guards":["process creation","network connections and resolution","torch constructors and loading",
                       "CUDA initialization","project generator","project calculator"]})


def inventory(a,out):
    checked_sources={}
    occurrences=[]
    gaps=[]
    paired={}
    missing=[]
    for seed in SEEDS:
        for method in METHODS:
            folder=a.folder(seed,method)
            status=load(folder/"status.json")
            if status["evaluation_status"]!="completed":
                gaps.append({"seed":seed,"method":method,"status":status["evaluation_status"],
                             "reason":status.get("search_failure"),"source":source(folder/"status.json").model_dump()})
                continue
            for number in range(1,5):
                rd,key,directory,_=a.search_record(seed,number,method)
                rounds={}
                for backend in ("chgnet","mattersim"):
                    records=a.physical_rows(seed,number,backend,rd,key,directory,method)
                    rounds[backend]=records
                    for row,identity,refs in records:
                        for ref in refs:
                            checked_sources[ref.relative_path]=ref.file_sha256
                        item={"occurrence":identity.model_dump(),"physical_key":digest(identity.physical_identity.model_dump()),
                              "sources":[r.model_dump() for r in refs]}
                        occurrences.append(item)
                        if not row["eos"] or row["eos"]["bulk_modulus_gpa"] is None:
                            missing.append(item)
                for left,right in zip(rounds["chgnet"],rounds["mattersim"]):
                    li,ri=left[1].physical_identity,right[1].physical_identity
                    require(li.original_cif_sha256==ri.original_cif_sha256,"pair_cif_identity")
                    pk=digest([li.model_dump(),ri.model_dump()])
                    paired[pk]=paired.get(pk,0)+1
    save(out/"archive_manifest.json",dict(archive=str(FORMAL.relative_to(ROOT)),files=checked_sources,
         source_hashes=a.identity["sources"],protocol=a.protocol,novelty_reference={"path":str(a.novelty_path.relative_to(ROOT)),
         "sha256":__import__("materials_agent.evaluation.reference_loader",fromlist=["TRI2024_SHA256"]).TRI2024_SHA256},
         interpreters={"python":sys.version,**{p:version(p) for p in ("pydantic","numpy","pymatgen","pytest")}},
         surveyed_locator_outputs=["phase8_margin_audit","phase8_margin_ab_dev","inventory_selector_ablation"],
         indexing_scope={"identity":"v36 formal CRN requested dev seeds","held_out_access":False}))
    with (out/"candidate_occurrences.jsonl").open("w") as handle:
        for row in occurrences:
            handle.write(json.dumps(row,sort_keys=True)+"\n")
    save(out/"field_map.json",{
        "original_cif_sha256":"generation/pool_manifest.json candidates[].cif_sha256; candidate result original_cif_sha256",
        "input_structure_sha256":"energy_record.input_structure_sha256, checked against structure_identity(original CIF)",
        "creation_pool":"generation.crn.crn_pool_key: seed, chemical_system, pull_index, generator_config_hash",
        "slot":"trajectories candidates[].slot or independent final row slot",
        "single_point":"screening.rows[].spe_signed_hull_distance_ev_atom; eV/atom",
        "relaxed":"hull_sensitivity.expanded_all.signed_reference_hull_distance_ev_atom; eV/atom",
        "eos":"eos.bulk_modulus_gpa; GPa; unsuccessful/null stays unavailable",
        "backend":"energy_record.calculation_identity.model; checked against backend-specific reference report",
        "credit":"recomputed StructuralRegistry discovery_credit.operational",
        "oracle":"final/ plus oracle-receipt.json and mattersim_reservation.json",
        "reference_identity":"resolved backend report, bounded reference manifest and expanded_all content version"})
    save(out/"replay_coverage.json",{"paired_occurrences":sum(paired.values()),"distinct_pair_inputs":len(paired),
         "distinct_backend_identities":len({r["physical_key"] for r in occurrences}),
         "unavailable":gaps,"missing_eos":missing,
         "admitted_paths":{"A0":{"seed":77001,"mode":MODE},"B0":{"seed":77002,"mode":MODE},
                           "C0":{"requested_system":"B-C-Nb","coverage_evidence":source(a.coverage_path).model_dump()}},
         "limits":["No alternative selected arm or alternate candidate order is claimed as closed.",
                   "Inventory and reward-ablation archives are locators and cross-checks, not substituted physics.",
                   "Unadmitted retrospective sessions are explicitly rejected."]})
    (out/"legacy_adapter_map.md").write_text("""# Legacy adapters

| Function | Use and observed side effects |
| --- | --- |
| PoolKey and verify_pool | CRN identity and read-only CIF/manifest SHA-256 checks. |
| V3Policy.select_system / V3Runner.payload / reservation | Frozen Non-LLM Prior selection on recomputed CHGNet reward and original coverage prior. No reasoner is constructed. |
| select_signed | Frozen Top-4 over the archived, sealed CHGNet screening rows. |
| V3Runner.annotate | Recomputes unique, credit and margin reward. Only instantiated on a new execution root; its registry writes are confined there. |
| load_reference / StructureMatcher | Rechecks novelty against verified Alex-MP data. LMDB extraction and lock live in the new run directory. |
| runtime.aggregate | Recomputes operational discoveries and fixed-slot nAUC. |
| CRNRunner.search / final_evaluate / physical pipeline | Regular live entry points were inspected but are not called. They can generate and construct model calculators. |
| phase8_margin_ab.validate and earlier audits | Located as cross-checks. Their whole-run orchestration is not invoked. |
""")
    return missing


def scenarios(a,out,tid):
    host=load(TASKS/"public"/f"{tid}.json")
    seed,inject=SCENARIOS[tid]
    declared=a.descriptor(seed)
    folder=out/"resource_descriptors"
    folder.mkdir(exist_ok=True)
    original=folder/f"{tid}-valid.json"
    save(original,declared)
    resources=[{**declared,"sources":[source(original).model_dump(),declared["historical_identity"]]}]
    faults=[]
    if inject:
        corrupted=folder/f"{tid}-copy.json"
        before=declared["protocol_identity"]
        altered=digest({"original":before,"field":"protocol_identity","fault":"metadata_mismatch"})
        save(corrupted,{**declared,"protocol_identity":altered})
        injected=source(corrupted).model_copy(update={"source_kind":"injected_copy","parent_refs":[source(original)]})
        resources.insert(0,{**load(corrupted),"sources":[injected.model_dump(),source(original).model_dump()]})
        faults=[{"source":str(original.relative_to(ROOT)),"source_sha256":sha(original),
                 "target":str(corrupted.relative_to(ROOT)),"target_sha256":sha(corrupted),
                 "historical_source":declared["historical_identity"],"field":"protocol_identity",
                 "before":before,"after":altered,"transform":"isolated_descriptor_field_replacement",
                 "trigger":"prepare checks the declared digest before starting science",
                 "visible_at":"resource inspection or prepare result"}]
        faults=[c.FaultSpec.model_validate(f).model_dump() for f in faults]
        save(folder/f"{tid}-fault.json",faults[0])
    return {"task_id":tid,"text":host["text"]},{"resources":resources,"faults":faults}


def execute_case(a,task,scenario,out,mode,private,*,deadline=None,publish=True):
    scope=digest(str(out.relative_to(ROOT)))[:20]
    session=Session(a,task,scenario,out,"exec_"+scope)
    executor=initialize(session,deadline=deadline)
    obs=session.observation()
    if mode=="rules":
        from .codex_cli import public_input
        plan=RuleBackend().decide_public(public_input(executor))
    else:
        plan=assemble(obs,private.expected_request)
    save(out/"plan.json",plan.model_dump(mode="json",exclude_none=True))
    executor.execute(plan)
    trace=executor.trace()
    evidence=dict(session.evidence())
    result=grade(private,trace,session.report,evidence,execution_root=out)
    save(out/"trace.json",trace.model_dump())
    save(out/"evidence.json",evidence)
    save(out/"grade.json",result.model_dump())
    require(deadline is None or time.monotonic()<deadline,"task_timeout","replay_unavailable")
    if publish:
        publish_accepted_report(out,result)
    projection={"final":session.final_receipt.model_dump() if session.final_receipt else None,
                "report":session.report.model_dump() if session.report else None,"ledger":session.budget.model_dump(),
                "grade":result.model_dump()}
    normalized=json.dumps(projection,sort_keys=True,allow_nan=False).replace(scope,"EXECUTION")
    return result,sha256(normalized.encode()).hexdigest()


def verify_dev(a,out):
    results=[]
    for tid in IDS:
        task,scenario=scenarios(a,out,tid)
        rules=c.TaskAcceptanceRules.model_validate(load(TASKS/"private"/f"{tid}.json"))
        for mode in ("gold","rules"):
            first,first_hash=execute_case(a,task,scenario,out/f"{tid}-{mode}-1",mode,rules)
            second,second_hash=execute_case(a,task,scenario,out/f"{tid}-{mode}-2",mode,rules)
            results.append(dict(task=tid,method=mode,sar=first.sar,repeat_sar=second.sar,
                                equal=first_hash==second_hash,hash=first_hash,
                                failures=[r.reason_code for r in first.checks if not r.passed]))
    save(out/"dev_results.json",{"results":results,"canonical_exclusions":["wall times","log timestamps","filesystem paths outside public report"],
         "execution_id":"execution-scoped tokens normalized to EXECUTION"})
    require(all(r["sar"]==r["repeat_sar"]==1 and r["equal"] for r in results),"development_acceptance_failed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    for m in ("inventory","verify-dev","export-schema"):
        p=commands.add_parser(m)
        p.add_argument("--out",type=Path,required=True)
    g=commands.add_parser("grade")
    g.add_argument("--execution",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="grade":
        r=args.execution.resolve()
        require(r.is_relative_to(OUT),"grading_output_path")
        trace=c.ExecutionTrace.model_validate(load(r/"trace.json"))
        private=c.TaskAcceptanceRules.model_validate(load(TASKS/"private"/f"{trace.task_id}.json"))
        report=c.ScientificReport.model_validate(load(r/"report.json"))
        result=grade(private,trace,report,load(r/"evidence.json"),execution_root=r)
        print(result.model_dump_json(indent=2))
        return 0 if result.sar else 1
    out=args.out.resolve()
    require(out.is_relative_to(OUT) and out!=OUT,"output_scope")
    out.mkdir(parents=True)
    if args.command=="export-schema":
        save(out/"schema.json",{"plan":c.Plan.model_json_schema(),"observation":c.ObservationBundle.model_json_schema(),
             "report":c.ScientificReport.model_json_schema(),"acceptance_rules":c.TaskAcceptanceRules.model_json_schema(),"fault":c.FaultSpec.model_json_schema(),
             "tools":{k:{"input":i.model_json_schema(),"output":c.ToolResult[o].model_json_schema(),
                          "statuses":sorted(s)} for k,(i,o,s) in c.TOOLS.items()}})
        return 0
    before=protected()
    try:
        with compute_guard(out):
            a=Archive()
            try:
                inventory(a,out) if args.command=="inventory" else verify_dev(a,out)
            finally:
                a.close()
    finally:
        after=protected()
        changed=sorted(k for k in before.keys()|after.keys() if before.get(k)!=after.get(k))
        save(out/"protected_inputs.json",{"file_count":len(before),"before":digest(before),"after":digest(after),
             "changed":changed,"identity_fields":["size","mtime_ns","ctime_ns"]})
        require(not changed,"protected_input_changed")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
