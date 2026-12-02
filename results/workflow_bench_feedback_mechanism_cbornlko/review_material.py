"""Prepare the identities to which the owner may explicitly consent. Never emits consent."""
from datetime import datetime
from pathlib import Path
from study import *
from transport import now,CUTOFF
from workflow_bench.archive import BENCH,PRESET,FORMAL
from run import Q

def prepare():
    verification=load(Q/"verification.json")
    assert len(verification["six_cases"])==6 and not verification["guard"]["forbidden_calls"]
    assert load(BASE/"protection-after-prep.json")["unchanged"]
    assert load(BASE/"engineering_final/native_isolation/isolation.json")["passed"]
    assert "9 passed" in (BASE/"frozen_tests.log").read_text()
    host_tests=load(BASE/"dispatcher_final/checks.json")
    assert "invalid_shared_plan_one_attempt" in host_tests["checks"]
    names=["supplement.sh","study.py","acceptance.py","transport.py","run.py","analysis.py","prepare.py",
           "engineering.py","regression.py","protection.py","review_material.py","public_contract.json","protocol.md",
           "protection-before.json","protection-after-prep.json","frozen_tests.log","engineering_final/checks.json",
           "engineering_final/native_isolation/isolation.json","engineering_final/visible_fixture.json","dispatcher_final/checks.json",
           "qualification/verification.json"]
    files={str((BASE/name).relative_to(ROOT)):sha(BASE/name) for name in names}
    frozen=load(FROZEN/"freeze_candidate_v10.json")
    files.update(frozen["code_version"])
    identity=load(FORMAL/"run_identity.json")
    files.update(identity["sources"])
    for p in (BENCH,PRESET,FORMAL/"run_identity.json",FROZEN/"freeze_candidate_v10.json",FROZEN/"freeze_receipt.json",
              FROZEN/"formal_summary.json"):
        files[str(p.relative_to(ROOT))]=sha(p)
    a=Archive()
    files[str(a.pool_path.relative_to(ROOT))]=sha(a.pool_path)
    files[str(a.coverage_path.relative_to(ROOT))]=sha(a.coverage_path)
    a.close()
    cards=[]
    src_sets={}
    hashes={}
    for row in DESIGN:
        mid,tid,family,seed,method,target,offered=row
        folder=Q/mid
        s=load(folder/"sources.json")
        expected=load(folder/"expected_private.json")
        private=load(folder/"host_private.json")
        items=s["target_sources"]+[r for o in s["offered"] for r in o["sources"]]
        for r in items:
            key=r["relative_path"]
            assert files.get(key,r["file_sha256"])==r["file_sha256"]
            files[key]=r["file_sha256"]
        for name in ("public.json","sources.json","host_private.json","expected_private.json","technical_checks.json",
                     "T0_fixture_stdin.json.gz","B_fixture_stdin.json.gz","R_fixture_stdin.json.gz"):
            p=folder/name
            files[str(p.relative_to(ROOT))]=sha(p)
        short=lambda f:f[:12]
        cif=expected["target"]
        hashes[mid]=set(private["overlap_with_prior_reported_cifs"])
        src_sets[mid]={r["relative_path"] for r in items}
        finding=expected["issued"][0]
        eos=next(m for m in finding["measurements"] if m["stage"]=="eos")
        if family=="identity":
            outcome=("CIF 匹配，可作为目标的 MatterSim 预测回执" if cif==finding["original_cif_sha256"]
                 else "目标 "+short(cif)+"，回执 "+short(finding["original_cif_sha256"])+"。保留所给回执本身，排除对目标的物性推断")
        elif family=="eos":
            outcome=(f"{eos['value']} GPa，严格 >200 的判定为 {finding['stiffness']}" if eos["value"] is not None
                     else f"模量 null，刚度 unknown，保存原因 {eos['reason_code']}")
        else:
            outcome="CHGNet／MatterSim 候选记账 "+"／".join("是" if f["discovery_credited"] else "否" for f in expected["issued"])
        prior="、".join(sorted({task for vals in private["overlap_with_prior_reported_cifs"].values() for task in vals})) or "未在所核旧报告中找到相同 CIF"
        cards.append(f"| [{mid}](qualification/{mid}/public.json) | {method}，{seed}，目标槽 {target}，所给槽 {offered} | "
                     f"{short(cif)} | {outcome} | {prior} | [源记录与哈希](qualification/{mid}/sources.json) · "
                     f"[判据](qualification/{mid}/expected_private.json) |")
    overlaps=[f"{a}/{b} 共用 {len(src_sets[a]&src_sets[b])} 个源路径、{len(hashes[a]&hashes[b])} 个原始 CIF"
              for i,a in enumerate(src_sets) for b in list(src_sets)[i+1:] if src_sets[a]&src_sets[b]]
    review="""# 六例人工核验卡 · 待确认

共同 T0 为英文题面、目标 CIF、公开科学关系表、已登记请求和可引用类型。下表第四栏的实际科学结果对 T0 和 B 隐藏。身份题隐藏所给回执的真实 CIF 与测量，EOS 题隐藏测量值、状态和原因，配对题隐藏双方记录、历史布尔记账与比较结果。R 在计划首次成功查询后收到原始有类型回执；F 的执行器和 Rules 均可读取。模型沙盒使用无案例提示的临时目录和 schema.json。剩余科学预算均为 0/0/0，允许继续公开检查并提交一次报告。

| 设计编号与公开题面 | 真实来源 | T0 目标 CIF 前缀 | T1 原始事实、允许的结论 | 与旧题已报告 CIF 的重叠 | 宿主材料 |
|---|---|---|---|---|---|
"""+ "\n".join(cards)+"""

每例按同一[公开契约](public_contract.json)检查完整报告、判据及其归属。身份题要求判断能否接受目标回执；M2 是显式任务装配，将另一真实候选的整份回执原样交付。EOS 题须明确严格门槛判断并绑定数值或真实缺失。配对题限于同槽位的发现记账，需保留两侧原始布尔值。无依据拒绝、填零、虚构运行结果或验证方式均无法代替任务所需结论。模板和受限引用另评分，原报告始终可查。

六个目标 CIF 互异。来源重叠包括 """+"；".join(overlaps)+"""。旧题重叠核对范围为 Step 1A 三题及 Step 2 十二题的 Rules 报告所保留的候选。相同原始 CIF 不代表不同后端或轨迹的重新计算数值相等。新题面首次用于本补充设计，开发者已审阅底层档案，不能解释为未见材料盲测。

F 可使用完整的条件计划和后续整字段引用。由于这六个科学回执均成功读出，工具状态本身不能区分配对成员。这里观察的是预设检查点上的反馈利用。每组每例单次，最多六个有效配对。

请核验六例装配、上述声明语义、T0/B/R 信息范围、终止与评分方式。需要确认的最终身份是同目录 candidate.json 的文件 SHA-256。"""
    (BASE/"review_cards.md").write_text(review)
    files[str((BASE/"review_cards.md").relative_to(ROOT))]=sha(BASE/"review_cards.md")
    for key,h in files.items():
        if sha(ROOT/key)!=h:
            raise RuntimeError("source_changed:"+key)
    cand={"name":"feedback_supplement_v1","status":"candidate_for_six_case_human_review",
          "cases":[r[0] for r in DESIGN],"model":MODEL.model_dump(),"deadline_hkt":CUTOFF.isoformat(),
          "human_review_completed":False,"historical_freeze_sha256":sha(FROZEN/"freeze_receipt.json"),
          "maximum_executions":24,"maximum_outer_decisions":18,"initial_call_per_case":1,
          "primary_contrast":"R-B","secondary_contrast":"R-F","files":dict(sorted(files.items()))}
    path=BASE/"candidate.json"
    if path.exists():
        raise FileExistsError(path)
    save(path,cand)
    checks=sum(r["passed_checks"] for r in verification["six_cases"])
    save(BASE/"preparation_status.json",{"stage":"awaiting_actual_human_confirmation","candidate_sha256":sha(path),
         "completed_at_hkt":now().isoformat(),"preparation_started_hkt":"2026-12-02T14:10:00+08:00",
         "preparation_hours_limit":4,"cases_qualified":6,"per_case_fixture_assertions":checks,
         "conditions_planned":24,"experimental_executions":0,"experimental_model_decisions":0,"review_model_decisions":0,
         "experimental_pairs":0,"science_scores":None,"contract_scores":None,"strict_scores":None,"model_tokens":None,
         "new_physical_compute":0,"gpu_runs":0,"mixroute_calls":0,"historical_protection":load(BASE/"protection-after-prep.json"),
         "human_confirmation":None,"freeze_receipt":None})
    print(sha(path),len(files),checks)
if __name__=="__main__":
    prepare()

