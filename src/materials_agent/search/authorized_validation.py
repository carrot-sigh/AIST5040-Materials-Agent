"""Approval-gated Phase3.3R launch boundary; existing science/planners unchanged."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from materials_agent.agent.openai_planner import PlannerConfig
from .api_reliability import prepare, preflight, run_trials, NoFallbackPlanner
from .authorized_client import BudgetedClient
from .baseline_experiment import BaselinePipeline, export
from .baseline_policies import GPTOneShot
from .experiment import LoggedPlanner
from .journal import Journal, save, digest
from .physics import PhysicalPipeline
from .runtime import ExperimentRunner


def passing_gate(path):
    if not path.exists():raise ValueError('20/20 reliability gate has not passed')
    value=json.loads(path.read_text())
    if value.get('successes')!=20 or value.get('trials')!=20 or value.get('fallbacks')!=0 or not value.get('readiness_gate_passed'):
        raise ValueError('20/20 reliability gate has not passed; stop paid experiments')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['reliability','oneshot','clean'],required=True)
    p.add_argument('--approved-owner',action='store_true')
    a=p.parse_args()
    if not a.approved_owner:p.error('explicit project-owner authorization required')
    load_dotenv(Path('.env').resolve())
    base=Path('results/phase33r_20261129');base.mkdir(parents=True,exist_ok=True)
    previous=json.loads(Path('results/exp006_20261128/prepared.json').read_text())
    if a.stage!='reliability':passing_gate(base/'api_reliability/summary.json')
    root=base/'api_reliability' if a.stage=='reliability' else (base/'oneshot' if a.stage=='oneshot' else Path('results/exp006b_seed45'))
    root.mkdir(parents=True,exist_ok=True)
    if a.stage=='reliability':
        frozen=prepare(root);config=PlannerConfig(**frozen['config'])
    else:
        config=PlannerConfig(**previous['planner_config'])
        if a.stage=='oneshot':config=replace(config,max_attempts=1)
    check=preflight(config.proxy_url,config.model,authenticated=True)
    save(root/'preflight_phase33r.json',check)
    if check.get('status_code')!=200 or check.get('model_available') is not True:
        raise RuntimeError('connectivity/model unavailable; no paid requests')
    import httpx
    from openai import OpenAI
    j=Journal(root)
    with j.lock(),httpx.Client(http2=False,proxy=config.proxy_url) as http:
        raw=OpenAI(api_key=os.environ['OPENAI_API_KEY'],http_client=http,max_retries=0,timeout=httpx.Timeout(120,connect=10))
        client=BudgetedClient(raw,base/'api_budget.json',config,a.stage)
        if a.stage=='reliability':
            planner=LoggedPlanner(config,client=client,request_log_path=root/'api_requests.jsonl')
            run_trials(root,frozen,planner,j)
            return
        if a.stage=='oneshot':
            experiment=json.loads(Path('configs/exp006-multiround.json').read_text())
            experiment.update(rounds=2,seed=50,generation_per_round=8,evaluation_per_round=2,variants=['oneshot'],experiment_id='phase33r-oneshot-smoke')
            experiment['physical']={**experiment['physical'],'generation_budget':8,'high_cost_candidate_budget':2}
            pool=json.loads(Path(experiment['action_pool']).read_text());paths=previous['paths']
            identity={'config':experiment,'paths':paths,'pool_sha256':digest(pool),'planner_config':config.public_dict(),'prompt_version':'existing-one-shot-complete-sequence-1'}
            if (root/'prepared.json').exists() and json.loads((root/'prepared.json').read_text())!=identity:raise ValueError('One-Shot configuration changed')
            save(root/'prepared.json',identity)
            planner=GPTOneShot(client,config,root/'complete_plan.json',rounds=2)
            pipeline=BaselinePipeline(root,pool,experiment['physical'],paths,j)
        else:
            prepared=json.loads((root/'prepared.json').read_text())
            experiment=prepared['config'];paths=prepared['paths'];pool=json.loads(Path(experiment['action_pool']).read_text())
            if experiment!=json.loads(Path('configs/exp006b-clean-paired.json').read_text()) or digest(pool)!=prepared['pool_sha256'] or config.public_dict()!=prepared['planner_config']:
                raise ValueError('prepared clean experiment identity changed')
            if (root/'pair_status.json').exists() and json.loads((root/'pair_status.json').read_text()).get('status')=='incomplete':raise ValueError('incomplete pair cannot be selectively restarted')
            planner=NoFallbackPlanner(config,client=client,request_log_path=root/'api_requests.jsonl')
            pipeline=PhysicalPipeline(root,pool,experiment['physical'],paths,j)
        start=perf_counter()
        try:
            runner=ExperimentRunner(root,experiment,pool,planner,pipeline,j)
            runner.search();runner.final_evaluate()
            if a.stage=='oneshot':
                export(root,json.loads((root/'summary.json').read_text()))
                summary=json.loads((root/'summary.json').read_text())
                budget=json.loads((base/'api_budget.json').read_text())
                summary['costs']['api_calls']=sum(r['bucket']=='oneshot' for r in budget['requests'])
                summary['api_budget_ledger']=str(base/'api_budget.json');save(root/'summary.json',summary)
            else:
                from .report import build_report
                if not (root/'preserved_hashes.json').exists():save(root/'preserved_hashes.json',json.loads(Path('results/exp006_20261128/preserved_hashes.json').read_text()))
                build_report(root)
            save(root/'pair_status.json',{'status':'completed_clean','fallbacks':0})
        except BaseException as exc:
            save(root/'pair_status.json',{'status':'incomplete','error_type':type(exc).__name__,'selective_seed_restart_allowed':False});raise
        finally:
            pipeline.close()
            with (root/'authorized_invocations.jsonl').open('a') as f:f.write(json.dumps({'stage':a.stage,'wall_seconds':perf_counter()-start,'gpu_compute_seconds':None})+'\n')


if __name__=='__main__':main()
