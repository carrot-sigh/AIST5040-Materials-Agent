"""Standalone prepared API reliability audit: no generator, evaluator or fallback.

Default prepare/preflight are non-generation checks. --stage run is paid and
requires explicit project-owner approval plus --approved-paid-test.
"""
import argparse
from dataclasses import replace
import json,os,socket
from pathlib import Path
from time import perf_counter,time
from dotenv import load_dotenv
from .journal import Journal,save,digest
from .grounded_planner import GroundedPlanner,SYSTEM_PROMPT,SCHEMA,PROMPT_VERSION
from .experiment import LoggedPlanner
from materials_agent.agent.openai_planner import PlannerConfig


class CleanDecisionUnavailable(RuntimeError):pass


class NoFallbackPlanner(LoggedPlanner):
    """Original bounded planner, reject fallback at the integration boundary."""
    def select_system(self,payload):
        decision=super().select_system(payload)
        if decision['decision_source']!='gpt':
            raise CleanDecisionUnavailable('Required GPT decision unavailable after permitted attempts; pair incomplete, no fallback substitution')
        return decision


def preflight(proxy,model,authenticated=False):
    import httpx
    headers={}
    if authenticated:
        if not os.getenv('OPENAI_API_KEY'):raise ValueError('OPENAI_API_KEY missing')
        headers['Authorization']='Bearer '+os.environ['OPENAI_API_KEY']
    start=perf_counter()
    with httpx.Client(http2=False,proxy=proxy,timeout=httpx.Timeout(15,connect=5)) as client:
        try:
            response=client.get('https://api.openai.com/v1/models',headers=headers)
        except httpx.HTTPError as exc:
            return {'status_code':None,'error_type':type(exc).__name__,'elapsed_seconds':perf_counter()-start,'http2':False,'proxy_url':proxy,'generation_calls':0,'checked_unix':time()}
    # Never persist request headers or arbitrary exception strings with credentials.
    return {'status_code':response.status_code,'elapsed_seconds':perf_counter()-start,
            'model_available':any(r['id']==model for r in response.json().get('data',[])) if response.status_code==200 else None,
            'http2':False,'proxy_url':proxy,'generation_calls':0,'checked_unix':time()}


def prepare(root):
    originals=Path('results/exp006_20261128/inputs')
    payloads={v:json.loads((originals/f'{v}_4.json').read_text()) for v in ['scalar','diagnostic']}
    config=replace(PlannerConfig.from_env(),max_attempts=1,max_output_tokens=2600,temperature=0.)
    prior=json.loads(Path('results/exp006_20261128/prepared.json').read_text())['planner_config']
    if config.model==prior['model'] and config.input_price_per_million is None:
        config=replace(config,**{k:prior[k] for k in ['input_price_per_million','output_price_per_million','cached_input_price_per_million']})
    frozen={'config':config.public_dict(),'prompt_version':PROMPT_VERSION,'system_prompt':SYSTEM_PROMPT,
            'sequence':['scalar','diagnostic']*10,'fallback_allowed':False,'attempts_per_request':1,'request_timeout_seconds':120,'connect_timeout_seconds':10,'sdk_retries':0,
            'payloads':payloads,'payload_sha256':{v:digest(p) for v,p in payloads.items()},
            'experiment':'standalone_api_reliability_not_EXP006','generation_or_physics_budget':0,
            'max_output_tokens_total':52000,'actual_invoice_cost_usd':None}
    if (root/'prepared.json').exists():
        if json.loads((root/'prepared.json').read_text())!=frozen:raise ValueError('reliability configuration changed')
    else:save(root/'prepared.json',frozen)
    return frozen


def run_trials(root, frozen, planner, journal):
    """Replay durable results; stop at the first failure, never replace a trial."""
    results=[]
    try:
        for index,variant in enumerate(frozen['sequence'],1):
            planner.log_key=f'reliability_{index:02d}_{variant}'
            def call():
                start=perf_counter();decision=planner.select_system(frozen['payloads'][variant])
                return {'trial':index,'variant':variant,'success':decision['decision_source']=='gpt',
                        'decision':decision if decision['decision_source']=='gpt' else None,
                        'fallback_used':False,'elapsed_seconds':perf_counter()-start}
            result=journal.run(planner.log_key,{'variant':variant,'payload_sha256':frozen['payload_sha256'][variant]},call)
            results.append(result)
            if not result['success']:break
    finally:
        path=root/'api_requests.jsonl'
        records=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
        pending=[json.loads(p.read_text())['key'] for p in (root/'operations').glob('*/intent.json')
                 if not (p.parent/'result.json').exists()]
        costs=[r.get('total_cost_usd') for r in records]
        unknown=sum(c is None for c in costs)
        # An interrupted dispatched request may have no API record at all.
        unknown+=sum(not any(r.get('decision_key')==key for r in records) for key in pending)
        errors=[r.get('error','') for r in records]
        successes=sum(r['success'] for r in results)
        save(root/'summary.json',{'trials':len(results),'successes':successes,'fallbacks':0,
            'status':'passed' if successes==len(frozen['sequence']) else ('interrupted' if pending else 'failed'),
            'readiness_gate_passed':successes==len(frozen['sequence']) and not pending,
            'failed_trials':sum(not r['success'] for r in results),'pending_request_keys':pending,
            'not_started_trials':len(frozen['sequence'])-len(results)-len(pending),
            'timeout_count':sum('Timeout' in e for e in errors),
            'invalid_json_count':sum('JSONDecodeError' in e for e in errors),
            'invalid_decision_count':sum(r.get('outcome')!='accepted' and r.get('response_id') is not None for r in records),
            'api_request_records':len(records),'unknown_cost_requests':unknown,
            'request_latencies_seconds':[r.get('elapsed_seconds') for r in records],
            'token_usage':{k:sum(r.get(k) or 0 for r in records) for k in ['input_tokens','output_tokens','total_tokens']},
            'missing_usage_records':sum(r.get('total_tokens') is None for r in records),
            'known_usage_estimate_usd':sum(c or 0 for c in costs),
            'total_estimated_cost_usd':sum(costs) if not unknown else None,
            'actual_invoice_cost_usd':None})
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['prepare','preflight','run'],default='prepare')
    p.add_argument('--output-dir',type=Path,default=Path('results/phase32_20261128/api_reliability'))
    p.add_argument('--approved-paid-test',action='store_true');a=p.parse_args()
    load_dotenv(Path('.env').resolve());root=a.output_dir;root.mkdir(parents=True,exist_ok=True)
    if a.stage=='preflight':
        c=PlannerConfig.from_env();save(root/'preflight.json',preflight(c.proxy_url,c.model,authenticated=True));return
    frozen=prepare(root)
    if a.stage=='prepare':return
    if not a.approved_paid_test:p.error('Explicit project-owner approval required; pass --approved-paid-test only after approval')
    config=PlannerConfig(**frozen['config'])
    check=preflight(config.proxy_url,config.model,authenticated=True)
    save(root/'preflight.json',check)
    if check.get('status_code')!=200 or check.get('model_available') is not True:
        raise RuntimeError('Read-only connectivity/model gate failed; no paid request dispatched')
    # Keep SDK retries disabled and measure one attempt per trial, including failures.
    import httpx
    from openai import OpenAI
    j=Journal(root)
    with j.lock(),httpx.Client(http2=False,proxy=config.proxy_url) as http:
        client=OpenAI(api_key=os.environ['OPENAI_API_KEY'],http_client=http,max_retries=0,timeout=httpx.Timeout(120,connect=10))
        planner=LoggedPlanner(config,client=client,request_log_path=root/'api_requests.jsonl')
        run_trials(root,frozen,planner,j)

if __name__=='__main__':main()
