"""EXP-006B preparation and approval-gated execution; never substitute fallback."""
import argparse,json,os
from pathlib import Path
from dataclasses import replace
from dotenv import load_dotenv
from materials_agent.agent.openai_planner import PlannerConfig
from .api_reliability import NoFallbackPlanner,CleanDecisionUnavailable
from .grounded_planner import PROMPT_VERSION,SYSTEM_PROMPT
from .journal import Journal,save,digest,AmbiguousOperation
from .physics import PhysicalPipeline
from .runtime import ExperimentRunner
from .report import build_report


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path('results/exp006b_seed45'))
 p.add_argument('--stage',choices=['prepare','all'],default='prepare');p.add_argument('--approved-clean-run',action='store_true')
 p.add_argument('--reliability-summary',type=Path);a=p.parse_args();load_dotenv(Path('.env').resolve())
 root=a.output_dir;root.mkdir(parents=True,exist_ok=True)
 config=json.loads(Path('configs/exp006b-clean-paired.json').read_text());pool=json.loads(Path(config['action_pool']).read_text())
 previous=json.loads(Path('results/exp006_20261128/prepared.json').read_text());paths=previous['paths']
 prepared={'config':config,'paths':paths,'pool_sha256':digest(pool),'planner_config':previous['planner_config'],
           'prompt_version':PROMPT_VERSION,'system_prompt':SYSTEM_PROMPT,'request_timeout_seconds':120,'connect_timeout_seconds':10,'sdk_retries':0,'status':'prepared_not_authorized_to_launch'}
 j=Journal(root)
 with j.lock():
  if (root/'prepared.json').exists():
   if json.loads((root/'prepared.json').read_text())!=prepared:raise ValueError('clean experiment configuration changed')
  else:save(root/'prepared.json',prepared)
  if a.stage=='prepare':return
  if not a.approved_clean_run or not a.reliability_summary:p.error('Explicit owner approval AND passing reliability validation required')
  reliability=json.loads(a.reliability_summary.read_text())
  if reliability.get('trials')!=20 or reliability.get('successes')!=20 or reliability.get('fallbacks')!=0:raise ValueError('reliability validation not passed')
  if (root/'pair_status.json').exists() and json.loads((root/'pair_status.json').read_text()).get('status')=='incomplete':
   raise ValueError('pair already incomplete; do not selectively restart this seed')
  import httpx
  from openai import OpenAI
  c=PlannerConfig(**prepared['planner_config']);pipeline=PhysicalPipeline(root,pool,config['physical'],paths,j)
  with httpx.Client(http2=False,proxy=c.proxy_url) as http:
   client=OpenAI(api_key=os.environ['OPENAI_API_KEY'],http_client=http,max_retries=0,timeout=httpx.Timeout(120,connect=10))
   planner=NoFallbackPlanner(c,client=client,request_log_path=root/'api_requests.jsonl')
   try:
    runner=ExperimentRunner(root,config,pool,planner,pipeline,j);runner.search();runner.final_evaluate()
    # Reuse original preservation scope, never rewrite older experiments.
    if not (root/'preserved_hashes.json').exists():save(root/'preserved_hashes.json',json.loads(Path('results/exp006_20261128/preserved_hashes.json').read_text()))
    build_report(root);save(root/'pair_status.json',{'status':'completed_clean','fallbacks':0})
   except (CleanDecisionUnavailable,AmbiguousOperation):
    save(root/'pair_status.json',{'status':'incomplete','primary_clean_ablation_valid':False,'selective_seed_restart_allowed':False});raise
   finally:pipeline.close()

if __name__=='__main__':main()
