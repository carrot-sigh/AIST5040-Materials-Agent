"""EXP-006 entry point. Explicit stages: prepare, search, final, all, report."""
import argparse
from dataclasses import replace
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from materials_agent.agent.openai_planner import PlannerConfig
from materials_agent.evaluation.v3.benchmark import _hash
from .grounded_planner import GroundedPlanner, PROMPT_VERSION, SYSTEM_PROMPT
from .journal import Journal, save, digest
from .physics import PhysicalPipeline
from .runtime import ExperimentRunner


class LoggedPlanner(GroundedPlanner):
    def _record(self, record):
        record['decision_key']=self.log_key
        super()._record(record)


def preservation_snapshot():
    previous=json.loads(Path('results/phase22_30_20261127/preserved_hashes.json').read_text())
    for root in ['results/phase22_30_20261127']:
        for path in Path(root).rglob('*'):
            if path.is_file() and path.suffix in ('.json','.jsonl','.csv','.cif','.py','.md'):
                previous[str(path)]=_hash(path)
    # Preserve prior untracked source, not just V2 and historical results.
    for path in Path('src/materials_agent').rglob('*.py'):
        if 'search' not in path.parts: previous[str(path)]=_hash(path)
    return previous


def report(root):
    from .report import build_report
    return build_report(root)


def main():
    from dotenv import load_dotenv
    load_dotenv(Path('.env').resolve())
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--stage',choices=['prepare','search','final','all','report'],required=True)
    p.add_argument('--config',type=Path,default=Path('configs/exp006-multiround.json'))
    p.add_argument('--checkpoint-dir',type=Path,default=Path.home()/'.cache/huggingface/hub/models--microsoft--mattergen/snapshots/5244495dd9a979ff71abc7548a0b14b9deb0069a/checkpoints/chemical_system_energy_above_hull')
    p.add_argument('--chgnet-checkpoint',type=Path,default=Path('../.venvs/mattergen/lib/python3.10/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar'))
    a=p.parse_args();root=a.output_dir;root.mkdir(parents=True,exist_ok=True)
    if a.stage=='report': report(root);return
    config=json.loads(a.config.read_text()); pool=json.loads(Path(config['action_pool']).read_text())
    paths={'chgnet':str(a.chgnet_checkpoint),'mattersim':'results/mattersim_assets/mattersim-v1.0.0-1M.pth',
           'mattergen':str(a.checkpoint_dir),'energy_cache':'results/reference_energy_cache_v31',
           'novelty_reference':'results/mattersim_assets/reference_TRI2024correction.gz'}
    journal=Journal(root)
    with journal.lock():
        identity=root/'prepared.json'
        if identity.exists():
            prepared=json.loads(identity.read_text())
            if prepared['config']!=config or prepared['paths']!=paths or prepared['pool_sha256']!=digest(pool):raise ValueError('prepared experiment changed')
        else:
            planner_config=replace(PlannerConfig.from_env(),max_attempts=2,max_output_tokens=2600,temperature=0.)
            if planner_config.model=='gpt-4.1-mini' and planner_config.input_price_per_million is None:
                planner_config=replace(planner_config,input_price_per_million=.4,output_price_per_million=1.6,cached_input_price_per_million=.1)
            prepared={'config':config,'paths':paths,'pool_sha256':digest(pool),
                'planner_config':planner_config.__dict__,'prompt_version':PROMPT_VERSION,'system_prompt':SYSTEM_PROMPT,
                'source_hashes':{str(f):_hash(f) for f in Path('src/materials_agent/search').glob('*.py')},
                'dependency_versions':{name:version(name) for name in ['openai','httpx','torch','chgnet','mattersim','pymatgen','ase']},
                'published_pricing_source':'https://developers.openai.com/api/docs/models/gpt-4.1-mini',
                'api_invoice_cost_usd':None,'sampling_seed_sent_to_responses':None,'external_determinism_guaranteed':False}
            save(identity,prepared);save(root/'preserved_hashes.json',preservation_snapshot())
        pipeline=PhysicalPipeline(root,pool,config['physical'],paths,journal)
        if a.stage=='prepare':
            print('Prepared fixed pool, models, protocol and preservation manifest. No API/GPU work.',flush=True);return
        planner=None;start=perf_counter()
        try:
            if a.stage in ['search','all']:
                planner=LoggedPlanner(PlannerConfig(**prepared['planner_config']),request_log_path=root/'api_requests.jsonl')
            runner=ExperimentRunner(root,config,pool,planner,pipeline,journal)
            if a.stage in ['search','all']:runner.search()
            if a.stage in ['final','all']:runner.final_evaluate()
        finally:
            if planner:planner.close()
            pipeline.close()
            timings=root/'invocations.jsonl'
            with timings.open('a') as handle:handle.write(json.dumps({'stage':a.stage,'wall_seconds':perf_counter()-start,'gpu_compute_seconds':None})+'\n')
        if a.stage in ['final','all']:report(root)


if __name__=='__main__':main()
