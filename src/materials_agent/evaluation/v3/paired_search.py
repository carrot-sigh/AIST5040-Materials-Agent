"""Paired one-decision replay and execution; not a formal independent search trial."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import shutil

from pymatgen.core import Composition,Structure
from .benchmark import _hash
from .diagnostic_feedback import build_feedback
from .search_reward import RewardConfig,reward_summary,dual_endpoints
from .reference_cache import atomic_json
from .local_reference import digest
from .local_hull import evaluate_local_hull

OLD=Path('results/phase21_20261127')
SYSTEMS={'B-C-Ti':OLD/'exp002r','B-C-V':OLD/'exp003'}
NEW={'B-N-Ti':'exp004','B-N-V':'exp005'}


def create_pool(root):
    destinations={**SYSTEMS,**{s:root/e for s,e in NEW.items()}}
    actions=[]
    for system,out in destinations.items():
        manifest=json.loads((out/'bounded_reference_manifest.json').read_text())
        backends={};can_execute=True
        for backend in ['chgnet','mattersim']:
            refs=json.loads((out/f'{backend}_references.json').read_text())
            terminals={next(iter(r['composition'])) for r in refs['records'] if r['status']=='success' and len(r['composition'])==1}
            missing=sorted(set(system.split('-'))-terminals)
            successful=[r for r in refs['records'] if r['status']=='success']
            validation=evaluate_local_hull(refs['records'],successful[0] if successful else {},
                requested_elements=system.split('-'),allowed_step_limits=[300,900])
            can_execute &= not missing and validation['valid']
            backends[backend]={'successful':refs['successful'],'failed':refs['failed'],
                'successful_cache_keys':sorted(r['cache_key'] for r in refs['records'] if r['status']=='success'),
                'missing_elemental_terminals':missing,'model_consistent_hull_valid':validation['valid'],
                'reference_hull_version':validation.get('reference_hull_version'),'reference_report_sha256':_hash(out/f'{backend}_references.json')}
        actions.append({'chemical_system':system,'executable':bool(can_execute),'artifact_directory':str(out),
            'coverage':manifest['coverage'],'included_reference_count':len(manifest['included_structure_hashes']),
            'full_reference_count':len(manifest['records']),'backends':backends,
            'frozen_manifest_sha256':_hash(out/'bounded_reference_manifest.json'),
            'operational_scope':'fixed successful subset only; not complete-reference thermodynamic stability',
            'approximate':True})
    config={'version':'development-action-pool-4-v1','provisional':True,'element_policy_approved':False,
        'executable_systems':[r['chemical_system'] for r in actions if r['executable']],
        'actions':actions,'allowed_step_limits':[300,900],
        'generation':{'checkpoint':'chemical_system_energy_above_hull','target_hull_ev_atom':.05,'guidance_factor':2.,'generation_budget':16,'high_cost_candidate_budget':4},
        'replay_round_seed':43,'initial_historical_seed':42,
        'seed_reason':'new round seed=43 for both policies, distinct from pre-replay seed=42 development pilots',
        'reward_config':RewardConfig().__dict__}
    if (root/'action_pool.json').exists():raise FileExistsError('action pool already frozen for replay')
    atomic_json(root/'action_pool.json',config)
    if not Path('configs/development-action-pool-v3.json').exists():
        atomic_json('configs/development-action-pool-v3.json',config)
    print('Executable systems:',config['executable_systems'],flush=True)


def feedback_payload(scalar,diagnostic,*,variant,public_actions,reward):
    if variant not in ('scalar','diagnostic') or diagnostic['scalar']!=scalar:raise ValueError('paired scalar evidence mismatch')
    if scalar['source_backend']!='chgnet':raise ValueError('only CHGNet evidence permitted')
    common_scalar=deepcopy(scalar);common_scalar['auxiliary_reward']=deepcopy(reward)
    payload={'objective':'Find element-compliant novel unique near-hull crystals with K > 200 GPa; development replay.',
        'allowed_action_pool':[r['chemical_system'] for r in public_actions],
        'action_reference_coverage':deepcopy(public_actions),'remaining_generation_budget':16,'remaining_evaluation_budget':4,
        'previous_selected_chemical_systems':['B-C-V'],'replayed_history_budget':{'generated':16,'high_cost_attempts':4,'new_physics':0},
        'next_round_seed':43,'feedback_variant':variant,'feedback':{'scalar':common_scalar}}
    if variant=='diagnostic':payload['feedback']['diagnostic_candidates']=deepcopy(diagnostic['candidates'])
    return payload


def plan(root):
    from dotenv import load_dotenv
    from materials_agent.agent.openai_planner import PlannerConfig
    from materials_agent.agent.chemical_system_planner import ChemicalSystemPlanner
    from materials_agent.agent.prompts_v3 import PROMPT_VERSION,SYSTEM_PROMPT
    load_dotenv(Path('.env').resolve())
    destination=root/'paired_replay';destination.mkdir(exist_ok=False)
    pool=json.loads((root/'action_pool.json').read_text())
    source=OLD/'reports/exp003'
    scalar=json.loads((source/'scalar_feedback.json').read_text())
    diagnostic=json.loads((source/'diagnostic_feedback.json').read_text())
    rows=json.loads((OLD/'exp003/evaluation_validated/chgnet_candidate_results.json').read_text())
    reward,records=reward_summary(rows)
    atomic_json(destination/'historical_reward_records.json',records)
    # No new pilot outcomes or independent model labels are supplied to either planner.
    public=[{'chemical_system':r['chemical_system'],'reference_successful_count':r['backends']['chgnet']['successful'],
        'reference_failed_count':r['backends']['chgnet']['failed'],'reference_full_count':r['full_reference_count'],
        'missing_subsystems':r['coverage']['missing_subsystems'],'approximate':True}
        for r in pool['actions'] if r['executable']]
    config=replace(PlannerConfig.from_env(),max_attempts=2,max_output_tokens=1800,temperature=0.)
    # Published token-rate estimate, not a verified invoice/account charge.
    if config.model=='gpt-4.1-mini' and config.input_price_per_million is None and config.output_price_per_million is None:
        config=replace(config,input_price_per_million=.4,output_price_per_million=1.6,cached_input_price_per_million=.1)
    atomic_json(destination/'run_config.json',{'model_config':config.public_dict(),'prompt_version':PROMPT_VERSION,
        'core_prompt':SYSTEM_PROMPT,'core_prompt_sha256':digest(SYSTEM_PROMPT),'pool_sha256':_hash(root/'action_pool.json'),
        'historical_source_sha256':_hash(OLD/'exp003/evaluation_validated/chgnet_candidate_results.json'),
        'max_variants':2,'max_attempts_per_variant':2,'max_successful_decisions':2,
        'pricing_source':'https://developers.openai.com/api/docs/models/gpt-4.1-mini' if config.model=='gpt-4.1-mini' else 'configured environment',
        'invoice_actual_cost_usd':None,'cost_interpretation':'usage-based published/configured-rate estimate; invoice charge unavailable',
        'new_round_seed':43,'sampling_seed_sent_to_responses':None,'external_api_determinism_guaranteed':False})
    decisions={}
    for variant in ['scalar','diagnostic']:
        payload=feedback_payload(scalar,diagnostic,variant=variant,public_actions=public,reward=reward)
        atomic_json(destination/f'{variant}_input.json',payload)
        with ChemicalSystemPlanner(config,request_log_path=destination/f'{variant}_requests.jsonl') as planner:
            decision=planner.select_system(payload)
        atomic_json(destination/f'{variant}_decision.json',decision)
        decisions[variant]=decision
    atomic_json(destination/'both_decisions_saved.json',{'decisions':decisions,
        'both_gpt_valid':all(r['decision_source']=='gpt' for r in decisions.values()),
        'same_action':decisions['scalar']['selected_chemical_system']==decisions['diagnostic']['selected_chemical_system'],
        'no_new_generation_before_decisions':True})
    print(json.dumps(decisions,indent=2),flush=True)


def execute(root):
    """Execute frozen decisions, one unique action/seed/config physically, both logically."""
    import subprocess,sys,os
    destination=root/'paired_replay'
    both=json.loads((destination/'both_decisions_saved.json').read_text())
    if not both['both_gpt_valid']:raise ValueError('bounded GPT failures: do not present fallback as successful paired GPT trial')
    pool=json.loads((root/'action_pool.json').read_text())
    configlog=json.loads((destination/'run_config.json').read_text())
    if _hash(root/'action_pool.json')!=configlog['pool_sha256']:raise ValueError('action pool changed after decisions')
    if (destination/'execution_manifest.json').exists():raise FileExistsError('execution already recorded')
    checkpoint=Path.home()/'.cache/huggingface/hub/models--microsoft--mattergen/snapshots/5244495dd9a979ff71abc7548a0b14b9deb0069a/checkpoints/chemical_system_energy_above_hull'
    chg=Path('../.venvs/mattergen/lib/python3.10/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar')
    completed={};ledger={}
    for variant,decision in both['decisions'].items():
        system=decision['selected_chemical_system'];entry=next(r for r in pool['actions'] if r['chemical_system']==system and r['executable'])
        key=digest({'system':system,'seed':pool['replay_round_seed'],'generation':pool['generation'],'frozen_pool_sha256':configlog['pool_sha256']})
        if key not in completed:
            out=root/'paired_runs'/system;out.mkdir(parents=True,exist_ok=False)
            old=Path(entry['artifact_directory'])
            for name in ['bounded_reference_manifest.json','chgnet_references.json','mattersim_references.json']:
                source=old/name
                expected=entry['frozen_manifest_sha256'] if name.startswith('bounded') else entry['backends'][name.split('_')[0]]['reference_report_sha256']
                if _hash(source)!=expected:raise ValueError('frozen reference artifact changed')
                shutil.copy2(source,out/name)
            config=json.loads((old/'run_config.json').read_text())
            config.update(experiment_id='PAIRED-'+system,candidate_prefix='paired_'+system.replace('-',''),seed=43)
            atomic_json(out/'run_config.json',config)
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1',PYTHONPATH='src')
            for stage in ['generate','evaluate','validate']:
                command=[sys.executable,'-m','materials_agent.evaluation.v3.discovery_pilot','--stage',stage,'--config',str(out/'run_config.json'),
                    '--output-dir',str(out),'--checkpoint-dir',str(checkpoint),'--chgnet-checkpoint',str(chg)]
                with (out/f'{stage}.log').open('w') as log:subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            completed[key]=str(out)
        ledger[variant]={'chemical_system':system,'seed':43,'physical_run':completed[key],'shared_run_key':key,
            'replayed_round_budget':{'generated':16,'high_cost_candidate_attempts':4,'new_physics':0},
            'new_round_logical_budget':{'generated':16,'high_cost_candidate_attempts':4},
            'reuses_other_policy_physical_run':any(r['shared_run_key']==key for r in ledger.values())}
        atomic_json(destination/'execution_progress.json',ledger)
    atomic_json(destination/'execution_manifest.json',{'policies':ledger,'unique_physical_runs':len(completed),
        'reference_new_calculations':0,'logical_budget_per_policy':{'generated_total':32,'high_cost_attempts_total':8},
        'development_replay_not_formal_independent_two_round_experiment':True})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['pool','plan','execute'],required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    {'pool':create_pool,'plan':plan,'execute':execute}[a.stage](a.output_dir)

if __name__=='__main__':main()
