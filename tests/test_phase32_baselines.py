"""CPU-only Phase3.2 regressions. All API and scientific calls are mocked."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from materials_agent.search.baseline_policies import RandomSystem,LinUCB,GPTOneShot,system_features
from materials_agent.search.api_reliability import NoFallbackPlanner,CleanDecisionUnavailable
from materials_agent.search.baseline_experiment import BaselinePipeline,generate_direct
from materials_agent.search.runtime import ExperimentRunner
from materials_agent.search.journal import Journal,save
from materials_agent.agent.openai_planner import PlannerConfig
from test_multiround_search import MATCHER,structure,physical_row

POOL=['B-C-Ti','B-C-V','B-N-Ti','B-N-V']
def payload():
 return {'source_backend':'chgnet','allowed_action_pool':POOL,'previous_selected_chemical_systems':[],
         'round_summaries':[],'feedback_history':[],'objective':'Discover high K candidates','remaining_generation_budget':64,'remaining_evaluation_budget':16,'evidence_catalog':{}}


def test_random_reproducibility_feedback_independence_and_repetition():
 a=payload();b=deepcopy(a);b['feedback_history']=[{'hidden':'irrelevant'}];b['round_summaries']=[{'mean_reward':-99}]
 assert RandomSystem(46).select_system(a)==RandomSystem(46).select_system(b)
 sequence=[]
 for i in range(40):
  a['previous_selected_chemical_systems']=['B-C-Ti']*i;sequence.append(RandomSystem(46).select_system(a)['selected_chemical_system'])
 assert set(sequence)==set(POOL) and len(set(sequence))<len(sequence)
 assert RandomSystem(1).select_system(payload())!=RandomSystem(2).select_system(payload())


def test_linucb_fixed_features_reward_update_and_isolation():
 x=system_features('B-C-Ti');assert len(x)==8 and x[0]==1 and np.isclose(x[1:6].sum(),1)
 p=payload();policy=LinUCB(alpha=.1,seed=46)
 first=policy.select_system(p);assert first==policy.select_system(p)
 p['round_summaries']=[{'chemical_system':'B-N-V','mean_reward':1}]
 positive=policy.select_system(p)
 p['round_summaries'][0]['mean_reward']=0
 negative=policy.select_system(p)
 assert positive['scores']!=negative['scores']
 p['source_backend']='mattersim'
 with pytest.raises(ValueError):policy.select_system(p)
 with pytest.raises(ValueError):LinUCB(alpha=-1)


def test_oneshot_persists_sequence_and_never_receives_feedback(tmp_path):
 calls=[]
 def create(**kwargs):
  calls.append(kwargs);return SimpleNamespace(output_text=json.dumps({'chemical_system_sequence':POOL}))
 path=tmp_path/'sequence.json';client=SimpleNamespace(responses=SimpleNamespace(create=create));config=PlannerConfig(model='mock')
 p=payload();policy=GPTOneShot(client,config,path)
 assert policy.select_system(p)['selected_chemical_system']==POOL[0]
 p['previous_selected_chemical_systems']=[POOL[0]];p['feedback_history']=[{'secret':'later physical feedback'}]
 assert GPTOneShot(client,config,path).select_system(p)['selected_chemical_system']==POOL[1]
 assert len(calls)==1 and 'later physical feedback' not in json.dumps(calls)
 assert json.loads(path.read_text())['sequence']==POOL


@pytest.mark.parametrize('sequence',[[],['Fe']*4])
def test_oneshot_rejects_invalid_sequence(tmp_path,sequence):
 client=SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs:SimpleNamespace(output_text=json.dumps({'chemical_system_sequence':sequence}))))
 with pytest.raises(ValueError):GPTOneShot(client,PlannerConfig(model='mock'),tmp_path/'s.json').select_system(payload())
 assert not (tmp_path/'s.json').exists()


def test_clean_planner_never_accepts_fallback_and_preserves_retry_limit():
 calls=[]
 def fail(**kwargs):calls.append(1);raise RuntimeError('connection unavailable')
 planner=NoFallbackPlanner(PlannerConfig(model='mock',max_attempts=2),client=SimpleNamespace(responses=SimpleNamespace(create=fail)))
 planner.log_key='new_clean_run'
 with pytest.raises(CleanDecisionUnavailable):planner.select_system(payload())
 assert len(calls)==2


def test_direct_missing_checkpoint_no_generation(tmp_path):
 checkpoint=tmp_path/'checkpoint';(checkpoint/'checkpoints').mkdir(parents=True);(checkpoint/'checkpoints/last.ckpt').write_text('version https://git-lfs.github.com/spec/v1')
 with pytest.raises(ValueError):generate_direct(tmp_path/'output',checkpoint,46,8,runner=lambda **kwargs:pytest.fail('must not generate'))
 assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('policy_name',['random','linucb','direct'])
def test_small_runner_budgets_seal_resume_and_unused_slots(tmp_path,policy_name):
 source=tmp_path/'s.cif';structure().to(filename=source)
 config={'rounds':2,'seed':46,'generation_per_round':8,'evaluation_per_round':2,'variants':[policy_name],'physical':{'matcher':MATCHER}}
 pool={'executable_systems':POOL,'actions':[]};calls={'generate':0,'evaluate':0}
 class Pipeline:
  def generate(self,system,seed):calls['generate']+=1;return {'key':str(seed),'metadata':{'actual_generated_count':8}}
  def screen(self,g,system):return {'selected':[0]}
  def evaluate(self,g,system,screening,backend):
   if backend=='mattersim':assert (tmp_path/'seals'/f'{policy_name}.json').exists()
   calls['evaluate']+=1;row=physical_row(source,g['key']);row['backend']=backend;return [row]
 policy=RandomSystem(46) if policy_name!='linucb' else LinUCB(seed=46)
 runner=ExperimentRunner(tmp_path,config,pool,policy,Pipeline(),Journal(tmp_path))
 with pytest.raises(ValueError):runner.final_evaluate()
 runner.search();summary=runner.final_evaluate();before=deepcopy(calls)
 runner.search();runner.final_evaluate();assert calls==before
 metrics=summary[policy_name];assert metrics['logical_generation_slots']==16 and metrics['logical_evaluation_slots']==4
 assert metrics['chgnet']['unused_slots']==2
 assert [r['slot'] for rd in runner.load_rounds(policy_name) for r in rd['candidates']]==[1,3]


def test_exp006_archive_exclusion_and_clean_config():
 status=json.loads(Path('results/phase32_20261128/exp006_archive_status.json').read_text())
 assert status['execution_status']=='completed_with_fallback' and status['clean_gpt_feedback_ablation']=='invalid'
 c=json.loads(Path('configs/exp006b-clean-paired.json').read_text())
 assert c['seed']==45 and c['fallback_allowed'] is False and c['max_attempts_per_decision']==2


def test_direct_generation_output_and_budget_mocked(tmp_path,monkeypatch):
 from zipfile import ZipFile
 import materials_agent.search.baseline_experiment as module
 checkpoint=tmp_path/'checkpoint';(checkpoint/'checkpoints').mkdir(parents=True)
 (checkpoint/'checkpoints/last.ckpt').write_bytes(b'trusted fixture');(checkpoint/'config.yaml').write_text('fixture')
 old=module._hash
 monkeypatch.setattr(module,'_hash',lambda p:module.DIRECT_SHA256 if Path(p).name=='last.ckpt' else old(p))
 out=tmp_path/'generated'
 def fake(command,**kwargs):
  assert '--batch_size=8' in command and '--num_batches=1' in command
  properties=next(s for s in command if s.startswith('--properties_to_condition_on='))
  assert '250.0' in properties and 'chemical_system' not in properties
  raw=out/'raw';raw.mkdir()
  with ZipFile(raw/'generated_crystals_cif.zip','w') as z:
   for i in range(8):z.writestr(f'gen_{i}.cif',structure().to(fmt='cif'))
 rows=generate_direct(out,checkpoint,46,8,runner=fake)
 assert len(rows)==8 and all(r['parse_status']=='success' for r in rows)
 metadata=json.loads((out/'generation_metadata.json').read_text())
 assert metadata['actual_generated_count']==8 and metadata['conditioned_on_chemistry'] is False


def test_direct_rejection_no_free_replacements(tmp_path,monkeypatch):
 from materials_agent.search.physics import PhysicalPipeline
 from materials_agent.search.baseline_policies import MatterGenDirect
 pipeline=BaselinePipeline.__new__(BaselinePipeline);pipeline.direct=True;pipeline.evaluation_slots=2
 pipeline.pool={'executable_systems':POOL}
 generation={'directory':str(tmp_path/'physical'),'key':'generated'}
 (tmp_path/'physical/generation').mkdir(parents=True)
 def screen(self,g,system):
  return {'rows':[{'candidate_id':'outside','chemical_system_adherence':False,'eligible':False},
                   {'candidate_id':'inside','chemical_system':system,'chemical_system_adherence':system==POOL[0],
                    'eligible':system==POOL[0],'spe_status':'success','spe_signed_hull_distance_ev_atom':.2}], 'selected':[]}
 monkeypatch.setattr(PhysicalPipeline,'screen',screen)
 result=pipeline.screen(generation,POOL[0])
 assert len(result['rows'])==2 and result['outside_supported_chemical_space_count']==1
 assert len(result['selected'])==1 # unused slots remain unused, no replacements
 assert MatterGenDirect().select_system(payload())['system_is_routing_placeholder']


def test_reliability_run_requires_explicit_approval(tmp_path,monkeypatch):
 from materials_agent.search import api_reliability
 monkeypatch.setattr(api_reliability,'prepare',lambda root:{})
 monkeypatch.setattr('sys.argv',['api_reliability','--stage','run','--output-dir',str(tmp_path)])
 with pytest.raises(SystemExit):api_reliability.main()


def test_baseline_entrypoint_exports_shared_runner_summary(tmp_path,monkeypatch):
 import materials_agent.search.baseline_experiment as module
 class Pipeline:
  def __init__(self,*args,**kwargs):pass
  def generate(self,system,seed):return {'key':str(seed),'metadata':{'actual_generated_count':8}}
  def screen(self,g,system):return {'selected':[],'rows':[]}
  def evaluate(self,*args):return []
  def close(self):pass
 monkeypatch.setattr(module,'BaselinePipeline',Pipeline)
 monkeypatch.setattr('sys.argv',['baseline_experiment','--policy','random','--output-dir',str(tmp_path),'--seed','46'])
 module.main()
 summary=json.loads((tmp_path/'summary.json').read_text())
 assert summary['methods']['random']['logical_generation_slots']==16
 assert summary['methods']['random']['chgnet']['unused_slots']==4
 assert summary['costs']['api_calls']==0


def test_clean_launch_requires_passing_reliability_and_approval(tmp_path,monkeypatch):
 from materials_agent.search import clean_experiment
 monkeypatch.setattr('sys.argv',['clean_experiment','--output-dir',str(tmp_path),'--stage','all'])
 with pytest.raises(SystemExit):clean_experiment.main()
 assert (tmp_path/'prepared.json').exists() and not (tmp_path/'operations').exists()
