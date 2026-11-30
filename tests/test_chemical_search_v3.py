"""CPU-only synthetic fixtures: dual endpoints, shared rewards and mocked GPT calls."""
from copy import deepcopy
import json
from types import SimpleNamespace
import pytest

from materials_agent.agent.chemical_system_planner import ChemicalSystemPlanner,validate_decision
from materials_agent.agent.openai_planner import PlannerConfig
from materials_agent.evaluation.v3.search_reward import candidate_reward,dual_endpoints,RewardConfig,reward_summary
from materials_agent.evaluation.v3.action_pool_pilot import bounded_manifest


def row():
    return {'candidate_id':'fixture','backend':'chgnet','energy_record':{'status':'success','calculation_identity':{'model':{'backend':'chgnet'}}},
        'components':{'element':True,'near_hull_local':None,'unique':True,'novel':True,'bulk_modulus':True},
        'hull_sensitivity':{'expanded_all':{'valid':True,'signed_reference_hull_distance_ev_atom':.02,
             'failed_or_missing_references':2,'coverage':{}}},'eos':{'status':'success','bulk_modulus_gpa':220}}


def payload():
    return {'allowed_action_pool':['B-C-Ti','B-N-V'],'remaining_generation_budget':16,'remaining_evaluation_budget':4,
        'feedback':{'scalar':{'source_backend':'chgnet'}},'feedback_variant':'scalar','previous_selected_chemical_systems':['B-C-Ti']}


def decision(system='B-N-V'):
    return {'selected_chemical_system':system,'reasoning':'synthetic','expected_advantage':'uncertain','identified_risks':'unknown'}


class Responses:
    def __init__(self,items):self.items=iter(items);self.calls=[]
    def create(self,**kwargs):
        self.calls.append(kwargs);item=next(self.items)
        if isinstance(item,Exception):raise item
        return SimpleNamespace(output_text=json.dumps(item),status='completed',model='fixture-model',id='r',
            usage=SimpleNamespace(input_tokens=100,output_tokens=10,total_tokens=110,input_tokens_details=SimpleNamespace(cached_tokens=20)))


def planner(items,**kwargs):
    r=Responses(items)
    return ChemicalSystemPlanner(PlannerConfig(model='fixture',max_attempts=2,input_price_per_million=.4,
        output_price_per_million=1.6,cached_input_price_per_million=.1),client=SimpleNamespace(responses=r),**kwargs),r


def test_operational_hit_not_conservative_hit_and_no_mutation():
    r=row();original=deepcopy(r);end=dual_endpoints(r)
    assert end['operational']['status']=='hit' and end['conservative']['status']=='unresolved'
    assert r==original
    r['hull_sensitivity']['expanded_all']['signed_reference_hull_distance_ev_atom']=.1
    r['components']['near_hull_local']=False
    assert dual_endpoints(r)['operational']['status']=='non_hit'


def test_missing_subsystem_blocks_conservative_positive():
    r=row();r['components']['near_hull_local']=True
    r['hull_sensitivity']['expanded_all'].update(failed_or_missing_references=0,coverage={'missing_subsystems':['B-N-V']})
    assert dual_endpoints(r)['conservative']['status']=='unresolved'


def test_reward_contributions_missing_and_failed():
    r=row();v=candidate_reward(r)
    assert 0<v['reward']<=1 and v['stability_distance_semantics']=='lower_bound'
    assert sum(v['weighted_contributions'].values())==v['reward']
    r['eos']=None
    assert candidate_reward(r)['weighted_contributions']['bulk_modulus']==0
    r['energy_record']['status']='failed'
    assert candidate_reward(r)['reward']==0
    r=row();r['components']['element']=False
    assert candidate_reward(r)['reward']==0
    with pytest.raises(ValueError):RewardConfig(stability_weight=-1)


def test_reward_monotonicity_and_model_isolation():
    r=row();higher=deepcopy(r);higher['hull_sensitivity']['expanded_all']['signed_reference_hull_distance_ev_atom']=.2
    assert candidate_reward(r)['reward']>candidate_reward(higher)['reward']
    r['energy_record']['calculation_identity']['model']['backend']='mattersim'
    with pytest.raises(ValueError):candidate_reward(r)
    assert reward_summary([])[0]['reward_statistics']['mean'] is None


def test_structured_decision_and_cost_recording(tmp_path):
    p,r=planner([decision()],request_log_path=tmp_path/'requests.jsonl')
    assert p.select_system(payload())['decision_source']=='gpt'
    assert len(r.calls)==1 and r.calls[0]['text']['format']['strict']
    assert p.request_records[0]['total_tokens']==110
    assert p.request_records[0]['total_cost_usd']==pytest.approx(.00005)
    assert json.loads((tmp_path/'requests.jsonl').read_text())['raw_output_text']


def test_invalid_membership_retry_limit_and_deterministic_fallback():
    p,r=planner([decision('Fe-O'),RuntimeError('synthetic api failure')])
    result=p.select_system(payload())
    assert result['decision_source']=='deterministic_fallback' and result['selected_chemical_system']=='B-N-V'
    assert len(r.calls)==2 and all(x['outcome']=='rejected_or_api_error' for x in p.request_records)
    with pytest.raises(ValueError):validate_decision({**decision(),'extra':1},['B-N-V'])
    with pytest.raises(ValueError):ChemicalSystemPlanner(PlannerConfig(model='x',max_attempts=3),client=object())


def test_budget_rejection_before_api_and_missing_credentials(monkeypatch):
    p,r=planner([]);v=payload();v['remaining_generation_budget']=15
    with pytest.raises(ValueError):p.select_system(v)
    assert not r.calls
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    with pytest.raises(ValueError,match='OPENAI_API_KEY'):ChemicalSystemPlanner(PlannerConfig(model='fixture',max_attempts=2))


def test_reference_cap_terminal_preservation_and_order():
    records=[{'reference_id':s,'chemical_system':s,'structure_sha256':s,'structure':{'sites':[None]}} for s in ['B','N','Ti','B-N-Ti']]
    m={'records':records,'dft_distances':{r['reference_id']:0 for r in records},'coverage':{'subsystem_counts':{r['chemical_system']:1 for r in records}},
       'nested_sets':{'expanded_all':[r['reference_id'] for r in records]}}
    assert bounded_manifest(m,set(),3)['included_structure_hashes']==['B','N','Ti']
    with pytest.raises(ValueError):bounded_manifest(m,set(),2)
    with pytest.raises(ValueError):bounded_manifest(m,set(),151)


def test_paired_payload_only_diagnostic_difference_and_no_paths():
    from materials_agent.evaluation.v3.paired_search import feedback_payload
    scalar={'source_backend':'chgnet','confirmed_hits':0}
    diag={'scalar':deepcopy(scalar),'candidates':[{'formula':'VB','competing_phases':[]}]}
    kwargs={'public_actions':[{'chemical_system':'B-N-V','missing_subsystems':['B-N-V']}],'reward':{'mean':.7}}
    a=feedback_payload(scalar,diag,variant='scalar',**kwargs)
    b=feedback_payload(scalar,diag,variant='diagnostic',**kwargs)
    assert a['feedback']['scalar']==b['feedback']['scalar']
    b['feedback'].pop('diagnostic_candidates');b['feedback_variant']='scalar'
    assert a==b
    assert scalar=={'source_backend':'chgnet','confirmed_hits':0}
    assert 'mattersim' not in json.dumps(a).lower()
    with pytest.raises(ValueError):feedback_payload(scalar,{'scalar':{}},variant='scalar',**kwargs)


def test_response_format_errors_and_same_action_allowed():
    p,r=planner([['not','schema'],decision('B-C-Ti')])
    assert p.select_system(payload())['selected_chemical_system']=='B-C-Ti'
    assert len(r.calls)==2 and p.request_records[0]['outcome']=='rejected_or_api_error'
    # Repeating the historical action is explicitly valid.
    assert p.request_records[1]['outcome']=='accepted'


def test_incomplete_response_is_not_accepted():
    p,r=planner([])
    def incomplete(**kwargs):
        r.calls.append(kwargs)
        return SimpleNamespace(output_text=json.dumps(decision()),status='incomplete',model='fixture',id='r',usage=None)
    r.create=incomplete
    assert p.select_system(payload())['decision_source']=='deterministic_fallback'
    assert len(r.calls)==2


def test_identical_actions_share_one_physical_round_but_equal_logical_budget(tmp_path,monkeypatch):
    from materials_agent.evaluation.v3 import paired_search
    from materials_agent.evaluation.v3.reference_cache import atomic_json
    from materials_agent.evaluation.v3.benchmark import _hash
    source=tmp_path/'source';source.mkdir()
    for filename in ['bounded_reference_manifest.json','chgnet_references.json','mattersim_references.json']:
        atomic_json(source/filename,{'synthetic':True})
    atomic_json(source/'run_config.json',{'chemical_system':'B-N-V','seed':42})
    root=tmp_path/'run';(root/'paired_replay').mkdir(parents=True)
    atomic_json(root/'paired_replay/both_decisions_saved.json',{'both_gpt_valid':True,
        'decisions':{p:{'selected_chemical_system':'B-N-V'} for p in ['scalar','diagnostic']}})
    entry={'chemical_system':'B-N-V','executable':True,'artifact_directory':str(source),
        'frozen_manifest_sha256':_hash(source/'bounded_reference_manifest.json'),
        'backends':{b:{'reference_report_sha256':_hash(source/f'{b}_references.json')} for b in ['chgnet','mattersim']}}
    atomic_json(root/'action_pool.json',{'actions':[entry],'replay_round_seed':43,'generation':{'generation_budget':16}})
    atomic_json(root/'paired_replay/run_config.json',{'pool_sha256':_hash(root/'action_pool.json')})
    calls=[]
    monkeypatch.setattr('subprocess.run',lambda command,**kwargs:calls.append(command))
    paired_search.execute(root)
    saved=json.loads((root/'paired_replay/execution_manifest.json').read_text())
    assert len(calls)==3 and saved['unique_physical_runs']==1
    assert saved['logical_budget_per_policy']=={'generated_total':32,'high_cost_attempts_total':8}
    assert sum(x['reuses_other_policy_physical_run'] for x in saved['policies'].values())==1
    assert saved['policies']['scalar']['physical_run']==saved['policies']['diagnostic']['physical_run']


def test_fallback_never_executes_real_search(tmp_path):
    from materials_agent.evaluation.v3.paired_search import execute
    from materials_agent.evaluation.v3.reference_cache import atomic_json
    atomic_json(tmp_path/'paired_replay/both_decisions_saved.json',{'both_gpt_valid':False})
    with pytest.raises(ValueError,match='bounded GPT failures'):execute(tmp_path)
