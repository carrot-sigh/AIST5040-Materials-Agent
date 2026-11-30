"""CPU-only multi-round regressions; no real SDK, model or generator calls."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from pymatgen.core import Lattice, Structure
from materials_agent.search.journal import Journal, AmbiguousOperation, save
from materials_agent.search.registry import StructuralRegistry
from materials_agent.search.grounded_planner import GroundedPlanner, evidence_catalog, validate_grounded
from materials_agent.search.runtime import ExperimentRunner, aggregate
from materials_agent.search.policies import RandomSystem, LinUCB, MatterGenDirect, GPTOneShot
from materials_agent.agent.openai_planner import PlannerConfig

MATCHER={'allow_subset':False,'angle_tol':5,'attempt_supercell':False,'ltol':.2,'primitive_cell':True,'scale':True,'stol':.3}


def structure():return Structure(Lattice.cubic(3.5),['Si'],[[0,0,0]])


def test_journal_completed_replay_and_config(tmp_path):
    j=Journal(tmp_path); calls=[]
    assert j.run('x',{},lambda:calls.append(1) or {'result':7})=={'result':7}
    assert j.run('x',{},lambda:1)=={'result':7};assert calls==[1]
    with pytest.raises(ValueError):j.run('x',{'changed':True},lambda:1)


def test_journal_ambiguous_never_repeats(tmp_path):
    j=Journal(tmp_path);calls=[]
    def interrupted():calls.append(1);raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):j.run('paid',{},interrupted)
    with pytest.raises(AmbiguousOperation):j.run('paid',{},lambda:calls.append(2))
    assert calls==[1]


def test_registry_supercell_equivalent_persistent(tmp_path):
    r=StructuralRegistry(tmp_path/'registry.json',MATCHER,'chgnet');s=structure()
    first=r.register('r1',s,qualifying={'operational':True,'conservative':None})
    supercell=s.copy();supercell.make_supercell([2,2,1])
    duplicate=r.register('r2',supercell,qualifying={'operational':True,'conservative':None})
    assert first['discovery_credit']['operational'] and not duplicate['discovery_credit']['operational']
    assert first['cluster_id']==duplicate['cluster_id'] and not duplicate['structurally_first']
    r=StructuralRegistry(tmp_path/'registry.json',MATCHER,'chgnet')
    assert r.register('r2',supercell,qualifying={'operational':True,'conservative':None})==duplicate
    with pytest.raises(ValueError):StructuralRegistry(tmp_path/'registry.json',MATCHER,'mattersim')


def test_first_qualifying_after_nonhit(tmp_path):
    r=StructuralRegistry(tmp_path/'r.json',MATCHER,'mattersim')
    r.register('failed_property',structure(),qualifying={'operational':False,'conservative':False})
    later=r.register('qualified',structure(),qualifying={'operational':True,'conservative':None})
    assert later['discovery_credit']['operational'] and later['first_seen']=='failed_property'
    assert not r.register('again',structure(),qualifying={'operational':True,'conservative':None})['discovery_credit']['operational']


def payload():
    p={'source_backend':'chgnet','allowed_action_pool':['B-C-Ti','B-N-V'], 'remaining_generation_budget':64,
       'remaining_evaluation_budget':16,'previous_selected_chemical_systems':[],
       'feedback_history':[{'scalar':{'hull':.25,'high_k':4}}]}
    p['evidence_catalog']=evidence_catalog(p);return p


def decision():return {'selected_chemical_system':'B-C-Ti','observed_physical_evidence':[{'evidence_id':'history.0.scalar.hull','value':.25}],
    'unverified_hypotheses':['A different chemistry might improve proximity.'],'decision_rationale':'Explore under uncertainty.',
    'identified_risks':['Incomplete reference coverage.']}


@pytest.mark.parametrize('mutation,expected',[
    (lambda d:d.update(selected_chemical_system='Fe'),'outside_action_pool'),
    (lambda d:d['observed_physical_evidence'][0].update(value=.02),'numerical_inconsistency'),
    (lambda d:d['observed_physical_evidence'][0].update(evidence_id='hidden'),'unknown_evidence'),
    (lambda d:d.pop('identified_risks'),'missing_or_extra'),
    (lambda d:d.update(decision_rationale='MatterSim proves success'),'unsupported_or_forbidden')])
def test_grounding_rejects(mutation,expected):
    d=decision();mutation(d);assert any(expected in x for x in validate_grounded(d,payload()))


def test_grounded_api_retry_usage_and_fallback():
    calls=[]
    def create(**params):
        calls.append(params)
        d=decision()
        if len(calls)==1:d['observed_physical_evidence'][0]['value']=9
        return SimpleNamespace(output_text=json.dumps(d),status='completed',model='mock-snapshot',id='id',
            usage=SimpleNamespace(input_tokens=20,output_tokens=10,total_tokens=30,input_tokens_details=SimpleNamespace(cached_tokens=0)))
    client=SimpleNamespace(responses=SimpleNamespace(create=create))
    planner=GroundedPlanner(PlannerConfig(model='mock',max_attempts=2,input_price_per_million=1,output_price_per_million=2),client=client)
    assert planner.select_system(payload())['decision_source']=='gpt';assert len(calls)==2
    assert planner.request_records[0]['grounding_issues'] and planner.request_records[-1]['total_tokens']==30
    client.responses.create=lambda **kw: (_ for _ in ()).throw(RuntimeError('outage'))
    assert planner.select_system(payload())['decision_source']=='deterministic_fallback'
    assert len(planner.request_records)==4


def test_grounding_budget_empty_and_backend():
    p=payload();d=decision();assert validate_grounded(d,p)==[]
    p['feedback_history']=[];p['evidence_catalog']={};assert validate_grounded(d,p)
    client=SimpleNamespace(responses=SimpleNamespace(create=lambda **kw:pytest.fail('unexpected API')))
    planner=GroundedPlanner(PlannerConfig(model='mock',max_attempts=1),client=client)
    p['remaining_generation_budget']=0
    with pytest.raises(ValueError):planner.select_system(p)


def test_baseline_policy_interfaces():
    p=payload()
    for policy in [RandomSystem(),LinUCB(),MatterGenDirect('B-C-Ti'),GPTOneShot(RandomSystem())]:
        assert policy.select_system(p)['selected_chemical_system'] in p['allowed_action_pool']
    assert RandomSystem(44).select_system(p)==RandomSystem(44).select_system(p)


def physical_row(source, cid):
    return {'candidate_id':cid,'attempt':1,'backend':'chgnet','original_cif':str(source),'formula':'Si',
        'energy_record':{'status':'success','calculation_identity':{'model':{'backend':'chgnet'}},
                        'composition':{'Si':1},'relaxed_cif':str(source),'error':None},
        'hull_sensitivity':{'expanded_all':{'valid':True,'signed_reference_hull_distance_ev_atom':.05,
                                         'failed_or_missing_references':1,'coverage':{},'decomposition':[]}},
        'eos':{'status':'success','bulk_modulus_gpa':220.},
        'components':{'element':True,'near_hull_local':None,'unique':True,'novel':True,'bulk_modulus':True},
        'status':'unresolved','sunp':None}


def test_full_mock_runner_resume_seal_budgets_isolation(tmp_path):
    source=tmp_path/'s.cif';structure().to(filename=source)
    config={'rounds':4,'seed':44,'generation_per_round':16,'evaluation_per_round':4,'physical':{'matcher':MATCHER}}
    action={'chemical_system':'B-C-Ti','executable':True,'backends':{'chgnet':{'successful':3,'failed':1}},
            'full_reference_count':4,'coverage':{'missing_subsystems':[]}}
    pool={'executable_systems':['B-C-Ti'],'actions':[action]}
    calls={'api':0,'gen':set(),'physics':set()}
    class Policy:
        def select_system(self,p):
            calls['api']+=1
            assert 'MatterSim' not in json.dumps(p) and 'relaxed_cif' not in json.dumps(p)
            assert len(p['previous_selected_chemical_systems'])==len(p['feedback_history'])
            return {'selected_chemical_system':'B-C-Ti','decision_source':'mock'}
    class Pipeline:
        def generate(self,system,seed):
            calls['gen'].add((system,seed));return {'key':str(seed),'metadata':{'actual_generated_count':16}}
        def screen(self,generation,system):return {'selected':list(range(4))}
        def evaluate(self,generation,system,screening,backend):
            if backend=='mattersim':
                assert all((tmp_path/'seals'/f'{v}.json').exists() for v in ['scalar','diagnostic'])
            calls['physics'].add((generation['key'],backend))
            rows=[physical_row(source,f'{generation["key"]}-{i}') for i in range(4)]
            for row in rows:
                row['backend']=backend;row['energy_record']['calculation_identity']['model']['backend']=backend
            return rows
    runner=ExperimentRunner(tmp_path,config,pool,Policy(),Pipeline(),Journal(tmp_path))
    with pytest.raises(ValueError):runner.final_evaluate()
    runner.search();assert calls['api']==7 and len(calls['gen'])==4
    runner.search();assert calls['api']==7
    result=runner.final_evaluate()
    for variant in result:
        assert result[variant]['logical_generation_slots']==64
        assert result[variant]['chgnet']['allocated_slots']==16
        assert result[variant]['chgnet']['operational_sunp']==1
        assert result[variant]['chgnet']['conservative_sunp'] is None
        assert result[variant]['chgnet']['unresolved_potential_hits']==1
    before=deepcopy(calls);runner.final_evaluate();assert calls==before
    path=tmp_path/'trajectories/scalar/round-1.json';data=json.loads(path.read_text());data['seed']=99;save(path,data)
    with pytest.raises(ValueError):runner.verify_seal('scalar')


def test_scalar_diagnostic_only_add_designated_fields(tmp_path):
    runner=ExperimentRunner.__new__(ExperimentRunner);runner.rounds=4;runner.config={'seed':44};runner.pool={'executable_systems':['B-C-Ti'],'actions':[]}
    rounds=[{'chemical_system':'B-C-Ti','mean_reward':.2,'feedback':{'scalar':{'source_backend':'chgnet','value':3},'diagnostic_candidates':[{'formula':'TiB'}]}}]
    a=runner.payload('scalar',rounds);b=runner.payload('diagnostic',rounds)
    b['feedback_variant']=a['feedback_variant'];b['feedback_history'][0].pop('diagnostic_candidates');b['evidence_catalog']=evidence_catalog(b)
    assert a==b


def test_unused_slot_curve():
    result=aggregate([],16)
    assert result['unused_slots']==16 and result['operational_nAUC']==0 and result['conservative_sunp']==0


def test_checkpoint_after_completed_stage_is_reused(tmp_path):
    j=Journal(tmp_path);calls={'generation':0,'relax':0}
    def generation():calls['generation']+=1;return {'structures':16}
    assert j.run('generation',{'seed':44},generation)['structures']==16
    # Simulate a process ending after the result is durable but before outer state advances.
    j=Journal(tmp_path)
    assert j.run('generation',{'seed':44},generation)['structures']==16
    def relax():calls['relax']+=1;return {'status':'failed','budget_consumed':1}
    assert j.run('relax',{'id':'one'},relax)['budget_consumed']==1
    j.run('relax',{'id':'one'},relax)
    assert calls=={'generation':1,'relax':1}


def test_corrupted_journal_result_rejected(tmp_path):
    j=Journal(tmp_path);j.run('x',{},lambda:{'energy':1.})
    file=next((tmp_path/'operations').glob('*/result.json'))
    data=json.loads(file.read_text());data['value']['energy']=0;save(file,data)
    with pytest.raises(ValueError,match='corrupt'):j.run('x',{},lambda:pytest.fail('must not repeat'))


def test_conservative_cluster_resolves_on_later_confirmation(tmp_path):
    r=StructuralRegistry(tmp_path/'r.json',MATCHER,'chgnet')
    a=r.register('one',structure(),qualifying={'operational':True,'conservative':None})
    b=r.register('two',structure(),qualifying={'operational':True,'conservative':True})
    def row(slot,reg,status):
        return {'slot':slot,'registry':reg,'energy_record':{'status':'success'},'eos':{'status':'success'},
            'endpoints':{'operational':{'components':{k:True for k in ['element','near_hull_local','unique','novel','bulk_modulus']}},
                         'conservative':{'status':status}}}
    metrics=aggregate([row(1,a,'unresolved'),row(2,b,'hit')],16)
    assert metrics['conservative_confirmed']==1 and metrics['unresolved_potential_hits']==0
    assert metrics['operational_sunp']==1 and metrics['conservative_sunp']==1


def test_registry_structure_translation_and_distinct_composition(tmp_path):
    r=StructuralRegistry(tmp_path/'r.json',MATCHER,'chgnet');s=structure()
    first=r.register('a',s,qualifying={'operational':True})
    s.translate_sites([0],[.2,.3,.4],frac_coords=True)
    assert r.register('translated',s,qualifying={'operational':True})['cluster_id']==first['cluster_id']
    other=Structure(Lattice.cubic(3.5),['C'],[[0,0,0]])
    assert r.register('different',other,qualifying={'operational':True})['cluster_id']!=first['cluster_id']
