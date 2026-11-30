"""Synthetic CPU regression fixtures for bounded remediation and safe feedback."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import pytest
from pymatgen.core import Lattice,Structure

from materials_agent.evaluation.v3.remediation_pilot import select_large_references,evaluate_bounded_reference
from materials_agent.evaluation.v3.reference_cache import ReferenceEnergyCache
from materials_agent.evaluation.v3.eos import EOSConfig
from materials_agent.evaluation.v3.local_hull import evaluate_local_hull
from materials_agent.evaluation.v3.diagnostic_feedback import build_feedback
from materials_agent.tools.mattergen_conditioned import parse_outputs,ConditionedGenerationConfig


def reference(key,n=70):
    return {'reference_id':key,'structure_sha256':key,'structure':{'sites':[None]*n}}


def test_shared_large_priority_dedup_and_global_budget():
    a={'records':[reference(str(i)) for i in range(22)],'dft_distances':{str(i):i/100 for i in range(22)}}
    selected,excluded=select_large_references([a,a])
    assert len(selected)==20 and len(excluded)==2
    assert 2*len(selected)==40
    assert [x['record']['reference_id'] for x in selected]==[str(i) for i in range(20)]
    assert select_large_references([a,a])==(selected,excluded)
    with pytest.raises(ValueError): select_large_references([a],21)
    with pytest.raises(ValueError): select_large_references([a],-1)


def test_retry_one_separate_key_preserves_original_and_replays(tmp_path,monkeypatch):
    from materials_agent.evaluation.v3 import reference_cache
    s=Structure(Lattice.cubic(3),['C'],[[0,0,0]])
    calls=[]
    def relax(structure,calc,cfg):
        calls.append(cfg.max_ionic_steps)
        return structure,{'converged':False,'total_energy_ev':-1,'steps':cfg.max_ionic_steps}
    monkeypatch.setattr(reference_cache,'relax_equilibrium',relax)
    cache=ReferenceEnergyCache(tmp_path,{'backend':'fixture'},'v',EOSConfig())
    selected,attempts=evaluate_bounded_reference(s,'C',cache,object(),retry_allowed=True)
    original=(tmp_path/attempts[0]['cache_key']/'result.json').read_bytes()
    again,replayed=evaluate_bounded_reference(s,'C',cache,object(),retry_allowed=True)
    assert calls==[300,900] and len(attempts)==2
    assert attempts[0]['cache_key']!=attempts[1]['cache_key']
    assert all(x['cache_hit'] for x in replayed)
    assert original==(tmp_path/attempts[0]['cache_key']/'result.json').read_bytes()
    assert again['status']=='not_converged'


def test_large_reference_no_retry(tmp_path,monkeypatch):
    from materials_agent.evaluation.v3 import reference_cache
    s=Structure(Lattice.cubic(3),['C'],[[0,0,0]])
    calls=[]
    monkeypatch.setattr(reference_cache,'relax_equilibrium',lambda s,c,cfg:(calls.append(1) or s,{'converged':False}))
    _,attempts=evaluate_bounded_reference(s,'C',ReferenceEnergyCache(tmp_path,{},'v'),object(),retry_allowed=False)
    assert len(calls)==len(attempts)==1


def energy(symbol,value,steps):
    return {'status':'success','source_id':symbol,'cache_key':symbol+str(steps),'composition':{symbol:1},
        'total_energy_ev':value,'reference_version':'v','calculation_identity':{'model':{'backend':'chgnet'},
          'relaxation':{'max_ionic_steps':steps,'fmax_ev_ang':.03,'optimizer':'FIRE'},'energy_convention':'raw'}}


def test_hull_accepts_only_declared_cap_variation_no_energy_changes():
    refs=[energy('B',-1,300),energy('C',-2,900)]
    candidate=energy('B',-1,300)
    old=deepcopy(refs)
    assert not evaluate_local_hull(refs,candidate,requested_elements=['B','C'])['valid']
    assert evaluate_local_hull(refs,candidate,requested_elements=['B','C'],allowed_step_limits=[300,900])['valid']
    assert refs==old
    refs[1]['calculation_identity']['relaxation']['fmax_ev_ang']=.1
    assert not evaluate_local_hull(refs,candidate,requested_elements=['B','C'],allowed_step_limits=[300,900])['valid']
    refs[1]=energy('C',-2,1200)
    assert not evaluate_local_hull(refs,candidate,requested_elements=['B','C'],allowed_step_limits=[300,900])['valid']
    refs[1]=energy('C',-2,900)
    refs[1]['calculation_identity']['model']['backend']='mattersim'
    assert not evaluate_local_hull(refs,candidate,requested_elements=['B','C'],allowed_step_limits=[300,900])['valid']


def feedback_row():
    return {'candidate_id':'c','attempt':1,'backend':'chgnet','formula':'BC',
      'energy_record':{'status':'success','composition':{'B':1,'C':1},
        'calculation_identity':{'model':{'backend':'chgnet'}}},
      'components':{'element':True,'near_hull_local':None,'unique':True,'novel':False,'bulk_modulus':True},
      'status':'non_hit','eos':{'status':'success','bulk_modulus_gpa':220},
      'hull_sensitivity':{'expanded_all':{'valid':True,'signed_reference_hull_distance_ev_atom':.02,
          'failed_or_missing_references':2,'approximate':True,'decomposition':[]}}}


def test_feedback_determinism_scalar_inclusion_missing_coverage_and_collisions():
    r=feedback_row();scalar,diagnostic=build_feedback([r],novelty_collisions={'c':['mp-test']})
    assert scalar==diagnostic['scalar'] and scalar['confirmed_non_hits']==1
    assert scalar['constraints']['near_hull_local']['missing']==1
    assert scalar['constraints']['near_hull_local']['pass_rate'] is None
    assert diagnostic['candidates'][0]['novelty_collision_ids']==['mp-test']
    assert 'near_hull_lower_bound_rejection' not in diagnostic['candidates'][0]['failure_modes']
    assert build_feedback([r],novelty_collisions={'c':['mp-test']})==(scalar,diagnostic)
    json.dumps(diagnostic,allow_nan=False)


def test_feedback_rejects_mattersim_even_forged_outer_label_and_duplicates():
    r=feedback_row();r['backend']='mattersim'
    with pytest.raises(ValueError):build_feedback([r])
    r=feedback_row();r['energy_record']['calculation_identity']['model']['backend']='mattersim'
    with pytest.raises(ValueError):build_feedback([r])
    with pytest.raises(ValueError):build_feedback([feedback_row(),feedback_row()])


def test_empty_feedback_has_null_statistics_not_zeros():
    scalar,diagnostic=build_feedback([])
    assert scalar['bulk_modulus_gpa']['mean'] is None
    assert scalar['signed_hull_distance_ev_atom']['valid_samples']==0
    assert diagnostic['candidates']==[]


def test_feedback_distinguishes_lower_bound_rejection_from_missing_stability():
    r=feedback_row();r['components']['near_hull_local']=False
    r['hull_sensitivity']['expanded_all']['signed_reference_hull_distance_ev_atom']=.2
    scalar,diagnostic=build_feedback([r])
    assert scalar['constraints']['near_hull_local']['fail']==1
    assert 'near_hull_lower_bound_rejection' in diagnostic['candidates'][0]['failure_modes']
    assert 'stability_unavailable_or_reference_incomplete' not in diagnostic['candidates'][0]['failure_modes']


def test_feedback_missing_and_failed_samples_do_not_become_physical_zeros():
    r=feedback_row();r['energy_record']['status']='failed';r['energy_record']['error']='synthetic'
    r['eos']=None;r['components']['bulk_modulus']=None
    r['hull_sensitivity']['expanded_all']={'valid':False,'signed_reference_hull_distance_ev_atom':None}
    scalar,diagnostic=build_feedback([r])
    assert scalar['relaxation_failures']==1
    assert scalar['bulk_modulus_gpa']['valid_samples']==0
    assert scalar['bulk_modulus_gpa']['mean'] is None
    assert scalar['signed_hull_distance_ev_atom']['missing_samples']==1
    assert 'candidate_relaxation_failed_or_unconverged' in diagnostic['candidates'][0]['failure_modes']


def test_generation_experiment_prefix_preserves_default(tmp_path):
    from zipfile import ZipFile
    structure=Structure(Lattice.cubic(3),['V'],[[0,0,0]])
    z=tmp_path/'s.zip'
    with ZipFile(z,'w') as f:f.writestr('gen_0.cif',structure.to(fmt='cif'))
    assert parse_outputs(z,tmp_path/'a',1)[0]['candidate_id'].startswith('exp002_')
    assert parse_outputs(z,tmp_path/'b',1,candidate_prefix='exp003')[0]['candidate_id'].startswith('exp003_')
    with pytest.raises(ValueError):ConditionedGenerationConfig(candidate_prefix='../bad')
