"""Synthetic integration fixtures only; no generation/model/API calls."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from materials_agent.tools.mattergen_conditioned import (
    ConditionedGenerationConfig, generate_conditioned, parse_outputs)
from materials_agent.evaluation.v3.discovery_pilot import prescreen, select_by_spe, evaluate_stage, classify_near_hull, validate_saved_results
from materials_agent.evaluation.v3.constraints import ElementConstraintConfig
from materials_agent.evaluation.v3.local_reference import structure_identity


def crystal(species=('B','C','Ti')):
    return Structure(Lattice.cubic(8),species,[[i/len(species)]*3 for i in range(len(species))])


def archive(path,structures):
    with ZipFile(path,'w') as z:
        for i,s in enumerate(structures): z.writestr(f'gen_{i}.cif',s.to(fmt='cif'))


def config():
    root=Path(__file__).resolve().parents[1]
    value=json.loads((root/'configs/exp002-high-k-pilot.json').read_text())
    value['element_config']=str(root/value['element_config'])
    return value


def test_parse_preserves_outputs_and_stable_candidate_contract(tmp_path):
    source=tmp_path/'source.zip';archive(source,[crystal(),crystal(('B','B','C','Ti'))])
    first=parse_outputs(source,tmp_path/'a',2);second=parse_outputs(source,tmp_path/'b',2)
    assert first==second
    assert first[0]['candidate']['formula']
    assert first[0]['candidate']['cif_path']==first[0]['cif_path']
    assert len(list((tmp_path/'a').glob('*.cif')))==2
    with pytest.raises(FileExistsError): parse_outputs(source,tmp_path/'a',2)


def test_invalid_cif_kept_and_count_and_archive_paths_checked(tmp_path):
    source=tmp_path/'bad.zip'
    with ZipFile(source,'w') as z:z.writestr('gen_0.cif','not a structure')
    rows=parse_outputs(source,tmp_path/'pool',1)
    assert rows[0]['parse_status']=='failed' and rows[0]['error']
    assert (tmp_path/'pool'/rows[0]['cif_path']).read_text()=='not a structure'
    with pytest.raises(ValueError,match='expected exactly'):parse_outputs(source,tmp_path/'count',2)
    with ZipFile(tmp_path/'traversal.zip','w') as z:z.writestr('../gen_0.cif','x')
    with pytest.raises(ValueError,match='archive members'):parse_outputs(tmp_path/'traversal.zip',tmp_path/'x',1)


def test_adapter_budget_exact_command_and_metadata(tmp_path):
    checkpoint=tmp_path/'checkpoint';(checkpoint/'checkpoints').mkdir(parents=True)
    (checkpoint/'checkpoints/last.ckpt').write_bytes(b'trusted fixture, not deserialized')
    (checkpoint/'config.yaml').write_text('fixture')
    cfg=ConditionedGenerationConfig(generation_budget=5,batch_size=4)
    commands=[]
    def run(command,**kwargs):
        commands.append(command)
        raw=Path(command[3]);raw.mkdir()
        archive(raw/'generated_crystals_cif.zip',[crystal()]*5)
        assert kwargs['env']['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']=='1'
    rows=generate_conditioned(tmp_path/'output',checkpoint,cfg,runner=run,
        expected_checkpoint_sha256=sha256(b'trusted fixture, not deserialized').hexdigest())
    metadata=json.loads((tmp_path/'output/generation_metadata.json').read_text())
    assert len(rows)==5 and metadata['effective_batch_size']*metadata['num_batches']==5
    assert '--num_batches=5' in commands[0] and '--batch_size=1' in commands[0]
    assert json.loads(next(s.split('=',1)[1] for s in commands[0] if s.startswith('--properties_to_condition_on=')))=={
        'chemical_system':'B-C-Ti','energy_above_hull':.05}
    assert metadata['status']=='success' and metadata['config']['seed']==42
    with pytest.raises(ValueError,match='hash mismatch'):generate_conditioned(tmp_path/'wrong',checkpoint)


def test_adapter_failure_is_recorded_without_retry(tmp_path):
    ckpt=tmp_path/'ckpt';(ckpt/'checkpoints').mkdir(parents=True)
    (ckpt/'checkpoints/last.ckpt').write_bytes(b'x');(ckpt/'config.yaml').write_text('x')
    calls=[]
    def fail(*args,**kwargs):calls.append(1);raise RuntimeError('synthetic failure')
    with pytest.raises(RuntimeError):
        generate_conditioned(tmp_path/'out',ckpt,runner=fail,expected_checkpoint_sha256=sha256(b'x').hexdigest())
    metadata=json.loads((tmp_path/'out/generation_metadata.json').read_text())
    assert metadata['status']=='failed' and len(calls)==1


def test_prescreen_chemistry_validity_dedup_and_visibility(tmp_path):
    archive(tmp_path/'source.zip',[crystal(),crystal(),crystal(('B','C')),crystal(('B','C','Os'))])
    rows=parse_outputs(tmp_path/'source.zip',tmp_path/'pool',4)
    screened=prescreen(rows,tmp_path/'pool',config(),ElementConstraintConfig())
    assert [r['eligible'] for r in screened]==[True,False,False,False]
    assert screened[1]['duplicate_of']==screened[0]['candidate_id']
    assert not screened[2]['chemical_system_adherence']
    assert not screened[3]['elemental_constraint_pass']
    assert all('mattersim' not in str(r).lower() for r in screened)


def test_spe_ranking_budget_failures_ties_and_no_benchmark_inputs():
    rows=[{'candidate_id':str(i),'eligible':True,'spe_status':'success','spe_signed_hull_distance_ev_atom':v}
          for i,v in enumerate([.2,.1,.1,float('nan')])]
    rows.append({'candidate_id':'failed','eligible':True,'spe_status':'failed'})
    assert [r['candidate_id'] for r in select_by_spe(rows,2)]==['1','2']
    assert select_by_spe(rows,0)==[]
    with pytest.raises(ValueError):select_by_spe(rows,-1)
    with pytest.raises(ValueError):select_by_spe(rows+[rows[0]],4)
    for bad in (0,-1,True):
        with pytest.raises(ValueError):ConditionedGenerationConfig(generation_budget=bad)


def test_structural_invalidity_prevents_screening(tmp_path):
    invalid=Structure(Lattice.cubic(8),['B','C','Ti'],[[0,0,0],[.03,0,0],[.5,.5,.5]])
    archive(tmp_path/'source.zip',[invalid])
    raw=parse_outputs(tmp_path/'source.zip',tmp_path/'pool',1)
    row=prescreen(raw,tmp_path/'pool',config(),ElementConstraintConfig())[0]
    assert row['chemical_system_adherence'] and row['elemental_constraint_pass']
    assert not row['structural_validity'] and not row['eligible']


def test_incomplete_hull_one_sided_bound_never_confirms_positive():
    hull={'valid':True,'signed_reference_hull_distance_ev_atom':.2,'failed_or_missing_references':8}
    assert classify_near_hull(hull,.1)['pass'] is False
    hull['signed_reference_hull_distance_ev_atom']=.05
    assert classify_near_hull(hull,.1)['pass'] is None
    hull['failed_or_missing_references']=0
    assert classify_near_hull(hull,.1)['pass'] is True
    hull['signed_reference_hull_distance_ev_atom']=.1
    assert classify_near_hull(hull,.1)['pass'] is False
    hull['valid']=False
    assert classify_near_hull(hull,.1)['pass'] is None


@pytest.mark.parametrize('first_failure',[False,True])
def test_shared_evaluator_integration_budget_and_independent_original_inputs(tmp_path,monkeypatch,first_failure):
    from ase.calculators.calculator import Calculator, all_changes
    from materials_agent.evaluation.v3 import discovery_pilot as pilot, reference_cache
    from materials_agent.evaluation import reference_loader
    cfg=config();cfg.update(generation_budget=3,high_cost_candidate_budget=2)
    (tmp_path/'generation').mkdir()
    archive(tmp_path/'generation/source.zip',[crystal(),crystal(('B','B','C','Ti')),crystal(('B','C','C','Ti'))])
    raw=parse_outputs(tmp_path/'generation/source.zip',tmp_path/'generation/candidate_pool',3)
    (tmp_path/'generation/candidate_manifest.json').write_text(json.dumps(raw))
    (tmp_path/'generation/generation_metadata.json').write_text(json.dumps({'status':'success','actual_generated_count':3,'config':{},'wall_seconds':0}))
    refrecords=[];manifestrecords=[]
    identity={'backend':'fixture'}
    for i,symbol in enumerate(['B','C','Ti']):
        s=crystal((symbol,));key=structure_identity(s)
        manifestrecords.append({'structure_sha256':key})
        refrecords.append({'source_id':symbol,'cache_key':key,'composition':{symbol:1},
            'status':'success','total_energy_ev':0,'calculation_identity':{
                'model':identity,'relaxation':{'fmax_ev_ang':.03,'max_ionic_steps':300,
                    'optimizer':'ASE FIRE default','filter':'ASE FrechetCellFilter default full cell zero external pressure'},
                'energy_convention':'raw_calculator_total_eV_no_DFT_corrections'},'reference_version':pilot.REFERENCE_VERSION})
    keys=[r['structure_sha256'] for r in manifestrecords]
    (tmp_path/'bounded_reference_manifest.json').write_text(json.dumps({'records':manifestrecords,
        'included_structure_hashes':keys,'nested_sets':{'expanded_all':keys},'coverage':{},'excluded_by_atom_cap':[]}))
    for backend in ('chgnet','mattersim'):
        from copy import deepcopy
        records=deepcopy(refrecords)
        for r in records:r['calculation_identity']['model']={'backend':backend}
        (tmp_path/f'{backend}_references.json').write_text(json.dumps({'model_identity':{'backend':backend},
            'records':records,'successful':3,'failed':0}))
    class SyntheticCalculator(Calculator):
        implemented_properties=['energy','forces']
        def calculate(self,atoms=None,properties=('energy',),system_changes=all_changes):
            super().calculate(atoms,properties,system_changes)
            self.results={'energy':-len(atoms),'forces':np.zeros((len(atoms),3))}
    monkeypatch.setattr(pilot,'make_calculator',lambda *a:SyntheticCalculator())
    monkeypatch.setattr(pilot,'checkpoints',lambda a:{'chgnet':Path('fake'),'mattersim':Path('fake')})
    monkeypatch.setattr(pilot,'model_identity',lambda backend,*a:{'backend':backend})
    calls=[]
    def relax(s,*args):
        calls.append(s.composition.as_dict())
        return s,{'converged':not first_failure or len(calls)%2==0,'total_energy_ev':-len(s)}
    monkeypatch.setattr(reference_cache,'relax_equilibrium',relax)
    monkeypatch.setattr(pilot,'evaluate_eos',lambda *a:SimpleNamespace(to_dict=lambda:{'status':'success','bulk_modulus_gpa':300}))
    monkeypatch.setattr(reference_loader,'load_reference',lambda *a:SimpleNamespace(
        entries_by_chemsys={},impl=SimpleNamespace(cleanup=lambda:None)))
    config_path=tmp_path/'config.json';config_path.write_text(json.dumps(cfg))
    args=SimpleNamespace(output_dir=tmp_path,cache_dir=tmp_path/'cache',device='cpu',reference=Path('fake'),config=config_path)
    evaluate_stage(args,cfg)
    summary=json.loads((tmp_path/'evaluation/summary.json').read_text())
    assert len(summary['selected_candidate_ids'])==2
    assert summary['single_point_attempts']==3
    for b in ('chgnet','mattersim'):
        assert summary['models'][b]['attempts']==2
    assert len(calls)==4 and calls[:2]==calls[2:]
    results=[json.loads((tmp_path/f'evaluation/{b}_candidate_results.json').read_text()) for b in ('chgnet','mattersim')]
    assert [r['original_cif_sha256'] for r in results[0]]==[r['original_cif_sha256'] for r in results[1]]
    if first_failure:
        assert summary['models']['chgnet']['unresolved_candidates']==1
        assert summary['models']['chgnet']['sunp_count'] is None
    else:
        assert summary['models']['chgnet']['sunp_count']==2
    validate_saved_results(args,cfg)
    validated=json.loads((tmp_path/'evaluation_validated/summary.json').read_text())
    assert validated['new_physics_calls_during_validation']==0
    assert len(calls)==4
    assert validated['models']['chgnet']['sunp_count']==summary['models']['chgnet']['sunp_count']
