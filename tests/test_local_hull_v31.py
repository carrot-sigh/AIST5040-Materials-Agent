from copy import deepcopy
from types import SimpleNamespace
import json

import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.entries.computed_entries import ComputedStructureEntry

from materials_agent.evaluation.v3.local_reference import subsystems, extract_reference, dft_nested_sets, provenance_metadata
from materials_agent.evaluation.v3.local_hull import evaluate_local_hull, classify_sunp, summarize_sunp
from materials_agent.evaluation.v3.reference_cache import ReferenceEnergyCache
from materials_agent.evaluation.v3.eos import EOSConfig


def structure(symbol='Li'):
    return Structure(Lattice.cubic(4), [symbol], [[0,0,0]])


def test_subsystems_binary_ternary_quaternary():
    assert subsystems(['Cl','Ca','Ca']) == ['Ca','Cl','Ca-Cl']
    assert len(subsystems('B-C-Ti')) == 7
    assert len(subsystems('Li-Na-Sb-Te')) == 15
    with pytest.raises(ValueError):
        subsystems('Xx')


def test_extraction_dedup_metadata_missing_terminal_and_order():
    a=ComputedStructureEntry(structure(),-2,entry_id='z')
    b=ComputedStructureEntry(structure(),-2,entry_id='a')
    source=SimpleNamespace(entries_by_chemsys={'Li':[a,b]})
    records,coverage=extract_reference(source,['Li','O'])
    assert len(records)==1
    assert records[0]['reference_id']=='a'
    assert len(records[0]['provenance'])==2
    assert records[0]['provenance'][0]['uncorrected_total_energy_ev']==-2
    assert coverage['missing_elemental_terminals']==['O']
    assert coverage['raw_count']==2
    assert extract_reference(source,['O','Li'])==(records,coverage)
    with pytest.raises(ValueError):
        extract_reference(source,['Li'],allowed_elements={'O'})


def row(key,composition,energy,status='success'):
    return dict(cache_key=key,source_id=key,composition=composition,total_energy_ev=energy,
                status=status,calculation_identity={'model':'fixture','convention':'raw_total'})


def references():
    return [row('Li','Li',0),row('O','O2',0),row('Li2O','Li2O',-6)]


def test_total_energy_signed_below_hull_and_mass_balance():
    refs=references()
    # At Li:O=2:1 hull energy=-2 eV/atom, not -6 eV/atom.
    candidate=row('candidate','Li2O',-4.5)
    result=evaluate_local_hull(refs,candidate,requested_elements={'Li','O'})
    assert result['valid']
    assert result['energy_above_hull_ev_atom']==pytest.approx(.5)
    assert sum(x['atomic_fraction'] for x in result['decomposition'])==pytest.approx(1)
    from pymatgen.core import Composition
    amounts={}
    for component in result['decomposition']:
        for element,count in Composition(component['formula']).as_dict().items():
            amounts[element]=amounts.get(element,0)+count*component['formula_units_per_candidate_cell']
    assert amounts==pytest.approx({'Li':2,'O':1})
    below=evaluate_local_hull(refs,row('lower','Li2O',-7.5),requested_elements={'Li','O'})
    assert below['signed_reference_hull_distance_ev_atom']==pytest.approx(-.5)
    assert below['energy_above_hull_ev_atom']==0
    assert below['below_reference_hull']


def test_missing_failed_terminal_and_incompatible_models():
    refs=references();refs[0]['status']='failed'
    result=evaluate_local_hull(refs,row('c','Li2O',-6),requested_elements={'Li','O'})
    assert not result['valid'] and result['energy_above_hull_ev_atom'] is None
    assert result['missing_elemental_terminals']==['Li']
    candidate=row('c','Li2O',-6);candidate['calculation_identity']={'model':'different'}
    assert not evaluate_local_hull(references(),candidate,requested_elements={'Li','O'})['valid']
    candidate=row('c','Li2O',-6);candidate['reference_version']='incompatible'
    assert not evaluate_local_hull(references(),candidate,requested_elements={'Li','O'})['valid']
    assert not evaluate_local_hull(references(),row('c','Li2O',-6,status='not_converged'),requested_elements={'Li','O'})['valid']


def test_failed_compound_is_flagged_approximate_not_hidden():
    refs=references();refs[-1]['status']='failed'
    result=evaluate_local_hull(refs,row('c','Li2O',-6),requested_elements={'Li','O'})
    assert result['valid'] and result['approximate']
    assert result['coverage_status']=='incomplete_computation'
    assert result['failed_or_missing_references']==1


def test_cache_isolation_invalidation_and_resumption(tmp_path,monkeypatch):
    from materials_agent.evaluation.v3 import reference_cache
    calls=[]
    def relax(s,calculator,config):
        calls.append(1)
        return s,{'converged':True,'total_energy_ev':-2}
    monkeypatch.setattr(reference_cache,'relax_equilibrium',relax)
    cache=ReferenceEnergyCache(tmp_path,{'name':'chgnet','checkpoint_sha256':'a'},'v1')
    first=cache.evaluate(structure(),'ref',object())
    assert first['total_energy_ev']==-2 and first['energy_per_atom_ev']==-2
    assert cache.evaluate(structure(),'alias')['cache_hit']
    assert len(calls)==1
    assert cache.key(structure())!=ReferenceEnergyCache(tmp_path,{'name':'mattersim','checkpoint_sha256':'a'},'v1').key(structure())
    assert cache.key(structure())!=ReferenceEnergyCache(tmp_path,{'name':'chgnet','checkpoint_sha256':'b'},'v1').key(structure())
    assert cache.key(structure())!=ReferenceEnergyCache(tmp_path,cache.model_identity,'v2').key(structure())
    assert cache.key(structure())!=ReferenceEnergyCache(tmp_path,cache.model_identity,'v1',EOSConfig(fmax_ev_ang=.02)).key(structure())
    from pathlib import Path
    Path(first['relaxed_cif']).write_text('corrupt')
    assert not cache.evaluate(structure(),'ref',object())['cache_hit']
    assert len(calls)==2


def test_cache_failure_not_usable_as_energy_and_no_unrequested_retry(tmp_path,monkeypatch):
    from materials_agent.evaluation.v3 import reference_cache
    def fail(*args):
        raise RuntimeError('fixture')
    monkeypatch.setattr(reference_cache,'relax_equilibrium',fail)
    cache=ReferenceEnergyCache(tmp_path,{'name':'fixture'},'v1')
    failure=cache.evaluate(structure(),'ref',object())
    assert failure['status']=='failed' and failure['total_energy_ev'] is None
    assert cache.evaluate(structure(),'ref')['cache_hit']


def test_sunp_conclusive_failure_and_unknown_counts():
    assert classify_sunp({'element':False,'hull':None})['status']=='non_hit'
    assert classify_sunp({'element':True,'hull':None})['status']=='unresolved'
    assert classify_sunp({'element':True,'hull':True})['status']=='hit'
    records=[classify_sunp({'property':False,'hull':None}),classify_sunp({'hull':None})]
    assert summarize_sunp(records)['sunp_count'] is None
    assert summarize_sunp(records)['unresolved_candidates']==1
    assert summarize_sunp(records[:1])['sunp_count']==0


def test_frozen_v2_source_hashes_unchanged():
    from hashlib import sha256
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    # Pinned from frozen_v2_protocol.json; no dependency on ignored local results.
    frozen={'prompts_v2.py':'93d9760257fdfd11b38ee04e9c08d704d5b031789bfc46099fb325b9a9794991',
            'openai_planner_v2.py':'015839934b218dd7d98de2f0003d1f77550edd5044a944ad023ee5d14c5f67d0',
            'openai_v2_experiment.py':'c604434bbf99e80d4a381e6e5fe38b44f4a7be9e9466aeaec853f0f9ea9bf7f8'}
    for filename,expected in frozen.items():
        assert sha256((root/'src/materials_agent/agent'/filename).read_bytes()).hexdigest()==expected


def test_invalid_and_outside_coverage_records_are_unavailable():
    assert not evaluate_local_hull(references(),row('c','Na',0),requested_elements={'Li','O'})['valid']
    bad=row('c','Li2O',float('nan'))
    assert not evaluate_local_hull(references(),bad,requested_elements={'Li','O'})['valid']
    del bad['total_energy_ev']
    assert not evaluate_local_hull(references(),bad,requested_elements={'Li','O'})['valid']
    with pytest.raises(ValueError):
        classify_sunp({})
    with pytest.raises(ValueError):
        classify_sunp({'hull':.1})


def test_hull_version_tracks_actual_energies_not_only_cache_key():
    refs=references()
    one=evaluate_local_hull(refs,row('c','Li2O',-6),requested_elements={'Li','O'})
    refs[-1]['total_energy_ev']=-5
    two=evaluate_local_hull(refs,row('c','Li2O',-6),requested_elements={'Li','O'})
    assert one['reference_hull_version']!=two['reference_hull_version']


def test_corrupt_cache_and_nonfinite_energy(tmp_path,monkeypatch):
    from pathlib import Path
    from materials_agent.evaluation.v3 import reference_cache
    cache=ReferenceEnergyCache(tmp_path,{'name':'fixture'},'v1')
    monkeypatch.setattr(reference_cache,'relax_equilibrium',lambda s,*a:(s,{'converged':True,'total_energy_ev':-2}))
    result=cache.evaluate(structure(),'ref',object())
    output=tmp_path/result['cache_key']/'result.json'
    output.write_text('{broken')
    with pytest.raises(ValueError,match='needs a calculator'):
        cache.evaluate(structure(),'ref')
    assert not cache.evaluate(structure(),'ref',object())['cache_hit']
    changed=structure();changed.scale_lattice(66)
    assert cache.key(changed)!=cache.key(structure())
    monkeypatch.setattr(reference_cache,'relax_equilibrium',lambda s,*a:(s,{'converged':True,'total_energy_ev':float('nan')}))
    bad=cache.evaluate(changed,'bad',object())
    assert bad['status']=='failed' and bad['total_energy_ev'] is None
    assert not list(tmp_path.rglob('.write-*'))


def test_cache_to_hull_integration_and_nested_selection(tmp_path,monkeypatch):
    from materials_agent.evaluation.v3 import reference_cache
    li=structure();oxygen=structure('O')
    compound=Structure(Lattice.cubic(4),['Li','Li','O'],[[0,0,0],[.5,.5,.5],[.25,.25,.25]])
    source=SimpleNamespace(entries_by_chemsys={
        'Li':[ComputedStructureEntry(li,0,entry_id='Li')],
        'O':[ComputedStructureEntry(oxygen,0,entry_id='O')],
        'Li-O':[ComputedStructureEntry(compound,-6,entry_id='Li2O')]})
    records,coverage=extract_reference(source,'Li-O')
    sets,_=dft_nested_sets(records)
    assert all(len(v)==3 for v in sets.values())
    monkeypatch.setattr(reference_cache,'relax_equilibrium',lambda s,*a:(s,{'converged':True,'total_energy_ev':-6 if len(s)==3 else 0}))
    cache=ReferenceEnergyCache(tmp_path,{'name':'fixture'},'version')
    refs=[cache.evaluate(s,cid,object()) for s,cid in [(li,'Li'),(oxygen,'O'),(compound,'Li2O')]]
    candidate=cache.evaluate(compound,'candidate')
    result=evaluate_local_hull(refs,candidate,requested_elements={'Li','O'},coverage=coverage)
    assert result['valid'] and result['energy_above_hull_ev_atom']==0
    assert candidate['cache_hit']
    assert provenance_metadata({'uncertainty':float('nan')})=={'uncertainty':{'nonfinite_metadata':'nan'}}


def test_proposed_policy_partition_and_pending_approval():
    from pathlib import Path
    from pymatgen.core import Element
    root=Path(__file__).resolve().parents[1]
    config=json.loads((root/'configs/benchmark-v31-elements-proposed.json').read_text())
    allowed,forbidden=map(set,[config['allowed_elements'],config['forbidden_elements']])
    assert not allowed & forbidden
    assert allowed | forbidden == {e.symbol for e in Element}
    assert config['frozen'] is False and config['approval'] is None
