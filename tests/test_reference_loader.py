import gzip
import hashlib
import io
import pickle
from pathlib import Path

import lmdb
import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.entries.computed_entries import ComputedStructureEntry, EnergyAdjustment

from materials_agent.evaluation import reference_loader as loader


def archive(tmp_path, *, historical=True, omit=None):
    structure = Structure(Lattice.cubic(4), ['Li', 'F'], [[0,0,0], [.5,.5,.5]])
    entry = ComputedStructureEntry(structure, -6, entry_id='fixture-LiF',
                                   energy_adjustments=[EnergyAdjustment(-.648, name='TRI110PBE')],
                                   parameters={'run_type': 'GGA', 'hubbards': {}},
                                   data={'material_id': 'fixture-1'})
    raw = entry.as_dict()
    if historical:
        raw['@module'] = 'pymatgen.core.entries'
        for adjustment in raw['energy_adjustments']:
            adjustment['@module'] = 'pymatgen.core.entries'
    records = {'name': 'TRI2024correction', 'chemical_systems': ['F-Li'],
               'F-Li.reduced_formulas': ['LiF'], 'F-Li.LiF.length': 1, 'F-Li.LiF.0': raw}
    path = tmp_path/'fixture.lmdb'
    with lmdb.open(str(path), subdir=False, map_size=1048576) as env:
        with env.begin(write=True) as txn:
            for key, value in records.items():
                if key != omit:
                    txn.put(key.encode(), pickle.dumps(value))
    compressed = tmp_path/'fixture.gz'
    with path.open('rb') as source, gzip.open(compressed, 'wb') as target:
        target.write(source.read())
    return compressed, entry, raw


@pytest.mark.parametrize('historical', [False, True])
def test_metadata_lookup_preservation_single_open_cleanup(tmp_path, monkeypatch, historical):
    path, expected, raw = archive(tmp_path, historical=historical)
    opened=[]
    real_open=loader.lmdb.open
    def counted(*args, **kwargs):
        assert kwargs['readonly'] and kwargs['lock']
        opened.append(args[0])
        return real_open(*args, **kwargs)
    monkeypatch.setattr(loader.lmdb, 'open', counted)
    parents=tmp_path/'temps'
    parents.mkdir()
    reference=loader._read_verified_archive(path, temp_parent=parents)
    assert len(opened)==1
    assert reference.name=='TRI2024correction' and len(reference)==1
    a=reference.entries_by_chemsys['F-Li'][0]
    b=reference.entries_by_reduced_formula['LiF'][0]
    for actual in [a,b,next(iter(reference))]:
        assert actual.entry_id==expected.entry_id
        assert actual.composition==expected.composition and actual.structure==expected.structure
        assert actual.uncorrected_energy==expected.uncorrected_energy
        assert actual.energy==pytest.approx(expected.energy)
        assert actual.correction==pytest.approx(expected.correction)
        assert actual.parameters==expected.parameters and actual.data==expected.data
        assert [(x.name,x.value,x.description) for x in actual.energy_adjustments]==[(x.name,x.value,x.description) for x in expected.energy_adjustments]
    reference.impl.cleanup()
    reference.impl.cleanup()
    assert list(parents.iterdir())==[]


def test_public_reader_pinned_trust_gate_and_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        loader.load_reference(tmp_path/'absent')
    pointer=tmp_path/'pointer.gz'
    pointer.write_text('version https://git-lfs.github.com/spec/v1')
    with pytest.raises(ValueError, match='Git LFS'):
        loader.load_reference(pointer)
    path, _, _=archive(tmp_path)
    with pytest.raises(ValueError, match='untrusted'):
        loader.load_reference(path)


def test_public_reader_fixture_digest_for_verified_path(tmp_path,monkeypatch):
    path, expected, _=archive(tmp_path)
    monkeypatch.setattr(loader, 'TRI2024_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    ref=loader.load_reference(path)
    assert next(iter(ref)).energy==expected.energy
    folder=Path(ref.impl.env.path()).parent
    ref.impl.cleanup()
    assert not folder.exists()


@pytest.mark.parametrize('mode',['gzip','missing_index'])
def test_corrupt_input_cleans_temporary_files(tmp_path,mode):
    parents=tmp_path/'temps'
    parents.mkdir()
    if mode=='gzip':
        path=tmp_path/'corrupt.gz'
        path.write_bytes(b'not gzip')
    else:
        path,_,_=archive(tmp_path,omit='F-Li.reduced_formulas')
    with pytest.raises((ValueError,OSError,EOFError,lmdb.Error)):
        loader._read_verified_archive(path,temp_parent=parents)
    assert list(parents.iterdir())==[]


def test_only_specific_historical_classes_are_mapped():
    assert loader._translate_mson({'@module':'other','@class':'EnergyAdjustment'})['@module']=='other'
    with pytest.raises(ValueError,match='unverified'):
        loader._translate_mson({'@module':'pymatgen.core.entries','@class':'Unknown'})
    with pytest.raises(pickle.UnpicklingError,match='global forbidden'):
        loader._DataUnpickler(io.BytesIO(pickle.dumps(Path('/tmp')))).load()


def test_deterministic_loading_and_gc_cleanup(tmp_path):
    import gc
    path,_,_=archive(tmp_path)
    values=[]
    for _ in range(2):
        ref=loader._read_verified_archive(path)
        folder=Path(ref.impl.env.path()).parent
        values.append(next(iter(ref)).as_dict())
        del ref
        gc.collect()
        assert not folder.exists()
    assert values[0]==values[1]


def test_official_energy_capability_parity(tmp_path):
    from mattergen.evaluation.reference.reference_dataset import ReferenceDataset
    from mattergen.evaluation.metrics.evaluator import MetricsEvaluator
    from mattergen.evaluation.reference.correction_schemes import TRI110Compatibility2024
    from mattergen.evaluation.utils.vasprunlike import VasprunLike
    from materials_agent.evaluation.mattersim_backend import MatterSimBackend
    scheme=TRI110Compatibility2024()
    structures=[Structure(Lattice.cubic(4),[x],[[0,0,0]]) for x in ['Li','F']]
    structures.append(Structure(Lattice.cubic(4),['Li','F'],[[0,0,0],[.5,.5,.5]]))
    entries=[VasprunLike(s,e).get_computed_entry(energy_correction_scheme=scheme) for s,e in zip(structures,[-2,-2,-6])]
    for i,entry in enumerate(entries): entry.data['material_id']=str(i)
    ref=ReferenceDataset.from_entries('TRI2024correction',entries)
    checkpoint=tmp_path/'weights'
    checkpoint.touch()
    backend=MatterSimBackend(checkpoint)
    backend.reference=ref
    for energy in [-6,-5.5]:
        official=MetricsEvaluator.from_structures_and_energies([structures[-1]],[energy],reference=ref,energy_correction_scheme=scheme)
        assert backend.stability(structures[-1],energy)==pytest.approx(official.energy_capability.energy_above_hull[0])


def test_missing_entry_is_not_replaced_by_zero(tmp_path):
    path,_,_=archive(tmp_path,omit='F-Li.LiF.0')
    ref=loader._read_verified_archive(path)
    try:
        with pytest.raises(ValueError,match='missing reference key'):
            ref.entries_by_reduced_formula['LiF']
    finally:
        ref.impl.cleanup()


@pytest.mark.parametrize('fail', [False, True])
def test_benchmark_closes_owned_backend_on_success_or_error(tmp_path,monkeypatch,fail):
    import json
    import materials_agent.evaluation.mattersim_backend as backend_module
    import materials_agent.evaluation.evaluator as evaluator_module
    closed=[]
    class Backend:
        def __init__(self,*args): pass
        def close(self): closed.append(True)
    monkeypatch.setattr(backend_module,'MatterSimBackend',Backend)
    root=tmp_path/'run'
    root.mkdir()
    for filename,value in [('selected_candidates.json',[]),('run_config.json',{}),('summary.json',{})]:
        (root/filename).write_text(json.dumps(value))
    (root/'relaxation_results.csv').write_text('candidate_id,relaxation_status\n')
    if fail:
        def fail_aggregate(*args): raise RuntimeError('fixture export failure')
        monkeypatch.setattr(evaluator_module,'aggregate',fail_aggregate)
    config=evaluator_module.BenchmarkConfig(root,tmp_path/'out',backend='mattersim')
    if fail:
        with pytest.raises(RuntimeError,match='fixture export'):
            evaluator_module.run_benchmark(config)
    else:
        evaluator_module.run_benchmark(config)
    assert closed==[True]
