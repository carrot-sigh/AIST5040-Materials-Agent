import csv
import json
from dataclasses import replace

import pytest
from pymatgen.core import Lattice, Structure

from materials_agent.evaluation.evaluator import BenchmarkConfig, run_benchmark, selected_rows
from materials_agent.evaluation.metrics import aggregate, budget_curve


def fixture_run(tmp_path, legacy=False):
    run = tmp_path / 'source'
    run.mkdir()
    (run / 'relaxed').mkdir()
    structures = [Structure(Lattice.cubic(4), ['Na'], [[0, 0, 0]]),
                  Structure(Lattice.cubic(4), ['Na'], [[0.5, 0.5, 0.5]]),
                  Structure(Lattice.cubic(5), ['Cl'], [[0, 0, 0]])]
    records = []
    for i, structure in enumerate(structures):
        path = run / 'relaxed' / f'c{i}.cif'
        structure.to(filename=str(path), fmt='cif')
        records.append(dict(candidate_id=f'c{i}', relaxation_status='success', relaxed_cif=f'relaxed/c{i}.cif'))
    records.append(dict(candidate_id='failure', relaxation_status='failed', relaxed_cif=''))
    (run / 'selected_candidates.json').write_text(json.dumps([{'candidate_id': r['candidate_id']} for r in records]))
    (run / 'run_config.json').write_text(json.dumps({'synthetic': False}))
    (run / 'summary.json').write_text(json.dumps({'relaxation_attempts': 4, 'total_runtime_seconds': 2}))
    with (run / ('screening.csv' if legacy else 'relaxation_results.csv')).open('w') as h:
        writer = csv.DictWriter(h, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return run


class FixtureBackend:
    """Synthetic metric outputs for aggregation tests only."""
    def evaluate(self, structure, output):
        structure.to(filename=str(output), fmt='cif')
        return structure, -1.0

    def stability(self, structure, energy):
        return 0.01

    def reference_structures(self, structure):
        return []


def test_intersection_duplicates_failures_curve_replay(tmp_path):
    run = fixture_run(tmp_path)
    config = BenchmarkConfig(run, tmp_path / 'out', budget=8, backend='mattersim')
    result = run_benchmark(config, backend=FixtureBackend())
    assert result['sun_count'] == 2
    assert result['stable_count'] == 3
    assert result['unique_count'] == 2
    assert result['attempts'] == 4 and result['budget_shortfall'] == 4
    rows = list(csv.DictReader((config.output_dir / 'metrics_by_budget.csv').open()))
    assert [int(r['sun_count']) for r in rows] == [1, 1, 2, 2, 2, 2, 2, 2]
    candidate_rows = list(csv.DictReader((config.output_dir / 'per_candidate_results.csv').open()))
    assert candidate_rows[1]['duplicate_of'] == 'c0'
    again = replace(config, output_dir=tmp_path / 'again')
    assert run_benchmark(again, backend=FixtureBackend())['sun_count'] == 2
    for key in ('stable', 'unique', 'novel', 'sun'):
        assert result[key + '_count'] == run_benchmark(replace(config, output_dir=tmp_path / key), backend=FixtureBackend())[key + '_count']


def test_missing_reference_structure_only_and_legacy(tmp_path):
    run = fixture_run(tmp_path, legacy=True)
    result = run_benchmark(BenchmarkConfig(run, tmp_path / 'out', budget=8))
    assert result['sun_count'] is None
    assert result['stable_count'] is None and result['novel_count'] is None
    assert result['unique_count'] == 2
    assert result['gpu_compute_seconds'] is None


@pytest.mark.parametrize('mode', ['missing_cif', 'incomplete', 'missing_stability', 'synthetic'])
def test_unavailable_does_not_become_zero(tmp_path, mode):
    run = fixture_run(tmp_path)
    backend = FixtureBackend()
    if mode == 'missing_cif':
        (run / 'relaxed/c0.cif').unlink()
    elif mode == 'incomplete':
        path = run / 'selected_candidates.json'
        path.write_text(json.dumps([{'candidate_id': 'unknown'}]))
    elif mode == 'synthetic':
        (run / 'run_config.json').write_text('{"synthetic": true}')
    else:
        backend.stability = lambda *args: None
    result = run_benchmark(BenchmarkConfig(run, tmp_path / 'out', backend='mattersim'), backend=backend)
    assert result['sun_count'] is None
    assert result['stable_count'] is None


def test_aggregation_intersection_and_unknown():
    rows = [dict(stable=True, unique=False, novel=True, sun=False),
            dict(stable=True, unique=True, novel=False, sun=False),
            dict(stable=True, unique=True, novel=True, sun=True)]
    assert aggregate(rows, 3)['sun_count'] == 1
    assert budget_curve(rows, 8)[-1]['sun_count'] == 1
    rows[0]['stable'] = rows[0]['sun'] = None
    assert aggregate(rows, 3)['sun_count'] is None


def test_candidate_mapping_rejects_duplicate_ids(tmp_path):
    run = fixture_run(tmp_path)
    (run / 'selected_candidates.json').write_text('[{"candidate_id":"c0"},{"candidate_id":"c0"}]')
    with pytest.raises(ValueError, match='duplicate'):
        selected_rows(run)


def test_no_overwrite(tmp_path):
    run = fixture_run(tmp_path)
    output = tmp_path / 'out'
    output.mkdir()
    with pytest.raises(FileExistsError):
        run_benchmark(BenchmarkConfig(run, output))


def test_reference_lfs_pointer_refused_without_imports(tmp_path):
    from materials_agent.evaluation.mattersim_backend import MatterSimBackend
    checkpoint = tmp_path / 'weights'
    checkpoint.write_text('fixture')
    reference = tmp_path / 'ref.gz'
    reference.write_text('version https://git-lfs.github.com/spec/v1')
    with pytest.raises(ValueError, match='Git LFS'):
        MatterSimBackend(checkpoint, reference=reference)


def test_mattersim_adapter_calls_official_relaxer_with_local_weights(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from materials_agent.evaluation.mattersim_backend import MatterSimBackend
    checkpoint = tmp_path / 'weights.pth'
    checkpoint.write_text('fixture, never loaded')
    structure = Structure(Lattice.cubic(4), ['Na'], [[0, 0, 0]])
    calls = []
    def relax(structures, **kwargs):
        calls.append(kwargs)
        return structures, [-4.5]
    monkeypatch.setitem(sys.modules, 'mattergen.evaluation.utils.relaxation', SimpleNamespace(relax_structures=relax))
    backend = MatterSimBackend(checkpoint)
    output = tmp_path / 'out.cif'
    final, energy = backend.evaluate(structure, output)
    assert energy == -4.5 and final == structure and output.is_file()
    assert calls == [{'device': 'cpu', 'potential_load_path': str(checkpoint.resolve())}]
    assert backend.stability(final, energy) is None
    assert backend.reference_structures(final) is None
    def incomplete(*args, **kwargs):
        return [], []
    monkeypatch.setitem(sys.modules, 'mattergen.evaluation.utils.relaxation', SimpleNamespace(relax_structures=incomplete))
    with pytest.raises(ValueError, match='incomplete'):
        backend.evaluate(structure, output)


def test_energy_reference_must_be_explicitly_compatible(tmp_path):
    run = fixture_run(tmp_path)
    config = BenchmarkConfig(run, tmp_path/'out', backend='mattersim', reference=tmp_path/'ref',
                             reference_name='corpus', reference_version='v1')
    with pytest.raises(ValueError, match='energy convention'):
        run_benchmark(config)


def test_matching_errors_are_unavailable_and_recorded(tmp_path):
    run = fixture_run(tmp_path)
    backend = FixtureBackend()
    def fail(*args):
        raise ValueError('fixture reference incompatible')
    backend.stability = fail
    result = run_benchmark(BenchmarkConfig(run, tmp_path/'out', backend='mattersim'), backend=backend)
    assert result['sun_count'] is None
    errors = [json.loads(line) for line in (tmp_path/'out/evaluation_errors.jsonl').read_text().splitlines()]
    assert errors[0]['candidate_id'] == 'c0' and errors[0]['stage'] == 'stability'
