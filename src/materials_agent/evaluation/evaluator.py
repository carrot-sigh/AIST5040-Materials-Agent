"""Independent post-selection evaluation of runtime and legacy Fixed artifacts."""
import argparse
from contextlib import ExitStack
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version, PackageNotFoundError
import json
import math
from pathlib import Path
from time import perf_counter

from .metrics import aggregate, budget_curve


@dataclass(frozen=True)
class BenchmarkConfig:
    run_dir: Path
    output_dir: Path
    budget: int = 8
    backend: str = 'structure-only'
    checkpoint: Path | None = None
    reference: Path | None = None
    reference_name: str | None = None
    reference_version: str | None = None
    reference_energy_convention: str | None = None
    correction: str = 'TRI2024'
    stability_threshold_ev_atom: float = 0.1
    device: str = 'cpu'
    max_candidates: int | None = None  # Smoke test; does not change budget denominator.


def read_json(path):
    return json.loads(path.read_text())


def _cif(run, value):
    if not value:
        raise FileNotFoundError('no CHGNet-relaxed CIF recorded')
    path = Path(value)
    choices = [path] if path.is_absolute() else [run / path, Path.cwd() / path]
    for choice in choices:
        resolved = choice.resolve()
        if resolved.is_relative_to(run.resolve()) and resolved.is_file():
            return resolved
    raise FileNotFoundError(f'relaxed CIF missing or outside source run: {value}')


def selected_rows(run):
    selected = read_json(run / 'selected_candidates.json')
    ids = [r['candidate_id'] for r in selected]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate selected candidate IDs')
    table = run / 'relaxation_results.csv'
    if not table.exists():
        table = run / 'screening.csv'
    with table.open(newline='') as handle:
        records = list(csv.DictReader(handle))
    by_id = {}
    for row in records:
        cid = row['candidate_id']
        if cid in by_id:
            raise ValueError('ambiguous result candidate IDs')
        by_id[cid] = row
    return [(cid, by_id.get(cid)) for cid in ids]


def run_benchmark(config: BenchmarkConfig, *, backend=None):
    with ExitStack() as resources:
        if type(config.budget) is not int or config.budget < 1:
            raise ValueError('positive budget required')
        if not math.isfinite(config.stability_threshold_ev_atom) or config.stability_threshold_ev_atom < 0:
            raise ValueError('invalid stability threshold')
        if config.backend not in ('structure-only', 'mattersim'):
            raise ValueError('unknown benchmark backend')
        if config.max_candidates is not None and config.max_candidates < 1:
            raise ValueError('max_candidates must be positive')
        if config.reference and not (config.reference_name and config.reference_version):
            raise ValueError('reference dataset name and version required')
        if config.reference and config.reference_energy_convention != 'DFT-PBE-MP-compatible':
            raise ValueError('explicit DFT-PBE-MP-compatible reference energy convention required')
        if config.backend == 'structure-only' and config.reference:
            raise ValueError('reference evaluation requires mattersim backend')
        started = perf_counter()
        pairs = selected_rows(config.run_dir)
        if len(pairs) > config.budget:
            raise ValueError('source run exceeds benchmark budget')
        if config.max_candidates:
            pairs = pairs[:config.max_candidates]
        source_config = read_json(config.run_dir / 'run_config.json')
        source_summary = read_json(config.run_dir / 'summary.json')
        config.output_dir.mkdir(parents=True, exist_ok=False)
        (config.output_dir / 'evaluated').mkdir()
        metadata = asdict(config)
        metadata.update(schema_version=1, structure_source='CHGNet-relaxed CIF',
                        evaluated_structure='MatterSim-relaxed' if config.backend == 'mattersim' else 'CHGNet-relaxed',
                        uniqueness_scope='first representative in attempt order within this run',
                        matcher={'implementation': 'pymatgen.StructureMatcher', 'ltol': 0.2, 'stol': 0.3,
                                 'angle_tol': 5, 'primitive_cell': True, 'scale': True,
                                 'attempt_supercell': False, 'allow_subset': False},
                        mattersim_relaxation={'implementation': 'mattergen.relax_structures',
                                             'optimizer': 'FIRE', 'filter': 'EXPCELLFILTER',
                                             'fmax_ev_ang': 0.05, 'step_limit': None,
                                             'checkpoint_reloaded_per_candidate': True},
                        rate_denominator='CHGNet attempts including failures',
                        synthetic=bool(source_config.get('synthetic', False)))
        metadata['versions'] = {}
        for name in ('mattergen', 'mattersim', 'pymatgen', 'ase', 'chgnet'):
            try:
                metadata['versions'][name] = version(name)
            except PackageNotFoundError:
                metadata['versions'][name] = None
        for key in ('checkpoint', 'reference'):
            path = getattr(config, key)
            if path and path.is_file():
                digest = sha256()
                with path.open('rb') as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                        digest.update(chunk)
                metadata[key + '_sha256'] = digest.hexdigest()
        (config.output_dir / 'benchmark_config.json').write_text(json.dumps(metadata, default=str, indent=2)+'\n')
        initialization_started = perf_counter()
        if config.backend == 'mattersim' and backend is None:
            from .mattersim_backend import MatterSimBackend
            backend = MatterSimBackend(config.checkpoint, config.device, config.reference,
                                       config.correction, config.stability_threshold_ev_atom)
            resources.callback(backend.close)
        setup_seconds = perf_counter() - initialization_started
        from pymatgen.core import Structure
        from pymatgen.analysis.structure_matcher import StructureMatcher
        matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True,
                                   scale=True, attempt_supercell=False, allow_subset=False)
        representatives, rows, errors = [], [], []
        def error(cid, stage, message):
            errors.append({'candidate_id': cid, 'stage': stage, 'error': str(message)})
        for attempt, (cid, physics) in enumerate(pairs, 1):
            row = dict(attempt=attempt, candidate_id=cid, source_experiment=str(config.run_dir),
                       original_source_file=physics.get('source_file') if physics else None,
                       source_cif=None, evaluated_cif=None, source_sha256=None, evaluated_sha256=None,
                       force_converged=physics.get('converged') if physics else None,
                       physics_status=physics.get('relaxation_status') if physics else 'missing',
                       stable=None, unique=None, novel=None, sun=None,
                       energy_above_hull_ev_atom=None, mattersim_total_energy_ev=None,
                       duplicate_of=None, benchmark_seconds=0.0, mattersim_seconds=0.0, unavailable_reason=None)
            tick = perf_counter()
            if physics and physics.get('relaxation_status') == 'failed':
                row.update(stable=False, unique=False, novel=False, sun=False,
                           unavailable_reason='failed CHGNet attempt; ineligible discovery')
            else:
                try:
                    if physics is None or physics.get('relaxation_status') != 'success':
                        raise ValueError('missing or incomplete CHGNet result')
                    if source_config.get('synthetic') or physics.get('synthetic', '').lower() == 'true':
                        raise ValueError('synthetic physics cannot produce scientific benchmark findings')
                    path = _cif(config.run_dir, physics.get('relaxed_cif'))
                    row.update(source_cif=str(path), evaluated_cif=str(path), source_sha256=sha256(path.read_bytes()).hexdigest())
                    structure = Structure.from_file(path)
                    if not structure.is_ordered:
                        raise ValueError('fallback matcher protocol supports ordered structures only')
                    if backend is not None:
                        output = config.output_dir / 'evaluated' / f'{attempt:04d}.cif'
                        physics_tick = perf_counter()
                        try:
                            structure, energy = backend.evaluate(structure, output)
                        finally:
                            row['mattersim_seconds'] = perf_counter() - physics_tick
                        row.update(evaluated_cif=str(output), mattersim_total_energy_ev=energy)
                        try:
                            hull = backend.stability(structure, energy)
                            if hull is not None:
                                if not math.isfinite(hull):
                                    raise ValueError('nonfinite hull energy')
                                row.update(energy_above_hull_ev_atom=hull,
                                           stable=bool(hull <= config.stability_threshold_ev_atom))
                        except Exception as exc:
                            error(cid, 'stability', exc)
                        try:
                            reference = backend.reference_structures(structure)
                            if reference is not None:
                                row['novel'] = not any(matcher.fit(structure, ref) for ref in reference)
                        except Exception as exc:
                            error(cid, 'novelty', exc)
                    evaluated_path = Path(row['evaluated_cif'])
                    row['evaluated_sha256'] = sha256(evaluated_path.read_bytes()).hexdigest()
                    duplicate = next((known_id for known_id, known in representatives if matcher.fit(known, structure)), None)
                    row.update(unique=duplicate is None, duplicate_of=duplicate)
                    if duplicate is None:
                        representatives.append((cid, structure))
                    # Strict availability policy: all components required, even if one is False.
                    components = [row[k] for k in ('stable', 'unique', 'novel')]
                    row['sun'] = None if any(v is None for v in components) else all(components)
                    missing = [k for k in ('stable', 'unique', 'novel') if row[k] is None]
                    row['unavailable_reason'] = ', '.join(missing) + ' unavailable' if missing else None
                except Exception as exc:
                    row['unavailable_reason'] = str(exc)
                    error(cid, 'evaluation', exc)
            row['benchmark_seconds'] = perf_counter() - tick
            rows.append(row)
        def write_csv(name, records):
            with (config.output_dir / name).open('x', newline='') as handle:
                fields = list(records[0]) if records else ['candidate_id']
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
        write_csv('per_candidate_results.csv', rows)
        write_csv('metrics_by_budget.csv', budget_curve(rows, config.budget))
        with (config.output_dir / 'evaluation_errors.jsonl').open('x') as handle:
            for entry in errors:
                handle.write(json.dumps(entry)+'\n')
        summary = aggregate(rows, config.budget)
        summary.update(metric_name=f'S.U.N.@{config.budget}',
                       source_costs=source_summary, gpu_compute_seconds=None,
                       benchmark_wall_seconds=perf_counter()-started,
                       backend_setup_seconds=setup_seconds, model_initialization_seconds=None,
                       mattersim_evaluation_wall_seconds=sum(r['mattersim_seconds'] for r in rows) if backend else None,
                       benchmark_cache_reused_calls=0, benchmark_cache_reused_seconds=0,
                       smoke_test=config.max_candidates is not None,
                       metric_unavailable_reason='missing required component(s)' if summary['sun_count'] is None else None)
        (config.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--budget', type=int, default=8)
    p.add_argument('--backend', choices=['structure-only', 'mattersim'], default='structure-only')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--reference', type=Path)
    p.add_argument('--reference-name')
    p.add_argument('--reference-version')
    p.add_argument('--reference-energy-convention', choices=['DFT-PBE-MP-compatible'])
    p.add_argument('--correction', choices=['TRI2024', 'MP2020'], default='TRI2024')
    p.add_argument('--stability-threshold-ev-atom', type=float, default=0.1)
    p.add_argument('--device', default='cpu')
    p.add_argument('--max-candidates', type=int)
    args = p.parse_args(argv)
    if args.backend == 'mattersim' and (args.checkpoint is None or not args.checkpoint.is_file()):
        p.error('--checkpoint must point to existing local weights; automatic downloads are disabled')
    print(json.dumps(run_benchmark(BenchmarkConfig(**vars(args))), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
