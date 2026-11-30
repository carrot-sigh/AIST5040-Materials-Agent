"""Resumable atomic file cache for same-model raw total energies."""
from pathlib import Path
from time import perf_counter
import json
import math
import os
import tempfile

from pymatgen.core import Structure

from .benchmark import _hash
from .eos import EOSConfig, relax_equilibrium
from .local_reference import digest, structure_identity


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.write-', dir=path.parent)
    try:
        def safe(value):
            if isinstance(value, dict):
                return {str(k): safe(v) for k,v in value.items()}
            if isinstance(value, (list,tuple)):
                return [safe(v) for v in value]
            if isinstance(value, float) and not math.isfinite(value):
                return None
            return value
        with os.fdopen(fd, 'w') as handle:
            from monty.json import MontyEncoder
            json.dump(safe(value), handle, sort_keys=True, indent=2, allow_nan=False, cls=MontyEncoder)
            handle.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class ReferenceEnergyCache:
    def __init__(self, directory, model_identity, reference_version, relaxation=None):
        self.directory = Path(directory)
        self.model_identity = model_identity
        self.reference_version = reference_version
        self.config = relaxation or EOSConfig()
        self.identity = {'model': model_identity,
                         'relaxation': {'fmax_ev_ang': self.config.fmax_ev_ang,
                                        'max_ionic_steps': self.config.max_ionic_steps,
                                        'optimizer': 'ASE FIRE default',
                                        'filter': 'ASE FrechetCellFilter default full cell zero external pressure'},
                         'energy_convention': 'raw_calculator_total_eV_no_DFT_corrections'}

    def key(self, structure):
        return digest({'structure': structure_identity(structure), 'calculation_identity': self.identity,
                       'reference_version': self.reference_version, 'schema_version': 1})

    def evaluate(self, structure, source_id, calculator=None, *, retry_failed=False):
        key = self.key(structure)
        directory = self.directory / key
        output = directory / 'result.json'
        if output.is_file():
            try:
                cached = json.loads(output.read_text())
                matched = (cached.get('cache_key') == key and cached.get('calculation_identity') == self.identity
                           and cached.get('reference_version') == self.reference_version
                           and cached.get('input_structure_sha256') == structure_identity(structure))
                relaxed = directory / 'relaxed.cif'
                valid = (matched and cached.get('status') == 'success' and relaxed.is_file()
                         and _hash(relaxed) == cached.get('relaxed_cif_sha256')
                         and cached['num_atoms'] > 0
                         and cached['num_atoms'] == len(structure)
                         and cached['composition'] == structure.composition.as_dict()
                         and math.isfinite(cached['total_energy_ev'])
                         and math.isclose(cached['energy_per_atom_ev'],cached['total_energy_ev']/cached['num_atoms'],rel_tol=1e-10))
                if valid or (matched and cached.get('status') != 'success' and not retry_failed):
                    return {**cached, 'cache_hit': True, 'lookup_source_id': source_id}
            except (ValueError, KeyError, TypeError, OSError, ZeroDivisionError):
                pass
        if calculator is None:
            raise ValueError('uncached calculation needs a calculator')
        directory.mkdir(parents=True, exist_ok=True)
        started = perf_counter()
        record = {'cache_key': key, 'source_id': source_id, 'reference_version': self.reference_version,
                  'input_structure_sha256': structure_identity(structure),
                  'calculation_identity': self.identity, 'status': 'failed',
                  'total_energy_ev': None, 'energy_per_atom_ev': None,
                  'composition': structure.composition.as_dict(), 'num_atoms': len(structure),
                  'relaxed_cif': None, 'relaxed_cif_sha256': None, 'error': None, 'gpu_compute_seconds': None}
        try:
            relaxed, result = relax_equilibrium(structure, calculator, self.config)
            record['relaxation_result'] = result
            if not result['converged']:
                record['status'] = 'not_converged'
                record['error'] = 'zero-pressure cell/ionic relaxation did not converge'
            else:
                energy = float(result['total_energy_ev'])
                if not math.isfinite(energy):
                    raise ValueError('nonfinite energy')
                destination = directory / 'relaxed.cif'
                relaxed.to(filename=str(destination), fmt='cif')
                record.update(status='success', total_energy_ev=energy, energy_per_atom_ev=energy/len(relaxed),
                              composition=relaxed.composition.as_dict(), num_atoms=len(relaxed),
                              relaxed_cif=str(destination.resolve()), relaxed_cif_sha256=_hash(destination))
        except Exception as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
        record['wall_seconds'] = perf_counter()-started
        atomic_json(output, record)
        return {**record, 'cache_hit': False}
