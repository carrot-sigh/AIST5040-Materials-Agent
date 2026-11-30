"""Budget-exact adapter to the official, pinned conditional MatterGen generator."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

from pymatgen.core import Structure

from materials_agent.contracts import Candidate
from materials_agent.evaluation.v3.benchmark import _hash
from materials_agent.evaluation.v3.local_reference import subsystems
from materials_agent.evaluation.v3.reference_cache import atomic_json

CHECKPOINT_SHA256 = '50d4a51b109b178db98de82849d0ad14397b663526b2387caee3a643f27e326a'


@dataclass(frozen=True)
class ConditionedGenerationConfig:
    chemical_system: str = 'B-C-Ti'
    target_hull_ev_atom: float = .05
    guidance_factor: float = 2.0
    generation_budget: int = 16
    seed: int = 42
    batch_size: int = 16
    checkpoint_name: str = 'chemical_system_energy_above_hull'
    candidate_prefix: str = 'exp002'

    def __post_init__(self):
        subsystems(self.chemical_system)
        if not re.fullmatch(r'[A-Za-z0-9_-]+', self.candidate_prefix):
            raise ValueError('invalid candidate prefix')
        for value in (self.generation_budget, self.batch_size):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError('generation budget and batch size must be positive integers')
        if not math.isfinite(self.target_hull_ev_atom) or self.target_hull_ev_atom < 0:
            raise ValueError('invalid target hull')
        if not math.isfinite(self.guidance_factor) or self.guidance_factor < 0:
            raise ValueError('invalid guidance factor')
        if self.checkpoint_name != 'chemical_system_energy_above_hull':
            raise ValueError('this adapter is restricted to the pinned official conditional checkpoint')


def parse_outputs(archive, pool_dir, expected_count, *, candidate_prefix='exp002'):
    """Preserve every generated CIF, including malformed candidates, without zip extraction."""
    if not re.fullmatch(r'[A-Za-z0-9_-]+', candidate_prefix):
        raise ValueError('invalid candidate prefix')
    pool_dir = Path(pool_dir)
    pool_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    with ZipFile(archive) as source:
        names = source.namelist()
        if len(names) != len(set(names)) or any(not re.fullmatch(r'gen_\d+\.cif', n) for n in names):
            raise ValueError('unexpected or duplicate generated archive members')
        if len(names) != expected_count:
            raise ValueError(f'expected exactly {expected_count} generated structures; found {len(names)}')
        if len({int(n[4:-4]) for n in names}) != expected_count:
            raise ValueError('duplicate numeric generation indices')
        for name in sorted(names, key=lambda n:int(n[4:-4])):
            raw = source.read(name)
            digest = sha256(raw).hexdigest()
            index = int(name[4:-4])
            cid = f'{candidate_prefix}_{index:03d}-{digest[:12]}'
            path = pool_dir/f'{cid}.cif'
            path.write_bytes(raw)
            row = {'candidate_id':cid, 'generation_index':index, 'archive_member':name,
                   'cif_path':path.name, 'cif_sha256':digest, 'parse_status':'failed',
                   'error':None, 'candidate':None}
            try:
                structure = Structure.from_file(path)
                candidate = Candidate(cid, structure.composition.reduced_formula, path.name,
                                      cif_sha256=digest)
                row.update(parse_status='success', candidate=candidate.to_dict())
            except Exception as exc:
                row['error'] = f'{type(exc).__name__}: {exc}'
            rows.append(row)
    return rows


def generate_conditioned(output_dir, checkpoint_dir, config=None, *, runner=None,
                         expected_checkpoint_sha256=CHECKPOINT_SHA256):
    config = config or ConditionedGenerationConfig()
    checkpoint_dir = Path(checkpoint_dir).resolve()
    checkpoint = checkpoint_dir/'checkpoints/last.ckpt'
    if _hash(checkpoint) != expected_checkpoint_sha256:
        raise ValueError('conditional checkpoint hash mismatch or Git LFS pointer')
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    batch = math.gcd(config.generation_budget, config.batch_size)
    command = [sys.executable, '-m', 'mattergen.scripts.generate', str(output_dir/'raw'),
               f'--model_path={checkpoint_dir}', f'--batch_size={batch}',
               f'--num_batches={config.generation_budget//batch}', '--record_trajectories=False',
               f'--seed={config.seed}',
               '--properties_to_condition_on='+json.dumps({
                   'chemical_system':config.chemical_system, 'energy_above_hull':config.target_hull_ev_atom},
                   separators=(',',':')),
               f'--diffusion_guidance_factor={config.guidance_factor}']
    metadata = {'config':asdict(config), 'command':command, 'checkpoint_sha256':_hash(checkpoint),
                'checkpoint_config_sha256':_hash(checkpoint_dir/'config.yaml'),
                'effective_batch_size':batch, 'num_batches':config.generation_budget//batch,
                'status':'started', 'actual_generated_count':None, 'wall_seconds':None,
                'gpu_compute_seconds':None, 'synthetic':False}
    atomic_json(output_dir/'generation_metadata.json', metadata)
    env = os.environ.copy()
    # Only this hash-verified official checkpoint subprocess receives legacy torch loading.
    env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    tick = perf_counter()
    try:
        with (output_dir/'generation.log').open('w') as log:
            (runner or subprocess.run)(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        rows = parse_outputs(output_dir/'raw/generated_crystals_cif.zip', output_dir/'candidate_pool',
                             config.generation_budget, candidate_prefix=config.candidate_prefix)
        atomic_json(output_dir/'candidate_manifest.json',rows)
        metadata.update(status='success', actual_generated_count=len(rows))
        return rows
    except Exception as exc:
        metadata.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        metadata['wall_seconds'] = perf_counter()-tick
        atomic_json(output_dir/'generation_metadata.json',metadata)
