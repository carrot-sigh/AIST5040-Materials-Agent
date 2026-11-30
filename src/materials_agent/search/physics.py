"""Adapters to existing generation, screening, equilibrium, EOS and local hulls.

No new scientific model or reference computation. MatterSim admission is enforced
by the runner's seal gate, not by any search policy.
"""
from dataclasses import asdict
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor

from materials_agent.tools.mattergen_conditioned import ConditionedGenerationConfig, generate_conditioned
from materials_agent.evaluation.v3.benchmark import _hash
from materials_agent.evaluation.v3.constraints import ElementConstraintConfig
from materials_agent.evaluation.v3.discovery_pilot import prescreen, select_by_spe, model_identity, classify_near_hull
from materials_agent.evaluation.v3.eos import EOSConfig, evaluate_eos
from materials_agent.evaluation.v3.local_reference import REFERENCE_VERSION
from materials_agent.evaluation.v3.local_hull import evaluate_local_hull, classify_sunp
from materials_agent.evaluation.v3.pilot_v31 import make_calculator
from materials_agent.evaluation.v3.reference_cache import ReferenceEnergyCache
from .journal import save, digest


class PhysicalPipeline:
    def __init__(self, root, pool, config, paths, journal):
        self.root = Path(root); self.pool = pool; self.config = config
        self.paths = paths; self.journal = journal; self.calculators = {}; self.reference = None
        self.frozen = {}
        for action in pool['actions']:
            directory = Path(action['artifact_directory'])
            manifest_path = directory/'bounded_reference_manifest.json'
            if _hash(manifest_path) != action['frozen_manifest_sha256']: raise ValueError('reference manifest changed')
            manifest = json.loads(manifest_path.read_text()); refs = {}
            for backend in ['chgnet', 'mattersim']:
                file = directory/f'{backend}_references.json'
                if _hash(file) != action['backends'][backend]['reference_report_sha256']: raise ValueError('reference report changed')
                refs[backend] = json.loads(file.read_text())
                if refs[backend]['model_identity'] != model_identity(backend, Path(paths[backend]), 'cuda:0'):
                    raise ValueError('reference/model identity mismatch')
            self.frozen[action['chemical_system']] = (manifest, refs)

    def calculator(self, backend):
        if backend not in self.calculators:
            start = perf_counter()
            self.calculators[backend] = make_calculator(backend, Path(self.paths[backend]), 'cuda:0')
            save(self.root/'initialization'/f'{backend}.json', {'wall_seconds': perf_counter()-start, 'gpu_compute_seconds': None})
        return self.calculators[backend]

    def close(self):
        if self.reference is not None: self.reference.impl.cleanup()
        self.calculators.clear()

    def round_key(self, system, seed):
        return digest({'system': system, 'seed': seed, 'config': self.config, 'pool': digest(self.pool)})

    def generate(self, system, seed):
        key = self.round_key(system, seed); out = self.root/'physical'/key
        config = ConditionedGenerationConfig(chemical_system=system, target_hull_ev_atom=.05,
                 guidance_factor=2., generation_budget=16, seed=seed, candidate_prefix=f'exp006_{system.replace("-", "")}_{seed}')
        def work():
            start = perf_counter()
            generate_conditioned(out/'generation', Path(self.paths['mattergen']), config)
            metadata = json.loads((out/'generation/generation_metadata.json').read_text())
            return {'key': key, 'directory': str(out), 'metadata': metadata, 'wall_seconds': perf_counter()-start}
        return self.journal.run('generate:'+key, asdict(config), work)

    def screen(self, generation, system):
        out = Path(generation['directory']); config = {**self.config, 'chemical_system': system}
        manifest = json.loads((out/'generation/candidate_manifest.json').read_text())
        pool = out/'generation/candidate_pool'
        def work():
            rows = prescreen(manifest, pool, config, ElementConstraintConfig.from_mapping(
                            json.loads(Path(config['element_config']).read_text())))
            refs = self.frozen[system][1]['chgnet']['records']
            pd = PhaseDiagram([PDEntry(r['composition'], r['total_energy_ev']) for r in refs if r['status']=='success'])
            for row in rows:
                if not row['eligible']: continue
                def spe(row=row):
                    tick = perf_counter(); result = {'spe_status':'failed'}
                    try:
                        s = Structure.from_file(pool/row['cif_path'])
                        atoms = AseAtomsAdaptor.get_atoms(s); atoms.calc = self.calculator('chgnet')
                        energy = float(atoms.get_potential_energy()); forces = atoms.get_forces()
                        if not math.isfinite(energy) or not np.isfinite(forces).all(): raise ValueError('nonfinite SPE')
                        _, distance = pd.get_decomp_and_e_above_hull(PDEntry(s.composition, energy), allow_negative=True, check_stable=False)
                        result.update(spe_status='success', spe_total_energy_ev=energy,
                                      spe_max_force_ev_ang=float(np.linalg.norm(forces, axis=1).max()),
                                      spe_signed_hull_distance_ev_atom=float(distance))
                    except Exception as exc: result['error'] = f'{type(exc).__name__}: {exc}'
                    return {**result, 'wall_seconds': perf_counter()-tick}
                row.update(self.journal.run('spe:'+generation['key']+':'+row['candidate_id'], {'source':_hash(pool/row['cif_path'])}, spe))
            selected = select_by_spe(rows, 4)
            save(out/'screening.json', rows); save(out/'selected_candidates.json', selected)
            return {'rows': rows, 'selected': selected, 'selection_sha256': _hash(out/'selected_candidates.json')}
        # Per-candidate journal allows safe continuation through a partially screened round.
        file = out/'screening_complete.json'
        if file.exists(): return json.loads(file.read_text())
        result = work(); save(file, result); return result

    def evaluate(self, generation, system, screening, backend):
        out = Path(generation['directory']); config = self.config
        manifest, refs = self.frozen[system]; report = refs[backend]
        identity = report['model_identity']; eos_config = EOSConfig(**config['eos'])
        cache = ReferenceEnergyCache(Path(self.paths['energy_cache']), identity, REFERENCE_VERSION, eos_config)
        included = [r for r in manifest['records'] if r['structure_sha256'] in set(manifest['included_structure_hashes'])]
        if len(included) != len(report['records']): raise ValueError('reference mapping mismatch')
        results = []
        for index, row in enumerate(screening['selected']):
            cid = row['candidate_id']; source = out/'generation/candidate_pool'/row['cif_path']
            source_hash = _hash(source); structure = Structure.from_file(source)
            key = f"{backend}:{generation['key']}:{cid}"
            def equilibrium():
                try: return cache.evaluate(structure, cid)
                except ValueError: return cache.evaluate(structure, cid, self.calculator(backend))
            energy = self.journal.run('relax:'+key, {'source_hash':source_hash, 'identity':cache.identity}, equilibrium)
            def property_work():
                if energy['status'] != 'success': return None
                relaxed = Structure.from_file(energy['relaxed_cif'])
                return evaluate_eos(relaxed, self.calculator(backend), eos_config).to_dict()
            eos = self.journal.run('eos:'+key, {'relaxed_hash':energy.get('relaxed_cif_sha256'), 'config':asdict(eos_config)}, property_work)
            def analysis():
                sensitivity = {}
                for name, hashes in manifest['nested_sets'].items():
                    subset = [e for r,e in zip(included, report['records']) if r['structure_sha256'] in set(hashes)]
                    hull = evaluate_local_hull(subset, energy, requested_elements=system.split('-'),
                        coverage={**manifest['coverage'], 'selected_set':name, 'selected_count':len(subset)}, allowed_step_limits=[300,900])
                    hull['failed_or_missing_references'] = hull.get('failed_or_missing_references',0) + len(manifest['records'])-len(subset)
                    sensitivity[name] = hull
                novel = None; collisions = []
                if energy['status']=='success':
                    if self.reference is None:
                        from materials_agent.evaluation.reference_loader import load_reference
                        self.reference = load_reference(Path(self.paths['novelty_reference']))
                    relaxed = Structure.from_file(energy['relaxed_cif'])
                    matcher = StructureMatcher(**config['matcher'])
                    for entry in self.reference.entries_by_chemsys.get(system, []):
                        if entry.composition.reduced_formula == relaxed.composition.reduced_formula and matcher.fit(relaxed, entry.structure):
                            collisions.append(str(entry.entry_id))
                    novel = not collisions
                stability = classify_near_hull(sensitivity['expanded_all'], .1)
                components = {'element':row['elemental_constraint_pass'], 'near_hull_local':stability['pass'],
                              'unique':True if energy['status']=='success' else None, 'novel':novel,
                              'bulk_modulus':eos['bulk_modulus_gpa']>200 if eos and eos['status']=='success' else None}
                return {'candidate_id':cid,'attempt':index+1,'backend':backend,'original_cif':str(source),
                        'original_cif_sha256':source_hash,'formula':row['formula'],'chemical_system':system,
                        'energy_record':energy,'eos':eos,'hull_sensitivity':sensitivity,'components':components,
                        'novelty_collision_ids':collisions,'stability_interpretation':stability,
                        **classify_sunp(components),'provisional':True}
            result = self.journal.run('analysis:'+key, {'energy':digest(energy), 'eos':digest(eos)}, analysis)
            results.append(result)
            save(out/f'{backend}_candidate_results.json', results)
            print(backend, system, cid, result['components'], flush=True)
        return results
