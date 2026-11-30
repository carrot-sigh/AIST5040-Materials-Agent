"""EXP-002 fixed-pool high-K pilot, reusing provisional V3.1 physical evaluation."""
import argparse
import csv
from dataclasses import asdict
from importlib.metadata import version
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from pymatgen.core import Structure
from pymatgen.core import Composition
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor

from materials_agent.contracts import Candidate
from materials_agent.tools.mattergen_conditioned import ConditionedGenerationConfig, generate_conditioned
from .benchmark import _hash
from .constraints import ElementConstraintConfig, check_elements
from .eos import EOSConfig, evaluate_eos
from .local_reference import REFERENCE_VERSION, extract_reference, dft_nested_sets, digest
from .local_hull import evaluate_local_hull, classify_sunp, summarize_sunp
from .pilot_v31 import make_calculator
from .reference_cache import ReferenceEnergyCache, atomic_json


def model_identity(backend, checkpoint, device):
    return {'backend':backend,'checkpoint_sha256':_hash(checkpoint),
            'package_version':version(backend),'ase_version':version('ase'),
            'torch_version':version('torch'),'device':device,
            'calculator':'CHGNetCalculator default' if backend=='chgnet' else 'MatterSimCalculator default'}


def prescreen(manifest, pool, config, element_policy):
    matcher=StructureMatcher(**config['matcher'])
    representatives=[]
    rows=[]
    for original in manifest:
        row={k:v for k,v in original.items() if k!='candidate'}
        row.update(structural_validity=False, chemical_system_adherence=False,
                   elemental_constraint_pass=False, generated_unique=None, eligible=False)
        try:
            if original['parse_status']!='success':
                raise ValueError(original.get('error') or 'CIF parse failure')
            candidate=Candidate.from_dict(original['candidate'])
            source=pool/candidate.cif_path
            if _hash(source)!=candidate.cif_sha256:
                raise ValueError('generated CIF changed after generation')
            crystal=Structure.from_file(source)
            elements={e.symbol for e in crystal.composition.elements}
            row.update(formula=crystal.composition.reduced_formula,
                       chemical_system='-'.join(sorted(elements)),
                       chemical_system_adherence=elements==set(config['chemical_system'].split('-')),
                       **check_elements(elements,element_policy))
            row['structural_validity']=bool(len(crystal)>0 and crystal.is_ordered and crystal.volume>0
                and np.isfinite(crystal.lattice.matrix).all() and np.isfinite(crystal.frac_coords).all()
                and crystal.is_valid(tol=.5))
            if row['structural_validity'] and row['chemical_system_adherence'] and row['elemental_constraint_pass']:
                duplicate=next((cid for cid,s in representatives if matcher.fit(crystal,s)),None)
                row['generated_unique']=duplicate is None
                row['duplicate_of']=duplicate
                if duplicate is None: representatives.append((candidate.candidate_id,crystal))
                row['eligible']=duplicate is None
        except Exception as exc:
            row['error']=f'{type(exc).__name__}: {exc}'
        rows.append(row)
    return rows


def select_by_spe(rows, budget):
    """Selection accepts CHGNet screening records only, with no benchmark-label inputs."""
    if isinstance(budget,bool) or not isinstance(budget,int) or budget<0:
        raise ValueError('invalid high-cost attempt budget')
    eligible=[r for r in rows if r.get('eligible') and r.get('spe_status')=='success'
              and math.isfinite(r['spe_signed_hull_distance_ev_atom'])]
    ids=[r['candidate_id'] for r in eligible]
    if len(ids)!=len(set(ids)): raise ValueError('duplicate screening candidate IDs')
    return sorted(eligible,key=lambda r:(r['spe_signed_hull_distance_ev_atom'],r['candidate_id']))[:budget]


def classify_near_hull(hull, threshold):
    """Missing reference phases permit one-sided rejection, never a positive label.

    Adding reference entries can only lower the hull at fixed composition, so
    E(candidate)-E(hull) is bounded below by its value on the successful subset.
    This bound assumes a fixed candidate energy and unchanged valid reference energies.
    """
    if not hull.get('valid'):
        return {'pass':None,'reason':'invalid candidate or missing elemental terminals','lower_bound_ev_atom':None}
    distance=hull.get('signed_reference_hull_distance_ev_atom')
    if distance is None or not math.isfinite(distance):
        return {'pass':None,'reason':'missing finite signed hull distance','lower_bound_ev_atom':None}
    if distance >= threshold:
        return {'pass':False,'reason':'distance lower bound already fails threshold; adding reference phases cannot restore near-hull status',
                'lower_bound_ev_atom':distance}
    if hull.get('failed_or_missing_references',0):
        return {'pass':None,'reason':'potential near-hull candidate but required reference calculations missing or unconverged',
                'lower_bound_ev_atom':distance}
    return {'pass':True,'reason':'passes provisional successful local-reference set; approximate corpus coverage',
            'lower_bound_ev_atom':distance}


def reference_stage(args, config):
    from ..reference_loader import load_reference, TRI2024_SHA256
    tick=perf_counter()
    reference=load_reference(args.reference)
    try:
        policy=json.loads(Path(config['element_config']).read_text())
        records,coverage=extract_reference(reference,config['chemical_system'],allowed_elements=policy['allowed_elements'])
        sets,distances=dft_nested_sets(records,config['reference_sensitivity_dft_cutoffs_ev_atom'])
    finally: reference.impl.cleanup()
    included=[r for r in records if len(r['structure']['sites'])<=config['reference_max_atoms']]
    excluded=[{'reference_id':r['reference_id'],'num_atoms':len(r['structure']['sites']),
               'formula':r['reduced_formula'],'reason':'pilot atom cap; not computation failure'}
              for r in records if r not in included]
    keys={r['structure_sha256'] for r in included}
    nested={k:[v for v in ids if v in keys] for k,ids in sets.items()}
    if len(included)>config['reference_max_count']: raise ValueError('reference workload exceeds configured cap')
    terminals={r['chemical_system'] for r in included if '-' not in r['chemical_system']}
    if terminals!=set(config['chemical_system'].split('-')): raise ValueError('missing elemental terminals after cap')
    manifest={'records':records,'coverage':coverage,'nested_sets':nested,'dft_distances':distances,
              'included_structure_hashes':sorted(keys),'excluded_by_atom_cap':excluded,
              'reference_sha256':TRI2024_SHA256,'reference_version':REFERENCE_VERSION,
              'nested_counts':{k:len(v) for k,v in nested.items()},'new_reference_call_upper_bound':2*len(included)}
    atomic_json(args.output_dir/'bounded_reference_manifest.json',manifest)
    print('Bounded reference workload:',manifest['nested_counts'],'excluded:',len(excluded),flush=True)
    # Complete audit artifact precedes physical execution; no model is loaded before checks.
    for backend,checkpoint in checkpoints(args).items():
        started=perf_counter()
        identity=model_identity(backend,checkpoint,args.device)
        cache=ReferenceEnergyCache(args.cache_dir,identity,REFERENCE_VERSION,EOSConfig(**config['eos']))
        calculator=make_calculator(backend,checkpoint,args.device)
        init=perf_counter()-started
        evaluated=[]
        for i,r in enumerate(included,1):
            result=cache.evaluate(Structure.from_dict(r['structure']),r['reference_id'],calculator)
            evaluated.append(result)
            atomic_json(args.output_dir/f'{backend}_references.json',{'records':evaluated,'model_identity':identity})
            print(f'{backend} reference {i}/{len(included)} {r["reference_id"]}: {result["status"]}, cached={result["cache_hit"]}',flush=True)
        report={'records':evaluated,'model_identity':identity,'wall_seconds':perf_counter()-started,
                'initialization_wall_seconds':init,'successful':sum(r['status']=='success' for r in evaluated),
                'failed':sum(r['status']!='success' for r in evaluated),'cache_hits':sum(r['cache_hit'] for r in evaluated),
                'new_calculations':sum(not r['cache_hit'] for r in evaluated),'gpu_compute_seconds':None}
        atomic_json(args.output_dir/f'{backend}_references.json',report)
        del calculator
    atomic_json(args.output_dir/'reference_stage_cost.json',{'wall_seconds':perf_counter()-tick,'gpu_compute_seconds':None})


def checkpoints(args):
    pinned={'chgnet':'d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1',
            'mattersim':'28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be'}
    paths={'chgnet':args.chgnet_checkpoint,'mattersim':args.mattersim_checkpoint}
    for b,p in paths.items():
        if _hash(p)!=pinned[b]: raise ValueError(f'{b} checkpoint mismatch')
    return paths


def evaluate_stage(args,config):
    from ..reference_loader import load_reference
    started=perf_counter()
    output=args.output_dir
    destination=output/'evaluation'
    destination.mkdir(exist_ok=False)
    generation=output/'generation'
    metadata=json.loads((generation/'generation_metadata.json').read_text())
    if metadata['status']!='success' or metadata['actual_generated_count']!=config['generation_budget']:
        raise ValueError('incomplete generation; do not silently replace missing candidates')
    pool=generation/'candidate_pool'
    raw=json.loads((generation/'candidate_manifest.json').read_text())
    if len(raw)!=config['generation_budget']: raise ValueError('generation budget mismatch')
    rows=prescreen(raw,pool,config,ElementConstraintConfig.from_mapping(json.loads(Path(config['element_config']).read_text())))
    manifest=json.loads((output/'bounded_reference_manifest.json').read_text())
    paths=checkpoints(args)
    refs={b:json.loads((output/f'{b}_references.json').read_text()) for b in paths}
    identity=model_identity('chgnet',paths['chgnet'],args.device)
    if identity!=refs['chgnet']['model_identity']: raise ValueError('reference calculator configuration mismatch')
    calc=make_calculator('chgnet',paths['chgnet'],args.device)
    validrefs=[r for r in refs['chgnet']['records'] if r['status']=='success']
    pd=PhaseDiagram([PDEntry(r['composition'],r['total_energy_ev']) for r in validrefs])
    screening_clock=perf_counter()
    for row in rows:
        if not row['eligible']: continue
        tick=perf_counter()
        row['spe_status']='failed'
        try:
            s=Structure.from_file(pool/row['cif_path'])
            atoms=AseAtomsAdaptor.get_atoms(s);atoms.calc=calc
            total=float(atoms.get_potential_energy())
            forces=np.asarray(atoms.get_forces())
            if not math.isfinite(total) or not np.isfinite(forces).all(): raise ValueError('nonfinite SPE')
            _,distance=pd.get_decomp_and_e_above_hull(PDEntry(s.composition,total),allow_negative=True,check_stable=False)
            row.update(spe_status='success',spe_total_energy_ev=total,spe_energy_per_atom_ev=total/len(s),
                       spe_max_force_ev_ang=float(np.linalg.norm(forces,axis=1).max()),
                       spe_signed_hull_distance_ev_atom=float(distance),
                       spe_structure_protocol='unrelaxed original CIF vs relaxed CHGNet reference phases')
        except Exception as exc: row['spe_error']=f'{type(exc).__name__}: {exc}'
        row['spe_wall_seconds']=perf_counter()-tick
        atomic_json(destination/'screening.json',rows)
    screening_wall=perf_counter()-screening_clock
    selected=select_by_spe(rows,config['high_cost_candidate_budget'])
    atomic_json(destination/'selected_candidates.json',selected)
    # This immutable selection is saved before any MatterSim candidate evaluation.
    selection_sha256=_hash(destination/'selected_candidates.json')
    selected_ids=[r['candidate_id'] for r in selected]
    if len(selected_ids)>config['high_cost_candidate_budget']: raise AssertionError('budget exceeded')
    del calc
    reference=load_reference(args.reference)
    all_results={}
    try:
        for backend,checkpoint in paths.items():
            tick=perf_counter()
            current_identity=model_identity(backend,checkpoint,args.device)
            if current_identity!=refs[backend]['model_identity']: raise ValueError('reference/candidate model mismatch')
            cache=ReferenceEnergyCache(args.cache_dir,current_identity,REFERENCE_VERSION,EOSConfig(**config['eos']))
            calculator=make_calculator(backend,checkpoint,args.device)
            init=perf_counter()-tick
            matcher=StructureMatcher(**config['matcher'])
            representatives=[]
            result_rows=[]
            included=[r for r in manifest['records'] if r['structure_sha256'] in set(manifest['included_structure_hashes'])]
            if len(included)!=len(refs[backend]['records']): raise ValueError('incomplete reference stage')
            for attempt,row in enumerate(selected,1):
                cid=row['candidate_id']
                # Independent relaxations start from the exact same generated CIF, never CHGNet output.
                source=pool/row['cif_path']
                energy=cache.evaluate(Structure.from_file(source),cid,calculator)
                sensitivity={}
                for name,keys in manifest['nested_sets'].items():
                    subset=[e for r,e in zip(included,refs[backend]['records']) if r['structure_sha256'] in set(keys)]
                    sensitivity[name]=evaluate_local_hull(subset,energy,requested_elements=config['chemical_system'].split('-'),
                        coverage={**manifest['coverage'],'selected_set':name,'selected_count':len(subset),
                                  'excluded_by_atom_cap':len(manifest['excluded_by_atom_cap'])},
                        allowed_step_limits=config.get('reference_allowed_step_limits'))
                    if config.get('count_omitted_references_as_missing', False):
                        sensitivity[name]['failed_or_missing_references'] = (
                            sensitivity[name].get('failed_or_missing_references', 0)
                            + len(manifest['records']) - len(subset))
                unique=novel=None;eos=None
                matching_reference_count=None
                if energy['status']=='success':
                    crystal=Structure.from_file(energy['relaxed_cif'])
                    eos=evaluate_eos(crystal,calculator,EOSConfig(**config['eos'])).to_dict()
                    unique=not any(matcher.fit(crystal,s) for s in representatives)
                    if unique: representatives.append(crystal)
                    system='-'.join(sorted(e.symbol for e in crystal.composition.elements))
                    matches=[e.structure for e in reference.entries_by_chemsys.get(system,[])
                             if e.composition.reduced_formula==crystal.composition.reduced_formula]
                    matching_reference_count=len(matches)
                    novel=not any(matcher.fit(crystal,s) for s in matches)
                full=sensitivity['expanded_all']
                stability=classify_near_hull(full,config['stability_threshold_ev_atom'])
                near=stability['pass']
                property_pass=(eos['bulk_modulus_gpa']>config['bulk_modulus_threshold_gpa']
                               if eos and eos['status']=='success' else None)
                components={'element':row['elemental_constraint_pass'],'near_hull_local':near,
                            'unique':unique,'novel':novel,'bulk_modulus':property_pass}
                result={'candidate_id':cid,'attempt':attempt,'backend':backend,'original_cif':str(source),
                        'original_cif_sha256':_hash(source),'formula':row['formula'],'energy_record':energy,
                        'hull_sensitivity':sensitivity,'eos':eos,'components':components,
                        'stability_interpretation':stability,
                        'novelty_matching_reference_count':matching_reference_count,
                        **classify_sunp(components),'provisional':True}
                result_rows.append(result)
                atomic_json(destination/f'{backend}_candidate_results.json',result_rows)
                print(backend,attempt,cid,'relaxation',energy['status'],'components',components,flush=True)
            all_results[backend]={'candidates':result_rows,**summarize_sunp(result_rows),
                'attempts':len(result_rows),'relaxation_successes':sum(r['energy_record']['status']=='success' for r in result_rows),
                'candidate_cache_hits':sum(r['energy_record']['cache_hit'] for r in result_rows),
                'wall_seconds':perf_counter()-tick,'initialization_wall_seconds':init,'gpu_compute_seconds':None}
            del calculator
    finally: reference.impl.cleanup()
    if _hash(destination/'selected_candidates.json')!=selection_sha256:
        raise AssertionError('selection changed after independent evaluation')
    write_csv(destination/'candidate_results.csv',all_results)
    generation_config=metadata['config']
    atomic_json(destination/'summary.json',{
        'experiment_id':config['experiment_id'],'provisional':True,'benchmark_formally_frozen':False,
        'actual_generated_count':len(rows),'generation_config':generation_config,
        'prescreen_counts':{key:sum(r[key] is True for r in rows) for key in
                           ['structural_validity','chemical_system_adherence','elemental_constraint_pass','generated_unique','eligible']},
        'selected_candidate_ids':selected_ids,'selection_sha256':selection_sha256,
        'selection_shortfall':config['high_cost_candidate_budget']-len(selected),
        'single_point_attempts':sum('spe_status' in r for r in rows),
        'single_point_successes':sum(r.get('spe_status')=='success' for r in rows),
        'screening_wall_seconds':screening_wall,'generation_wall_seconds':metadata['wall_seconds'],
        'reference_costs':{b:{k:v for k,v in r.items() if k!='records'} for b,r in refs.items()},
        'models':{b:{k:v for k,v in r.items() if k!='candidates'} for b,r in all_results.items()},
        'evaluation_stage_wall_seconds':perf_counter()-started,'gpu_compute_seconds':None,
        'reference_hulls_approximate':True,'excluded_reference_structure_count':len(manifest['excluded_by_atom_cap']),
        'config_sha256':_hash(args.config),'config':config,
        'source_sha256':{p.name:_hash(p) for p in Path(__file__).parent.glob('*.py')}})


def write_csv(path,results):
    rows=[]
    for backend,data in results.items():
        for r in data['candidates']:
            e=r['energy_record'];h=r['hull_sensitivity']['expanded_all'];eos=r['eos'] or {}
            rows.append({'candidate_id':r['candidate_id'],'attempt':r['attempt'],'backend':backend,'formula':r['formula'],
                'source_cif':r['original_cif'],'source_sha256':r['original_cif_sha256'],
                'relaxation_status':e['status'],'relaxed_cif':e['relaxed_cif'],'total_energy_ev':e['total_energy_ev'],
                'signed_hull_distance_ev_atom':h.get('signed_reference_hull_distance_ev_atom'),
                'energy_above_hull_ev_atom':h.get('energy_above_hull_ev_atom'),
                'competing_phases':json.dumps(h.get('decomposition'),sort_keys=True),
                'bulk_modulus_gpa':eos.get('bulk_modulus_gpa'),'eos_status':eos.get('status'),
                **r['components'],'sunp':r['sunp'],'classification':r['status'],
                'relaxation_error':e['error'],'eos_error':eos.get('error'),'approximate_hull':True})
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['candidate_id','backend'])
        writer.writeheader();writer.writerows(rows)


def validate_saved_results(args,config):
    """CPU-only interpretation of immutable raw outputs, including missing-phase bounds."""
    source=args.output_dir/'evaluation'
    output=args.output_dir/'evaluation_validated'
    output.mkdir(exist_ok=False)
    summary=json.loads((source/'summary.json').read_text())
    if _hash(source/'selected_candidates.json')!=summary['selection_sha256']:
        raise ValueError('selection artifact changed')
    manifest=json.loads((args.output_dir/'bounded_reference_manifest.json').read_text())
    all_results={}
    validation={}
    for backend in ('chgnet','mattersim'):
        refs=json.loads((args.output_dir/f'{backend}_references.json').read_text())
        rows=json.loads((source/f'{backend}_candidate_results.json').read_text())
        stable_checks=[]
        for record in refs['records']:
            if record['status']!='success': continue
            check=evaluate_local_hull(refs['records'],record,requested_elements=config['chemical_system'].split('-'),
                allowed_step_limits=config.get('reference_allowed_step_limits'))
            if record['source_id'] in check.get('model_stable_reference_ids',[]):
                signed=check['signed_reference_hull_distance_ev_atom']
                if abs(signed)>1e-7: raise ValueError('model-stable reference not on own hull')
                stable_checks.append({'reference_id':record['source_id'],'signed_distance_ev_atom':signed})
        for row in rows:
            if _hash(Path(row['original_cif']))!=row['original_cif_sha256']:
                raise ValueError('candidate source changed')
            energy=row['energy_record']
            old=row['hull_sensitivity']['expanded_all']
            recalculated=evaluate_local_hull(refs['records'],energy,requested_elements=config['chemical_system'].split('-'),
                allowed_step_limits=config.get('reference_allowed_step_limits'))
            if old['valid']!=recalculated['valid']:
                raise ValueError('inconsistent saved hull validity')
            if recalculated['valid']:
                if not math.isclose(old['signed_reference_hull_distance_ev_atom'],recalculated['signed_reference_hull_distance_ev_atom'],abs_tol=1e-9):
                    raise ValueError('hull energy not reproducible')
                atoms={}
                for phase in recalculated['decomposition']:
                    for element,count in Composition(phase['formula']).as_dict().items():
                        atoms[element]=atoms.get(element,0)+count*phase['formula_units_per_candidate_cell']
                if any(not math.isclose(atoms.get(e,0),n,abs_tol=1e-7) for e,n in energy['composition'].items()):
                    raise ValueError('decomposition violates candidate elemental mass balance')
            stability=classify_near_hull(old,config['stability_threshold_ev_atom'])
            row['stability_interpretation']=stability
            row['raw_initial_classification']=row['status']
            row['components']['near_hull_local']=stability['pass']
            row.update(classify_sunp(row['components']))
        atomic_json(output/f'{backend}_candidate_results.json',rows)
        report={**summary['models'][backend],**summarize_sunp(rows),
                'rejection_counts':{k:sum(r['components'][k] is False for r in rows)
                                    for k in ['element','near_hull_local','unique','novel','bulk_modulus']},
                'missing_stability_count':sum(r['components']['near_hull_local'] is None for r in rows)}
        all_results[backend]={'candidates':rows,**report}
        validation[backend]={'stable_reference_checks':stable_checks,'candidate_decomposition_mass_balance':'passed',
                             'hull_recomputation':'passed','reference_success_count':refs['successful'],
                             'reference_failed_count':refs['failed']}
    write_csv(output/'candidate_results.csv',all_results)
    summary.update(models={b:{k:v for k,v in r.items() if k!='candidates'} for b,r in all_results.items()},
        interpretation='conservative incomplete-reference lower bound rejection, no positive labels from failed reference sets',
        raw_summary_sha256=_hash(source/'summary.json'),
        evaluation_source_sha256=_hash(Path(__file__)),validation=validation,
        new_physics_calls_during_validation=0)
    atomic_json(output/'summary.json',summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/exp002-high-k-pilot.json'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--stage',choices=['references','generate','evaluate','validate','all'],required=True)
    parser.add_argument('--checkpoint-dir',type=Path)
    parser.add_argument('--chgnet-checkpoint',type=Path,required=True)
    parser.add_argument('--mattersim-checkpoint',type=Path,default=Path('results/mattersim_assets/mattersim-v1.0.0-1M.pth'))
    parser.add_argument('--reference',type=Path,default=Path('results/mattersim_assets/reference_TRI2024correction.gz'))
    parser.add_argument('--cache-dir',type=Path,default=Path('results/reference_energy_cache_v31'))
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.stage in ('references','all'):
        if (args.output_dir/'chgnet_references.json').exists() or (args.output_dir/'mattersim_references.json').exists():
            raise ValueError('reference stage artifacts already exist; use new output directory and persistent cache')
        reference_stage(args,config)
    if args.stage in ('generate','all'):
        if args.checkpoint_dir is None: raise ValueError('--checkpoint-dir required')
        generate_conditioned(args.output_dir/'generation',args.checkpoint_dir,ConditionedGenerationConfig(
            chemical_system=config['chemical_system'],target_hull_ev_atom=config['generation_target_hull_ev_atom'],
            guidance_factor=config['guidance_factor'],generation_budget=config['generation_budget'],seed=config['seed'],
            candidate_prefix=config.get('candidate_prefix','exp002')))
    if args.stage in ('evaluate','all'): evaluate_stage(args,config)
    if args.stage in ('validate','all'): validate_saved_results(args,config)


if __name__=='__main__': main()
