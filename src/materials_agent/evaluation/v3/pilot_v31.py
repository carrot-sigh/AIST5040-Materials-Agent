"""Bounded local-reference pilot; no GPT, candidate generation, downloads or corrections."""
import argparse
import csv
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

from .benchmark import _hash
from .constraints import ElementConstraintConfig, check_elements
from .eos import EOSConfig
from .local_reference import extract_reference, dft_nested_sets, REFERENCE_VERSION
from .local_hull import evaluate_local_hull, classify_sunp, summarize_sunp
from .reference_cache import ReferenceEnergyCache, atomic_json


def make_calculator(backend, checkpoint, device):
    if backend == 'chgnet':
        from chgnet.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator
        return CHGNetCalculator(model=CHGNet.from_file(str(checkpoint),version='0.3.0'), use_device=device)
    from mattersim.forcefield.potential import Potential, MatterSimCalculator
    potential=Potential.from_checkpoint(load_path=str(checkpoint),device=device,load_training_state=False)
    return MatterSimCalculator(potential=potential,device=device)


def historical_audit(run, proposed):
    prior=run/'benchmark_v3_20261127'
    policy=ElementConstraintConfig.from_mapping(proposed)
    rows=[]
    for record in map(json.loads,(prior/'per_candidate_sunp_results.jsonl').read_text().splitlines()):
        cid=record['candidate_id']
        s=Structure.from_file(record['source_cif'])
        check=check_elements([e.symbol for e in s.composition.elements],policy)
        row={'candidate_id':cid,'reduced_formula':s.composition.reduced_formula,
             'chemical_system':'-'.join(sorted(e.symbol for e in s.composition.elements)),
             'composition':s.composition.as_dict(), **check,
             'original_sun':record['original_sun'],
             'legacy_hull_distance_ev_atom':record['legacy_energy_above_hull_ev_atom'],
             'legacy_novel':record['legacy_novel'],'legacy_unique':record['legacy_unique'],
             'v3_formal_status':'unavailable_model_consistent_hull', 'backends':{}}
        for backend in ['chgnet','mattersim']:
            path=prior/'eos'/f'{backend}_{cid}.json'
            eos_record=json.loads(path.read_text())
            if eos_record['eos']['config'] != asdict(EOSConfig()):
                raise ValueError(f'incompatible historical EOS configuration: {path}')
            if _hash(Path(eos_record['source_cif'])) != eos_record['source_sha256']:
                raise ValueError(f'historical EOS source structure changed: {path}')
            b=eos_record['eos']['bulk_modulus_gpa']
            row['backends'][backend]={
                'bulk_modulus_gpa':b,'eos_valid':eos_record['eos']['status']=='success',
                'eos_source_json':str(path),'eos_source_sha256':_hash(path),
                'equilibrium_cif':str(prior/'eos'/f'{backend}_{cid}_equilibrium.cif'),
                'property_pass':None if b is None or eos_record['eos']['status']!='success' else b>200}
        rows.append(row)
    return rows


def run_pilot(args):
    from ..reference_loader import load_reference, TRI2024_SHA256
    run_started=perf_counter()
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=False)
    config=json.loads(args.elements.read_text())
    cfg=EOSConfig()
    historical=historical_audit(args.run_dir,config)
    atomic_json(output/'historical_audit.json',historical)
    columns=['candidate_id','reduced_formula','chemical_system','composition','forbidden_elements',
             'elemental_constraint_pass','original_sun','legacy_hull_distance_ev_atom','v3_formal_status']
    columns += [f'{b}_{field}' for b in ('chgnet','mattersim') for field in ('bulk_modulus_gpa','eos_valid')]
    with (output/'historical_audit.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns)
        writer.writeheader()
        for row in historical:
            flat={k:row[k] for k in columns if k in row}
            flat['composition']=json.dumps(flat['composition'],sort_keys=True)
            flat['forbidden_elements']=','.join(flat['forbidden_elements'])
            for backend in ('chgnet','mattersim'):
                for field in ('bulk_modulus_gpa','eos_valid'):
                    flat[f'{backend}_{field}']=row['backends'][backend][field]
            writer.writerow(flat)
    if args.system not in {r['chemical_system'] for r in historical if r['elemental_constraint_pass']}:
        raise ValueError('pilot must use an allowed historical chemical system')
    reference=load_reference(args.reference)
    try:
        records,coverage=extract_reference(reference,args.system,allowed_elements=config['allowed_elements'])
        sets,distances=dft_nested_sets(records)
        # Checkpoint-independent DFT selection: metadata selection only; never used in ML PDEntry.
        atomic_json(output/'reference_manifest.json',{'reference_name':reference.impl.reference_name,
                    'reference_version':REFERENCE_VERSION,'reference_sha256':TRI2024_SHA256,
                    'coverage':coverage,'nested_sets':sets,'dft_e_above_hull_ev_atom':distances,'records':records})
        proposal={'system':args.system,'reference_counts':coverage,
                  'nested_counts':{k:len(v) for k,v in sets.items()},
                  'max_atoms':max(len(Structure.from_dict(r['structure'])) for r in records),
                  'upper_bound_new_reference_relaxations':len(records)*2,
                  'max_steps_per_relaxation':cfg.max_ionic_steps,'device':args.device,
                  'wall_time_estimate':'tens of seconds to several minutes; bounded by atom sizes and 300 steps; no GPU kernel estimate',
                  'element_policy_approval':config['status']}
        atomic_json(output/'workload.json',proposal)
        print(json.dumps(proposal,indent=2),flush=True)
        if not args.execute:
            return
        if len(records)>args.max_references:
            raise ValueError('reference count exceeds explicit pilot cap')
        if coverage['missing_elemental_terminals']:
            raise ValueError('cannot execute a valid hull without elemental terminal structures')
        checkpoint_paths={'chgnet':args.chgnet_checkpoint, 'mattersim':args.mattersim_checkpoint}
        old_config=json.loads((args.run_dir/'benchmark_v3_20261127/benchmark_v3_config.json').read_text())
        if _hash(args.mattersim_checkpoint) != old_config['assets']['checkpoint_sha256']:
            raise ValueError('MatterSim checkpoint differs from historical EOS')
        pinned_chgnet='d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1'
        if _hash(args.chgnet_checkpoint) != pinned_chgnet:
            raise ValueError('CHGNet checkpoint differs from pinned V3 checkpoint')
        atomic_json(output/'pilot_config.json',{
            'source_run':str(args.run_dir),'source_config_sha256':_hash(args.run_dir/'benchmark_v3_20261127/benchmark_v3_config.json'),
            'element_config_sha256':_hash(args.elements),'eos_config':asdict(cfg),
            'stability_strict_threshold_ev_atom':.1,'bulk_modulus_strict_threshold_gpa':200,
            'checkpoint_sha256':{b:_hash(p) for b,p in checkpoint_paths.items()},
            'implementation_sha256':{p.name:_hash(p) for p in Path(__file__).parent.glob('*.py')},
            'novelty_reference_version':REFERENCE_VERSION,
            'matcher':old_config['source_benchmark_config']['matcher'],
            'models_share_energies':False,'apply_DFT_corrections_to_ML_energies':False})
        all_results={}
        for backend,checkpoint in checkpoint_paths.items():
            identity={'backend':backend,'checkpoint_sha256':_hash(checkpoint),
                      'package_version':version(backend),'ase_version':version('ase'),
                      'torch_version':version('torch'),'device':args.device,
                      'calculator':'CHGNetCalculator default' if backend=='chgnet' else 'MatterSimCalculator default'}
            cache=ReferenceEnergyCache(args.cache_dir,identity,REFERENCE_VERSION,cfg)
            clock=perf_counter()
            calculator=make_calculator(backend,checkpoint,args.device)
            init_seconds=perf_counter()-clock
            evaluated=[]
            for i,record in enumerate(records,1):
                entry=cache.evaluate(Structure.from_dict(record['structure']),record['reference_id'],calculator)
                evaluated.append(entry)
                print(f'{backend} {i}/{len(records)} {record["reference_id"]}: {entry["status"]}; cached={entry["cache_hit"]}',flush=True)
                atomic_json(output/f'{backend}_reference_results.json',evaluated)
            candidates={}
            for row in historical:
                if row['chemical_system']!=args.system:
                    continue
                # Independent calculator-specific zero-pressure geometry, with no cross-model energies.
                source=Path(row['backends'][backend]['equilibrium_cif'])
                entry=cache.evaluate(Structure.from_file(source),row['candidate_id'],calculator)
                candidate_results={}
                for name,keys in sets.items():
                    subset=[value for record,value in zip(records,evaluated) if record['structure_sha256'] in set(keys)]
                    info={**coverage,'selected_subset':name,'selected_count':len(subset),
                          'full_local_reference_count':len(records), 'dft_selection_only':True}
                    candidate_results[name]=evaluate_local_hull(subset,entry,requested_elements=args.system.split('-'),coverage=info)
                # Validate that model-stable reference phases decompose onto their hull at ~0.
                candidates[row['candidate_id']]={'energy_record':entry,'sensitivity':candidate_results}
            successful=[e for e in evaluated if e['status']=='success']
            validations=[]
            full_results=next(iter(candidates.values()))['sensitivity']['expanded_all'] if candidates else {}
            stable_ids=set(full_results.get('model_stable_reference_ids',[]))
            for e in successful:
                if e['source_id'] in stable_ids:
                    v=evaluate_local_hull(evaluated,e,requested_elements=args.system.split('-'),coverage=coverage)
                    validations.append({'reference_id':e['source_id'],'valid':v['valid'],
                                        'signed_distance_ev_atom':v['signed_reference_hull_distance_ev_atom']})
            # Novel against entire unchanged exact-chemical-system/formula corpus; not DFT-pruned sets.
            matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False,allow_subset=False)
            for cid,item in candidates.items():
                e=item['energy_record']
                if e['status']=='success':
                    crystal=Structure.from_file(e['relaxed_cif'])
                    refs=[x.structure for x in reference.entries_by_chemsys.get(args.system,[])
                          if x.composition.reduced_formula==crystal.composition.reduced_formula]
                    item['novel']=not any(matcher.fit(crystal,r) for r in refs)
                    item['novelty_reference_structure_count']=len(refs)
                    item['novelty_scope']='full frozen Alex-MP same-formula corpus, unfiltered by DFT hull or element policy'
            all_results[backend]={'calculation_identity':cache.identity,'reference_results':evaluated,
                'candidate_results':candidates,'stable_reference_checks':validations,
                'success_count':len(successful),'failed_count':len(evaluated)-len(successful),
                'cache_hit_count':sum(e['cache_hit'] for e in evaluated),
                'cache_new_calculations':sum(not e['cache_hit'] for e in evaluated),
                'candidate_cache_hit_count':sum(c['energy_record']['cache_hit'] for c in candidates.values()),
                'candidate_new_calculations':sum(not c['energy_record']['cache_hit'] for c in candidates.values()),
                'reference_relaxation_wall_seconds':sum(e['wall_seconds'] for e in evaluated if not e['cache_hit']),
                'reused_reference_historical_wall_seconds':sum(e['wall_seconds'] for e in evaluated if e['cache_hit']),
                'model_initialization_wall_seconds':init_seconds,'wall_seconds':perf_counter()-clock,
                'gpu_compute_seconds':None}
            atomic_json(output/f'{backend}_pilot.json',all_results[backend])
            del calculator
        # Evaluation conjunction: conclusive element/property rejection avoids unnecessary hull computation.
        evaluations={}
        for backend in checkpoint_paths:
            evaluated_rows=[]
            for row in historical:
                physics=row['backends'][backend]
                local=all_results[backend]['candidate_results'].get(row['candidate_id'])
                full=local['sensitivity']['expanded_all'] if local else None
                # Classification is local-reference conditional, never a proof of full thermodynamic stability.
                near_hull=(full['energy_above_hull_ev_atom']<.1 if full and full['valid']
                           and not full['failed_or_missing_references'] else None)
                components={'element':row['elemental_constraint_pass'],'near_hull_local':near_hull,
                            'unique':None,'novel':local.get('novel') if local else None,
                            'bulk_modulus':physics['property_pass']}
                # Recompute same-model within-run uniqueness from all eight validated EOS equilibrium structures.
                representatives=[]
                for other in historical:
                    s=Structure.from_file(other['backends'][backend]['equilibrium_cif'])
                    is_unique=not any(matcher.fit(s,known) for known in representatives)
                    if is_unique: representatives.append(s)
                    if other['candidate_id']==row['candidate_id']:
                        components['unique']=is_unique
                        break
                evaluated_rows.append({'candidate_id':row['candidate_id'],'components':components,
                                       **classify_sunp(components),
                                       'hull_approximate':True,'element_policy_approved':False})
            evaluations[backend]={'candidates':evaluated_rows,**summarize_sunp(evaluated_rows),
                'rejection_counts':{k:sum(r['components'][k] is False for r in evaluated_rows)
                                    for k in ['element','near_hull_local','unique','novel','bulk_modulus']},
                'missing_or_invalid_hull_count':sum(r['components']['near_hull_local'] is None for r in evaluated_rows),
                'formal_freeze_status':'not_approved_element_policy_and_pilot_approximate_hulls'}
        atomic_json(output/'historical_v31_evaluation.json',evaluations)
        atomic_json(output/'summary_v31.json',{
            'system':args.system,'coverage':coverage,'nested_counts':{k:len(v) for k,v in sets.items()},
            'models':{b:{k:v for k,v in result.items() if k not in ['reference_results','candidate_results']} for b,result in all_results.items()},
            'historical_evaluation':evaluations,'original_sun_count':sum(r['original_sun'] is True for r in historical),
                'legacy_diagnostic_sunp_count':json.loads((args.run_dir/'benchmark_v3_20261127/summary_v3.json').read_text())['legacy_mattersim_sunp_diagnostic_count'],
                'element_policy':config,'gpu_compute_seconds':None,
                'total_wall_seconds':perf_counter()-run_started,
                'wall_timing_scope':'includes reference loading/extraction, model initialization, cache/physics, matching and aggregation; excludes process import/startup and final cleanup',
                'gpu_peak_memory_mib':None})
    finally:
        reference.impl.cleanup()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--elements',type=Path,default=Path('configs/benchmark-v31-elements-proposed.json'))
    parser.add_argument('--reference',type=Path,default=Path('results/mattersim_assets/reference_TRI2024correction.gz'))
    parser.add_argument('--system',default='Ca-Cl')
    parser.add_argument('--cache-dir',type=Path,default=Path('results/reference_energy_cache_v31'))
    parser.add_argument('--chgnet-checkpoint',type=Path,required=True)
    parser.add_argument('--mattersim-checkpoint',type=Path,default=Path('results/mattersim_assets/mattersim-v1.0.0-1M.pth'))
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--max-references',type=int,default=44)
    parser.add_argument('--execute',action='store_true')
    run_pilot(parser.parse_args())


if __name__=='__main__':
    main()
