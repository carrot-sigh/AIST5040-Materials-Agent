"""Phase 2.1 bounded reference remediation; immutable originals and shared policy."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from pymatgen.core import Structure

from .benchmark import _hash
from .discovery_pilot import (checkpoints, model_identity, classify_near_hull, write_csv)
from .eos import EOSConfig
from .local_hull import evaluate_local_hull, classify_sunp, summarize_sunp
from .local_reference import REFERENCE_VERSION, dft_nested_sets
from .pilot_v31 import make_calculator
from .reference_cache import ReferenceEnergyCache, atomic_json

BACKENDS = ('chgnet', 'mattersim')


def select_large_references(manifests, structure_budget=20):
    """One system-independent, outcome-blind ranking of the declared two-system union."""
    if isinstance(structure_budget, bool) or not isinstance(structure_budget, int) or not 0 <= structure_budget <= 20:
        raise ValueError('large reference structure budget must be between zero and twenty')
    unique = {}
    for manifest in manifests:
        for record in manifest['records']:
            if len(record['structure']['sites']) <= 64:
                continue
            key = record['structure_sha256']
            item = {'record': record, 'dft_distance_ev_atom': manifest['dft_distances'][key]}
            if key not in unique or item['dft_distance_ev_atom'] < unique[key]['dft_distance_ev_atom']:
                unique[key] = item
    ordered = sorted(unique.values(), key=lambda x: (x['dft_distance_ev_atom'],
                     len(x['record']['structure']['sites']), x['record']['reference_id']))
    return ordered[:structure_budget], ordered[structure_budget:]


def retry_cache(base):
    return ReferenceEnergyCache(base.directory, base.model_identity, base.reference_version,
                                replace(base.config, max_ionic_steps=900))


def evaluate_bounded_reference(structure, source_id, base, calculator, *, retry_allowed):
    """One 300-step attempt, then at most one separately keyed 900-step attempt.

    Failed cached retries are final. Never use retry_failed=True or overwrite
    the 300-step cache. Both attempts start at the original reference geometry.
    """
    first = base.evaluate(structure, source_id, calculator)
    attempts = [first]
    if first['status'] != 'success' and retry_allowed:
        second = retry_cache(base).evaluate(structure, source_id, calculator)
        attempts.append(second)
    selected = next((r for r in reversed(attempts) if r['status'] == 'success'), attempts[-1])
    return selected, attempts


def prepare(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out/'reference_plan.json').exists():
        raise FileExistsError('reference plan already exists')
    if not (out/'bcv_full_manifest.json').exists():
        from ..reference_loader import load_reference, TRI2024_SHA256
        from .local_reference import extract_reference
        reference = load_reference(args.reference)
        try:
            records, coverage = extract_reference(reference, 'B-C-V')
            nested, distances = dft_nested_sets(records)
            atomic_json(out/'bcv_full_manifest.json', {'records':records, 'coverage':coverage,
                'nested_sets':nested, 'dft_distances':distances, 'reference_sha256':TRI2024_SHA256})
        finally:
            reference.impl.cleanup()
    preserved = [p for p in args.original.rglob('*') if p.is_file()]
    preserved += [Path('src/materials_agent/agent')/n for n in
                  ['prompts_v2.py','openai_planner_v2.py','openai_v2_experiment.py']]
    atomic_json(out/'preserved_artifact_hashes.json', {str(p):_hash(p) for p in preserved})
    old = json.loads((args.original/'bounded_reference_manifest.json').read_text())
    new = json.loads((out/'bcv_full_manifest.json').read_text())
    selected, excluded = select_large_references([old, new])
    keys = {x['record']['structure_sha256'] for x in selected}
    failed_audit = []
    excluded_audit = []
    for backend in BACKENDS:
        report = json.loads((args.original/f'{backend}_references.json').read_text())
        indexed = {r['structure_sha256']: r for r in old['records']}
        for record in report['records']:
            if record['status'] == 'success': continue
            source = indexed[record['input_structure_sha256']]
            dft = old['dft_distances'][source['structure_sha256']]
            failed_audit.append({'reference_id': record['source_id'], 'composition': record['composition'],
                'num_atoms': record['num_atoms'], 'backend': backend,
                'model_identity': report['model_identity'], 'failure_category': 'step_limit_nonconvergence',
                'original_cache_key': record['cache_key'], 'original_status': record['status'],
                'final_optimization': record.get('relaxation_result'), 'dft_distance_ev_atom': dft,
                'original_dft_metadata': source['provenance'],
                'hull_relevance': 'high DFT polymorph; ML relevance unknown until converged, not assumed irrelevant',
                'retry_max_steps': 900, 'retry_stopping_rule': 'one retry only from original structure; same force/filter/model convention'})
    for record in old['records']:
        if len(record['structure']['sites']) <= 64: continue
        excluded_audit.append({'reference_id': record['reference_id'], 'formula': record['reduced_formula'],
            'composition': Structure.from_dict(record['structure']).composition.as_dict(),
            'num_atoms': len(record['structure']['sites']),
            'dft_distance_ev_atom': old['dft_distances'][record['structure_sha256']],
            'original_metadata': record['provenance'], 'exclusion_reason': 'EXP-002 64-atom cap',
            'selected_for_remediation': record['structure_sha256'] in keys,
            'estimated_cost': 'one 300-step full-cell relaxation per model; seconds to minutes, model/size dependent',
            'hull_relevance': 'near-hull priority' if old['dft_distances'][record['structure_sha256']] <= .2 else 'DFT-high; ML relevance remains possible'})
    plan = {'status': 'provisional', 'base_max_steps': 300, 'retry_max_steps': 900,
        'fmax_ev_ang': .03, 'retry_policy': 'original geometry, at most one per failed <=64-atom reference; large references one attempt only',
        'original_retry_count': len(failed_audit), 'large_model_call_budget': 40,
        'large_selected': selected, 'large_unselected': excluded,
        'large_priority': 'union of B-C-Ti and B-C-V; ascending frozen DFT distance, atom count, reference ID; no generated candidate labels',
        'wall_estimate': 'roughly 5-20 minutes for remediation plus V-specific reference work; hard per-calculation step limits; no GPU-kernel estimate',
        'original_summary_sha256': _hash(args.original/'experiment_summary.json'),
        'gpu_compute_seconds': None}
    if len(failed_audit) != 15 or 2*len(selected) > 40:
        raise ValueError('unexpected audited workload')
    atomic_json(out/'reference_failure_audit.json', failed_audit)
    atomic_json(out/'excluded_reference_audit.json', excluded_audit)
    atomic_json(out/'reference_plan.json', plan)
    for label, manifest in [('exp002r',old),('exp003',new)]:
        keep = [r for r in manifest['records'] if len(r['structure']['sites'])<=64 or r['structure_sha256'] in keys]
        ids = {r['structure_sha256'] for r in keep}
        sets, distances = dft_nested_sets(manifest['records'])
        result = {**manifest, 'included_structure_hashes': sorted(ids),
                  'nested_sets': {k:[s for s in values if s in ids] for k,values in sets.items()},
                  'excluded_by_atom_cap': [r['reference_id'] for r in manifest['records'] if r not in keep],
                  'reference_policy': plan['large_priority'], 'dft_distances': distances}
        destination = out/label
        destination.mkdir(exist_ok=False)
        atomic_json(destination/'bounded_reference_manifest.json', result)
        config = json.loads(Path('configs/exp002-high-k-pilot.json').read_text())
        config.update(experiment_id=label.upper().replace('EXP','EXP-'),
                      chemical_system='B-C-Ti' if label=='exp002r' else 'B-C-V',
                      reference_allowed_step_limits=[300,900], reference_max_count=160,
                      count_omitted_references_as_missing=True,
                      reference_primary_set='shared_phase21_bounded_union',
                      reference_exclusion_note='shared 40-model-call union budget; unresolved computations retained')
        atomic_json(destination/'run_config.json',config)
        if label=='exp003':
            config['candidate_prefix']='exp003'
            atomic_json(destination/'run_config.json',config)
            existing=Path('configs/exp003-high-k-pilot.json')
            if existing.exists() and json.loads(existing.read_text())!=config:
                raise ValueError('existing EXP-003 configuration differs; refusing replacement')
            atomic_json('configs/exp003-high-k-pilot.json',config)
        print(label, 'total',len(manifest['records']), 'selected',len(keep), 'excluded',len(manifest['records'])-len(keep),flush=True)
    print('Original failed retry count:',len(failed_audit),'large model-call maximum:',2*len(selected),flush=True)


def run_references(args):
    root = args.output_dir
    plan = json.loads((root/'reference_plan.json').read_text())
    out = root/args.experiment
    if (out/'reference_stage_cost.json').exists(): raise FileExistsError('reference stage complete')
    manifest = json.loads((out/'bounded_reference_manifest.json').read_text())
    keys = set(manifest['included_structure_hashes'])
    records = [r for r in manifest['records'] if r['structure_sha256'] in keys]
    if len(records)>160: raise ValueError('reference workload above declared cap')
    approved_large = {x['record']['structure_sha256'] for x in plan['large_selected']}
    if len(approved_large)*2 > 40 or any(len(r['structure']['sites'])>64 and
            r['structure_sha256'] not in approved_large for r in records):
        raise ValueError('unapproved large-reference workload')
    started = perf_counter()
    for backend, checkpoint in checkpoints(args).items():
        clock = perf_counter()
        identity = model_identity(backend,checkpoint,args.device)
        cache = ReferenceEnergyCache(args.cache_dir,identity,REFERENCE_VERSION,EOSConfig())
        calc = make_calculator(backend,checkpoint,args.device)
        initialization = perf_counter()-clock
        evaluated, ledger = [], []
        for i, source in enumerate(records,1):
            structure=Structure.from_dict(source['structure'])
            result, attempts = evaluate_bounded_reference(structure,source['reference_id'],cache,calc,
                                                          retry_allowed=len(structure)<=64)
            evaluated.append(result)
            ledger.append({'reference_id':source['reference_id'],'structure_sha256':source['structure_sha256'],
                           'attempts': attempts, 'selected_cache_key':result['cache_key']})
            report={'records':evaluated,'attempt_ledger':ledger,'model_identity':identity,
                    'successful':sum(x['status']=='success' for x in evaluated),
                    'failed':sum(x['status']!='success' for x in evaluated),
                    'cache_hits':sum(a['cache_hit'] for x in ledger for a in x['attempts']),
                    'new_calculations':sum(not a['cache_hit'] for x in ledger for a in x['attempts']),
                    'new_large_calculations':sum(not a['cache_hit'] and a['num_atoms']>64 for x in ledger for a in x['attempts']),
                    'new_retry_calculations':sum(not a['cache_hit'] and a['calculation_identity']['relaxation']['max_ionic_steps']==900 for x in ledger for a in x['attempts']),
                    'wall_seconds':perf_counter()-clock,'initialization_wall_seconds':initialization,
                    'gpu_compute_seconds':None}
            atomic_json(out/f'{backend}_references.json',report)
            print(args.experiment,backend,f'{i}/{len(records)}',source['reference_id'],result['status'],
                  'attempt cache hits', [x['cache_hit'] for x in attempts],flush=True)
        del calc
    # Count union across all stage ledgers, not per-system budgets that double spend.
    large_keys=set(); original_retry_keys=set()
    audited={(r['backend'],r['reference_id']) for r in json.loads((root/'reference_failure_audit.json').read_text())}
    for directory in (root/'exp002r',root/'exp003'):
        for backend in BACKENDS:
            path=directory/f'{backend}_references.json'
            if not path.exists(): continue
            for row in json.loads(path.read_text())['attempt_ledger']:
                for attempt in row['attempts']:
                    if attempt['num_atoms']>64: large_keys.add(attempt['cache_key'])
                    if (backend,row['reference_id']) in audited and attempt['calculation_identity']['relaxation']['max_ionic_steps']==900:
                        original_retry_keys.add(attempt['cache_key'])
    if len(large_keys)>plan['large_model_call_budget'] or len(original_retry_keys)>15:
        raise AssertionError('bounded workload exceeded')
    atomic_json(out/'reference_stage_cost.json',{'wall_seconds':perf_counter()-started,
        'union_large_cache_records':len(large_keys),'original_failed_retry_cache_records':len(original_retry_keys),
        'gpu_compute_seconds':None})


def recompute_original(args):
    out=args.output_dir/'exp002r'
    destination=out/'evaluation_updated'
    destination.mkdir(exist_ok=False)
    manifest=json.loads((out/'bounded_reference_manifest.json').read_text())
    oldmanifest=json.loads((args.original/'bounded_reference_manifest.json').read_text())
    oldkeys=set(oldmanifest['included_structure_hashes'])
    oldincluded=[r for r in oldmanifest['records'] if r['structure_sha256'] in oldkeys]
    included=[r for r in manifest['records'] if r['structure_sha256'] in set(manifest['included_structure_hashes'])]
    reports={b:json.loads((out/f'{b}_references.json').read_text()) for b in BACKENDS}
    success={b:{r['source_id'] for r in reports[b]['records'] if r['status']=='success'} for b in BACKENDS}
    common=success['chgnet']&success['mattersim']
    all_results={}; sensitivity=[]
    for backend in BACKENDS:
        original=json.loads((args.original/f'{backend}_references.json').read_text())['records']
        updated=reports[backend]['records']
        rows=json.loads((args.original/f'evaluation_validated/{backend}_candidate_results.json').read_text())
        variants={'original':original,
                  'remediated_original_subset':[e for r,e in zip(included,updated) if r['structure_sha256'] in oldkeys],
                  'expanded_attempted':updated,
                  'common_successful':[e for e in updated if e['source_id'] in common],
                  'model_all_successful':[e for e in updated if e['status']=='success']}
        for row in rows:
            energy=row['energy_record']
            if _hash(row['original_cif'])!=row['original_cif_sha256']: raise ValueError('historical input changed')
            results={}
            for name,refs in variants.items():
                # Filtering unsuccessful phases does not erase known coverage gaps.
                h=evaluate_local_hull(refs,energy,requested_elements=['B','C','Ti'],allowed_step_limits=[300,900])
                missing=len(manifest['records'])-sum(x['status']=='success' for x in refs)
                h['failed_or_missing_references']=missing
                h['coverage']={'scope':name,'full_corpus_count':len(manifest['records']),
                               'included_successful_count':sum(x['status']=='success' for x in refs),
                               'omitted_or_unsuccessful':missing,'approximate':True}
                results[name]=h
                c=classify_near_hull(h,.1)
                sensitivity.append({'backend':backend,'candidate_id':row['candidate_id'],'formula':row['formula'],
                    'reference_set':name,'signed_hull_distance_ev_atom':h.get('signed_reference_hull_distance_ev_atom'),
                    'near_hull':c['pass'],'failed_or_omitted_references':missing,
                    'competing_phases':h.get('decomposition'),'reason':c['reason']})
            row['reference_comparison']=results
            row['historical_hull_sensitivity']=row['hull_sensitivity']
            row['hull_sensitivity']={'expanded_all':results['expanded_attempted']}
            row['stability_interpretation']=classify_near_hull(results['expanded_attempted'],.1)
            row['components']['near_hull_local']=row['stability_interpretation']['pass']
            row.update(classify_sunp(row['components']))
        atomic_json(destination/f'{backend}_candidate_results.json',rows)
        all_results[backend]={'candidates':rows,**summarize_sunp(rows)}
    write_csv(destination/'candidate_results.csv',all_results)
    atomic_json(destination/'reference_sensitivity.json',sensitivity)
    atomic_json(destination/'summary.json',{'models':{b:{k:v for k,v in r.items() if k!='candidates'} for b,r in all_results.items()},
        'common_successful_reference_count':len(common),'reference_counts':{b:{k:v for k,v in r.items() if k not in ['records','attempt_ledger']} for b,r in reports.items()},
        'new_candidate_physics_calls':0,'eos_reused':True,'provisional':True,'gpu_compute_seconds':None})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','references','recompute'],required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--original',type=Path,default=Path('results/exp002_20261127'))
    parser.add_argument('--experiment',choices=['exp002r','exp003'],default='exp002r')
    parser.add_argument('--cache-dir',type=Path,default=Path('results/reference_energy_cache_v31'))
    parser.add_argument('--reference',type=Path,default=Path('results/mattersim_assets/reference_TRI2024correction.gz'))
    parser.add_argument('--chgnet-checkpoint',type=Path,default=Path('../.venvs/mattergen/lib/python3.10/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar'))
    parser.add_argument('--mattersim-checkpoint',type=Path,default=Path('results/mattersim_assets/mattersim-v1.0.0-1M.pth'))
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    if args.stage=='prepare': prepare(args)
    elif args.stage=='references': run_references(args)
    else: recompute_original(args)


if __name__=='__main__': main()
