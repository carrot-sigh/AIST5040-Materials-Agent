"""CPU-only evidence report for pilots and paired real-feedback development replay."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from .benchmark import _hash
from .diagnostic_feedback import build_feedback,statistics
from .local_hull import evaluate_local_hull,classify_sunp,summarize_sunp
from .discovery_pilot import classify_near_hull
from .phase21_report import write_records_csv
from .reference_cache import atomic_json
from .search_reward import dual_endpoints,reward_summary


def preserved(root):
    hashes=json.loads((root/'preserved_hashes.json').read_text())
    changed=[p for p,h in hashes.items() if not Path(p).is_file() or _hash(p)!=h]
    if changed:raise ValueError(f'historical files changed: {changed}')
    return {'verified_files':len(hashes),'changed':changed}


def report(root):
    from ..reference_loader import load_reference
    output=root/'reports';output.mkdir(exist_ok=False)
    verification=preserved(root)
    pool=json.loads((root/'action_pool.json').read_text())
    execution=json.loads((root/'paired_replay/execution_manifest.json').read_text())
    experiments={'exp002r':Path('results/phase21_20261127/exp002r'),
        'exp003':Path('results/phase21_20261127/exp003'),'exp004':root/'exp004','exp005':root/'exp005'}
    for policy,ledger in execution['policies'].items():experiments[f'paired_{policy}']=Path(ledger['physical_run'])
    comparisons=[];candidates=[];sensitivities=[];feedback={}
    reference=load_reference(Path('results/mattersim_assets/reference_TRI2024correction.gz'))
    try:
        for exp,out in experiments.items():
            evaluation=out/('evaluation_updated' if exp=='exp002r' else 'evaluation_validated')
            config=json.loads((out/'run_config.json').read_text())
            manifest=json.loads((out/'bounded_reference_manifest.json').read_text())
            refs={b:json.loads((out/f'{b}_references.json').read_text()) for b in ['chgnet','mattersim']}
            common=set.intersection(*[{r['input_structure_sha256'] for r in v['records'] if r['status']=='success'} for v in refs.values()])
            summary=json.loads((evaluation/'summary.json').read_text())
            for backend in ['chgnet','mattersim']:
                rows=deepcopy(json.loads((evaluation/f'{backend}_candidate_results.json').read_text()))
                operational=[];conservative=[]
                for r in rows:
                    endpoints=dual_endpoints(r,config['stability_threshold_ev_atom'])
                    operational.append(endpoints['operational']);conservative.append(endpoints['conservative'])
                    h=r['hull_sensitivity']['expanded_all'];eos=r.get('eos') or {}
                    common_hull=evaluate_local_hull([v for v in refs[backend]['records'] if v['input_structure_sha256'] in common],
                        r['energy_record'],requested_elements=config['chemical_system'].split('-'),coverage=manifest['coverage'],allowed_step_limits=[300,900])
                    common_hull['failed_or_missing_references']=len(manifest['records'])-len(common)
                    all_sensitivity={**r['hull_sensitivity'],'common_successful_structure_ids':common_hull}
                    for name,sh in all_sensitivity.items():
                        sensitivities.append({'experiment':exp,'backend':backend,'candidate_id':r['candidate_id'],
                            'reference_subset':name,'signed_hull_distance_ev_atom':sh.get('signed_reference_hull_distance_ev_atom'),
                            'missing_reference_count':sh.get('failed_or_missing_references'),
                            'conservative_near_hull':classify_near_hull(sh,.1)['pass'],
                            'competing_phases':sh.get('decomposition'),'common_successful_count':len(common)})
                    candidates.append({'experiment':exp,'backend':backend,'chemical_system':config['chemical_system'],
                        'candidate_id':r['candidate_id'],'formula':r['formula'],'original_cif':r['original_cif'],
                        'original_cif_sha256':r['original_cif_sha256'],'relaxed_cif':r['energy_record']['relaxed_cif'],
                        'relaxation_status':r['energy_record']['status'],'signed_hull_distance_ev_atom':h.get('signed_reference_hull_distance_ev_atom'),
                        'energy_above_hull_ev_atom':h.get('energy_above_hull_ev_atom'),'competing_phases':h.get('decomposition'),
                        'bulk_modulus_gpa':eos.get('bulk_modulus_gpa'),'eos_status':eos.get('status'),
                        'eos_fit_rmse_ev_atom':eos.get('fit_rmse_ev_atom'),**r['components'],
                        'operational_status':endpoints['operational']['status'],'conservative_status':endpoints['conservative']['status'],
                        'missing_references':h.get('failed_or_missing_references'),
                        'missing_indexed_subsystems':manifest['coverage']['missing_subsystems'],'hull_version':h.get('reference_hull_version')})
                    # Feedback follows explicit conservative endpoint, without modifying historical rows.
                    r['components']=endpoints['conservative']['components']
                    r.update(classify_sunp(r['components']))
                modelsummary=summary['models'][backend]
                comparisons.append({'experiment':exp,'backend':backend,'chemical_system':config['chemical_system'],
                    'generated_count':summary.get('actual_generated_count',16),'prescreen_counts':summary.get('prescreen_counts'),
                    'selected_count':len(rows),'relaxation_successes':sum(r['energy_record']['status']=='success' for r in rows),
                    'valid_eos':sum((r.get('eos') or {}).get('status')=='success' for r in rows),
                    'high_k_count':sum(r['components']['bulk_modulus'] is True for r in rows),
                    'novel_count':sum(r['components']['novel'] is True for r in rows),'unique_count':sum(r['components']['unique'] is True for r in rows),
                    'operational':summarize_sunp(operational),'conservative':summarize_sunp(conservative),
                    'hull_statistics':statistics([r['hull_sensitivity']['expanded_all'].get('signed_reference_hull_distance_ev_atom') for r in rows]),
                    'bulk_modulus_statistics':statistics([(r.get('eos') or {}).get('bulk_modulus_gpa') for r in rows]),
                    'reference_successes':refs[backend]['successful'],'reference_failures':refs[backend]['failed'],
                    'reference_full_count':len(manifest['records']),'reference_included_count':len(manifest['included_structure_hashes']),
                    'missing_indexed_subsystems':manifest['coverage']['missing_subsystems'],
                    'reference_new_calculations':refs[backend].get('new_calculations'),
                    'reference_cache_hits':refs[backend].get('cache_hits'),'common_successful_references':len(common),
                    'generation_wall_seconds':summary.get('generation_wall_seconds'),
                    'candidate_backend_wall_seconds':modelsummary.get('wall_seconds'),
                    'candidate_evaluation_stage_wall_seconds':summary.get('evaluation_stage_wall_seconds'),
                    'gpu_compute_seconds':None})
                if backend=='chgnet':
                    collisions={};matcher=StructureMatcher(**config['matcher'])
                    for r in rows:
                        if r['energy_record']['status']!='success':collisions[r['candidate_id']]=None;continue
                        crystal=Structure.from_file(r['energy_record']['relaxed_cif'])
                        system='-'.join(sorted(e.symbol for e in crystal.composition.elements))
                        hits=sorted(str(e.entry_id) for e in reference.entries_by_chemsys.get(system,[]) if
                            e.composition.reduced_formula==crystal.composition.reduced_formula and matcher.fit(crystal,e.structure))
                        if (not hits)!=r['components']['novel']:raise ValueError('novelty replay mismatch')
                        collisions[r['candidate_id']]=hits
                    scalar,diagnostic=build_feedback(rows,novelty_collisions=collisions)
                    reward,rewards=reward_summary(rows);scalar['auxiliary_reward']=reward;diagnostic['scalar']=scalar
                    comparisons[-1]['auxiliary_reward']=reward
                    for name,data in [('scalar_feedback',scalar),('diagnostic_feedback',diagnostic),('reward_records',rewards)]:
                        atomic_json(output/exp/f'{name}.json',data)
                    feedback[exp]={'scalar':scalar,'rewards':rewards}
    finally:reference.impl.cleanup()
    write_records_csv(output/'candidate_results.csv',candidates)
    write_records_csv(output/'comparison.csv',comparisons)
    write_records_csv(output/'reference_sensitivity.csv',sensitivities)
    atomic_json(output/'candidate_results.json',candidates)
    atomic_json(output/'comparison.json',comparisons)
    request_records={}
    for policy in ['scalar','diagnostic']:
        request_records[policy]=[json.loads(x) for x in (root/f'paired_replay/{policy}_requests.jsonl').read_text().splitlines()]
    api={policy:{'http_attempts':len(records),'accepted':sum(r['outcome']=='accepted' for r in records),
        'model_ids':sorted({r['response_model'] for r in records if r.get('response_model')}),
        'input_tokens':sum(r.get('input_tokens') or 0 for r in records),
        'output_tokens':sum(r.get('output_tokens') or 0 for r in records),
        'cached_input_tokens':sum(r.get('cached_input_tokens') or 0 for r in records),
        'latency_seconds':sum(r['elapsed_seconds'] for r in records),
        'token_rate_estimated_cost_usd':sum(r['total_cost_usd'] for r in records) if all(r.get('total_cost_usd') is not None for r in records) else None,
        'actual_invoiced_cost_usd':None} for policy,records in request_records.items()}
    reference_costs={}
    unique_attempts={}
    for exp in ['exp004','exp005']:
        reference_costs[exp]={}
        for backend in ['chgnet','mattersim']:
            data=json.loads((root/f'{exp}/{backend}_references.json').read_text())
            reference_costs[exp][backend]={k:v for k,v in data.items() if k not in ['records','attempt_ledger','model_identity']}
            for row in data['attempt_ledger']:
                for attempt in row['attempts']:
                    if not attempt['cache_hit']:unique_attempts[attempt['cache_key']]=attempt
    newphysics={}
    unique_runs=[root/'exp004',root/'exp005']+[Path(x) for x in sorted({r['physical_run'] for r in execution['policies'].values()})]
    for directory in unique_runs:
        summary=json.loads((directory/'evaluation_validated/summary.json').read_text())
        newphysics[str(directory)]={'generation_count':summary['actual_generated_count'],'generation_wall_seconds':summary['generation_wall_seconds'],
            'candidate_relaxation_attempts':sum(v['attempts'] for v in summary['models'].values()),
            'eos_volume_optimizations':sum(len((r.get('eos') or {}).get('sampled_volumes_ang3',[])) for b in ['chgnet','mattersim'] for r in
                json.loads((directory/f'evaluation_validated/{b}_candidate_results.json').read_text())),
            'single_point_attempts':summary['single_point_attempts'],
            'evaluation_wall_seconds':summary['evaluation_stage_wall_seconds'],'gpu_compute_seconds':None}
    summary={'phase':'2.2/3.0','provisional':True,'element_policy_approved':False,
        'preservation':verification,'action_pool':pool,'comparison':comparisons,'paired_execution':execution,'api':api,
        'reference_costs':reference_costs,'new_reference_unique_attempts':len(unique_attempts),
        'new_reference_attempt_successes':sum(r['status']=='success' for r in unique_attempts.values()),
        'new_reference_attempt_failures':sum(r['status']!='success' for r in unique_attempts.values()),
        'unique_physical_runs':newphysics,'gpu_compute_seconds':None,
        'limitations':['development replay not formal independent two-round search','one paired decision cannot establish diagnostic superiority',
            'approximate reference coverage and model-domain uncertainty remain','actual invoice API costs unavailable; estimated token costs explicitly separated']}
    atomic_json(output/'experiment_summary.json',summary)
    atomic_json(output/'preservation_verification.json',verification)
    print(json.dumps({'comparison':comparisons,'api':api,'preservation':verification},indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    report(p.parse_args().output_dir)

if __name__=='__main__':main()
