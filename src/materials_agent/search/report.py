"""CPU-only auditable EXP-006 exports; no calls or new physics."""
import csv
import json
from pathlib import Path
from collections import Counter
from materials_agent.evaluation.v3.benchmark import _hash
from .journal import save


def csv_file(path, rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def build_report(root):
    root=Path(root)
    if not (root/'summary.json').exists():
        return partial_report(root)
    summary=json.loads((root/'summary.json').read_text())
    calls=[json.loads(line) for line in (root/'api_requests.jsonl').read_text().splitlines() if line.strip()]
    operations=[]
    for file in (root/'operations').glob('*/result.json'):
        intent=json.loads((file.parent/'intent.json').read_text());result=json.loads(file.read_text())['value']
        operations.append((intent['key'],result))
    generation=[v for k,v in operations if k.startswith('generate:')]
    relax=[v for k,v in operations if k.startswith('relax:')]
    eos=[v for k,v in operations if k.startswith('eos:')]
    spe=[v for k,v in operations if k.startswith('spe:')]
    costs={'unique_physical_rounds':len(generation),'requested_physical_generation_slots':16*len(generation),
           'actual_generated_structures':sum(g['metadata']['actual_generated_count'] for g in generation),
           'generation_wall_seconds':sum(g['wall_seconds'] for g in generation),
           'spe_calls':len(spe),'spe_successes':sum(v['spe_status']=='success' for v in spe),
           'spe_wall_seconds':sum(v['wall_seconds'] for v in spe),
           'candidate_equilibrium_operations':len(relax),
           'new_candidate_relaxations':sum(not v['cache_hit'] for v in relax),
           'candidate_energy_cache_hits':sum(v['cache_hit'] for v in relax),
           'candidate_relaxation_wall_seconds_new':sum(v.get('wall_seconds',0) for v in relax if not v['cache_hit']),
           'eos_operations':sum(v is not None for v in eos),
           'eos_valid':sum(v is not None and v['status']=='success' for v in eos),
           'eos_volume_optimizations':sum(len(v['sampled_volumes_ang3']) for v in eos if v),
           'eos_wall_seconds':sum(v['runtime_seconds'] for v in eos if v),
           'reference_new_computations':0,'reference_cache_policy':'fixed report records only; no reference evaluate calls',
           'physical_wall_clock_not_gpu_kernel_time':True,'gpu_compute_seconds':None,
           'api_requests':len(calls),'accepted_gpt_decisions':sum(c['outcome']=='accepted' for c in calls),
           'api_rejected_or_error':sum(c['outcome']!='accepted' for c in calls),
           'api_wall_seconds':sum(c['elapsed_seconds'] for c in calls),
           'input_tokens':sum(c.get('input_tokens') or 0 for c in calls),
           'output_tokens':sum(c.get('output_tokens') or 0 for c in calls),
           'cached_input_tokens':sum(c.get('cached_input_tokens') or 0 for c in calls),
           'api_estimated_cost_usd':sum(c['total_cost_usd'] for c in calls) if all(c.get('total_cost_usd') is not None for c in calls) else None,
           'api_invoice_cost_usd':None,
           'returned_models':sorted({c['response_model'] for c in calls if c.get('response_model')}),
           'invocations':[json.loads(line) for line in (root/'invocations.jsonl').read_text().splitlines()] if (root/'invocations.jsonl').exists() else []}
    summary['costs']=costs
    comparison=[];candidate_rows=[];curve_rows=[];round_rows=[];analysis={}
    for variant,metrics in summary['methods'].items():
        rounds=[json.loads(p.read_text()) for p in sorted((root/'trajectories'/variant).glob('round-*.json'))]
        analysis[variant]={'actions':[r['chemical_system'] for r in rounds],
            'new_system_rounds':sum(r['chemical_system'] not in [p['chemical_system'] for p in rounds[:i]] for i,r in enumerate(rounds)),
            'gpt_vs_fallback':dict(Counter(r['decision']['decision_source'] for r in rounds)),
            'observed_evidence_counts':[len(r['decision'].get('observed_physical_evidence',[])) for r in rounds],
            'hypotheses_remain_unverified':True,'semantic_grounding_not_guaranteed':True,
            'diagnostic_reference_ids_cited':[item['evidence_id'] for r in rounds for item in r['decision'].get('observed_physical_evidence',[])
                if 'diagnostic_candidates' in item['evidence_id']]}
        for r in rounds:
            s=r['feedback']['scalar'];screen=r['screening']['rows']
            round_rows.append({'method':variant,'round':r['round'],'system':r['chemical_system'],'seed':r['seed'],
                'actual_generated':r['generation']['metadata']['actual_generated_count'],
                'structurally_valid':sum(row.get('structural_validity') is True for row in screen),
                'system_adherence':sum(row.get('chemical_system_adherence') is True for row in screen),
                'prescreen_rejected':sum(not row.get('eligible') for row in screen),
                'selected':len(r['candidates']),'unused_slots':r['unused_evaluation_slots'],
                'mean_signed_hull_lower_bound':s['signed_hull_distance_ev_atom']['mean'],
                'high_k_count':s['constraints']['bulk_modulus']['pass'],
                'novel_count':s['constraints']['novel']['pass'],'unique_count':s['constraints']['unique']['pass'],
                'operational_new_hits':s['operational_hits'],'mean_dense_reward_per_allocated_slot':r['mean_reward']})
        for backend in ['chgnet','mattersim']:
            m=metrics[backend]
            comparison.append({'method':variant,'backend':backend,'operational_sunp_at16':m['operational_sunp'],
                'conservative_confirmed':m['conservative_confirmed'],'unresolved':m['unresolved_potential_hits'],
                'conservative_total':m['conservative_sunp'],'conservative_lower':m['conservative_count_bounds'][0],
                'conservative_upper':m['conservative_count_bounds'][1],'nAUC':m['operational_nAUC'],
                'attempts':m['attempted_slots'],'relaxation_successes':m['relaxation_successes'],'eos_valid':m['eos_valid']})
            curve_rows.extend({'method':variant,'backend':backend,**v} for v in m['discovery_curve'])
            all_rows=[row for r in rounds for row in r['candidates']] if backend=='chgnet' else [row for p in sorted((root/'final'/variant).glob('round-*.json')) for row in json.loads(p.read_text())]
            for row in all_rows:
                h=row['hull_sensitivity']['expanded_all'];reg=row.get('registry') or {};e=row.get('eos') or {}
                candidate_rows.append({'method':variant,'backend':backend,'round':row['round'],'slot':row['slot'],
                    'candidate_id':row['candidate_id'],'physical_candidate_id':row['physical_candidate_id'],
                    'formula':row['formula'],'system':row['chemical_system'],'original_cif':row['original_cif'],
                    'original_cif_sha256':row['original_cif_sha256'],'relaxed_cif':row['energy_record'].get('relaxed_cif'),
                    'relaxation_status':row['energy_record']['status'],
                    'signed_hull_distance_lower_bound_ev_atom':h.get('signed_reference_hull_distance_ev_atom'),
                    'competing_phases':json.dumps(h.get('decomposition'),sort_keys=True),
                    'reference_hull_version':h.get('reference_hull_version'),
                    'missing_reference_count':h.get('failed_or_missing_references'),
                    'bulk_modulus_gpa':e.get('bulk_modulus_gpa'),'eos_status':e.get('status'),
                    'novel':row['components']['novel'],'unique':row['components']['unique'],
                    'cluster_id':reg.get('cluster_id'),'first_seen':reg.get('first_seen'),
                    'operational_status':row['endpoints']['operational']['status'],
                    'operational_discovery_credit':reg.get('discovery_credit',{}).get('operational',False),
                    'conservative_status':row['endpoints']['conservative']['status'],
                    'dense_reward':row.get('reward',{}).get('reward'),
                    'novelty_collision_ids':json.dumps(row.get('novelty_collision_ids'))})
    preserved=json.loads((root/'preserved_hashes.json').read_text())
    changed=[name for name,expected in preserved.items() if not Path(name).is_file() or _hash(Path(name))!=expected]
    preservation={'checked_files':len(preserved),'changed':changed,'passed':not changed}
    save(root/'reports/preservation.json',preservation)
    save(root/'reports/analysis.json',analysis);save(root/'reports/costs.json',costs)
    save(root/'reports/comparison.json',comparison)
    csv_file(root/'reports/comparison.csv',comparison);csv_file(root/'reports/candidate_results.csv',candidate_rows)
    csv_file(root/'reports/discovery_curves.csv',curve_rows);csv_file(root/'reports/rounds.csv',round_rows)
    save(root/'summary.json',summary)
    if changed:raise ValueError('historical artifact changed: '+str(changed))
    print(json.dumps({'comparison':comparison,'costs':costs,'preservation':preservation},indent=2),flush=True)
    return summary


def partial_report(root):
    """Incomplete execution is a blocker report, never a fabricated final result."""
    from .runtime import aggregate
    root=Path(root)
    methods={}
    for variant in ['scalar','diagnostic']:
        rounds=[json.loads(p.read_text()) for p in sorted((root/'trajectories'/variant).glob('round-*.json'))]
        rows=[row for r in rounds for row in r['candidates']]
        methods[variant]={'completed_rounds':len(rounds),'selected_systems':[r['chemical_system'] for r in rounds],
            'reserved_generation_slots':16*len(rounds),'reserved_evaluation_slots':4*len(rounds),
            'observed_chgnet_only':aggregate(rows,16),
            'matterSim_metrics':None,'full_four_round_result_available':False}
    pending=[]
    for path in (root/'operations').glob('*/intent.json'):
        if not (path.parent/'result.json').exists():pending.append(json.loads(path.read_text()))
    requests=[json.loads(line) for line in (root/'api_requests.jsonl').read_text().splitlines()] if (root/'api_requests.jsonl').exists() else []
    report={'execution_status':'incomplete_not_a_four_round_comparison','methods':methods,
            'pending_operations':pending,'api_requests_completed':len(requests),
            'successful_gpt_decisions':sum(r['outcome']=='accepted' for r in requests),
            'input_tokens_recorded':sum(r.get('input_tokens') or 0 for r in requests),
            'output_tokens_recorded':sum(r.get('output_tokens') or 0 for r in requests),
            'recorded_estimated_api_cost_usd':sum(r.get('total_cost_usd') or 0 for r in requests),
            'unrecorded_or_ambiguous_request_cost_unknown':bool(pending),
            'actual_invoice_cost_usd':None,'gpu_compute_seconds':None,
            'independent_final_metrics_available':False}
    operations=[]
    for file in (root/'operations').glob('*/result.json'):
        key=json.loads((file.parent/'intent.json').read_text())['key']
        operations.append((key,json.loads(file.read_text())['value']))
    generations=[v for k,v in operations if k.startswith('generate:')]
    relaxations=[v for k,v in operations if k.startswith('relax:')]
    properties=[v for k,v in operations if k.startswith('eos:') and v is not None]
    spe=[v for k,v in operations if k.startswith('spe:')]
    costs={'unique_generated_rounds':len(generations),'actual_generated_structures':sum(v['metadata']['actual_generated_count'] for v in generations),
           'generation_wall_seconds':sum(v['wall_seconds'] for v in generations),'spe_calls':len(spe),
           'spe_wall_seconds':sum(v['wall_seconds'] for v in spe),
           'candidate_equilibrium_attempts':len(relaxations),'candidate_equilibrium_successes':sum(v['status']=='success' for v in relaxations),
           'equilibrium_cache_hits':sum(v['cache_hit'] for v in relaxations),
           'new_relaxation_wall_seconds':sum(v.get('wall_seconds',0) for v in relaxations if not v['cache_hit']),
           'eos_calculations':len(properties),'eos_valid':sum(v['status']=='success' for v in properties),
           'eos_wall_seconds':sum(v['runtime_seconds'] for v in properties),
           'eos_volume_optimizations':sum(len(v['sampled_volumes_ang3']) for v in properties),
           'new_reference_calculations':0,'matterSim_candidate_operations':sum(k.startswith('relax:mattersim:') for k,v in operations),
           'completed_api_records':len(requests),'accepted_gpt_decisions':sum(v['outcome']=='accepted' for v in requests),
           'input_tokens_recorded':report['input_tokens_recorded'],'output_tokens_recorded':report['output_tokens_recorded'],
           'known_usage_estimate_usd':report['recorded_estimated_api_cost_usd'],
           'total_api_cost_usd':None if pending else report['recorded_estimated_api_cost_usd'],
           'invoice_actual_usd':None,'gpu_compute_seconds':None}
    report['costs']=costs
    rows=[]
    for variant in ['scalar','diagnostic']:
        for path in sorted((root/'trajectories'/variant).glob('round-*.json')):
            record=json.loads(path.read_text())
            for row in record['candidates']:
                h=row['hull_sensitivity']['expanded_all'];reg=row['registry'] or {}
                rows.append({'method':variant,'round':row['round'],'slot':row['slot'],'candidate_id':row['candidate_id'],
                    'system':row['chemical_system'],'formula':row['formula'],
                    'signed_hull_distance_lower_bound_ev_atom':h.get('signed_reference_hull_distance_ev_atom'),
                    'bulk_modulus_gpa':(row.get('eos') or {}).get('bulk_modulus_gpa'),
                    'novel':row['components']['novel'],'unique':row['components']['unique'],
                    'operational_status':row['endpoints']['operational']['status'],
                    'operational_new_discovery':reg.get('discovery_credit',{}).get('operational',False),
                    'conservative_status':row['endpoints']['conservative']['status'],
                    'reward':row['reward']['reward'],'original_cif':row['original_cif']})
    csv_file(root/'reports/partial_candidate_results.csv',rows)
    save(root/'reports/costs.json',costs)
    save(root/'reports/incomplete_execution.json',report)
    print(json.dumps(report,indent=2),flush=True)
    return report
