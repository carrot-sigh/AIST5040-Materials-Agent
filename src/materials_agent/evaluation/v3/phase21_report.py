"""CPU-only Phase 2.1 reports and actual CHGNet feedback, without new physics."""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from .benchmark import _hash
from .diagnostic_feedback import build_feedback
from .local_hull import summarize_sunp
from .reference_cache import atomic_json


def write_records_csv(path, rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=keys);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def policy_review(root):
    proposed=json.loads(Path('configs/benchmark-v31-elements-proposed.json').read_text())
    evidence=json.loads(Path('results/exp002_20261127/environment_audit.json').read_text())
    mask=set(evidence['mattergen_selected_element_symbols'])
    review=deepcopy(proposed)
    review.update(version='elements-phase21-reviewed-proposal-1',status='proposed_pending_explicit_project_owner_approval',
        frozen=False,approval=None,changes_vs_current_provisional={'added_allowed':[],'removed_allowed':[],
        'added_forbidden':[],'removed_forbidden':[]},
        outcome_independent=True,source_policy_sha256=_hash('configs/benchmark-v31-elements-proposed.json'),
        original_proposal_status='original proposal document absent from repository; designated blacklist fidelity not independently verified',
        training_evidence=evidence['coverage_evidence'],
        element_evidence=[{'element':s,'mattergen_sampling_mask':s in mask,
            'chgnet_model_architecture_acceptance':'within reported Z<=94 architecture',
            'mattersim_reported_domain':'within first-89-element paper domain',
            'checkpoint_specific_training_frequency':None,'accuracy_verified_for_arbitrary_compositions':False}
            for s in proposed['allowed_elements']],
        unresolved=['architectural input acceptance is not verified checkpoint training coverage',
                    'exact proposal blacklist requires owner-provided original document',
                    'no per-element checkpoint-specific frequency or accuracy table',
                    'owner approval required before freeze'],
        evidence_artifact_sha256=_hash('results/exp002_20261127/environment_audit.json'))
    atomic_json(root/'elemental_policy_review.json',review)
    atomic_json('configs/benchmark-phase21-elements-reviewed-proposal.json',review)
    return review


def build_reports(root, original):
    from ..reference_loader import load_reference
    destination=root/'reports'
    destination.mkdir(exist_ok=False)
    preserved=json.loads((root/'preserved_artifact_hashes.json').read_text())
    changed=[p for p,v in preserved.items() if not Path(p).is_file() or _hash(p)!=v]
    if changed: raise ValueError(f'historical artifacts changed: {changed}')
    atomic_json(destination/'preservation_verification.json',{'verified_files':len(preserved),'changed':changed})
    review=policy_review(root)
    plan=json.loads((root/'reference_plan.json').read_text())
    audits=json.loads((root/'reference_failure_audit.json').read_text())
    excluded=json.loads((root/'excluded_reference_audit.json').read_text())
    new_refs={b:json.loads((root/f'exp002r/{b}_references.json').read_text()) for b in ['chgnet','mattersim']}
    for audit in audits:
        ledger=next(r for r in new_refs[audit['backend']]['attempt_ledger'] if r['reference_id']==audit['reference_id'])
        retry=ledger['attempts'][-1]
        audit['retry_record']=retry
        audit['retry_status']=retry['status']
        audit['retry_optimization']=retry.get('relaxation_result')
        audit['retry_cache_key']=retry['cache_key']
        audit['original_record_preserved']=True
    atomic_json(destination/'reference_failure_audit_completed.json',audits)
    write_records_csv(destination/'reference_failure_audit.csv',audits)
    for audit in excluded:
        audit['new_model_results']={b:next((r for r in new_refs[b]['records'] if r['source_id']==audit['reference_id']),None)
                                    for b in ['chgnet','mattersim']}
    atomic_json(destination/'excluded_reference_audit_completed.json',excluded)
    write_records_csv(destination/'excluded_reference_audit.csv',excluded)
    oldsummary=json.loads((original/'evaluation_validated/summary.json').read_text())
    newsummaries={'exp002r':json.loads((root/'exp002r/evaluation_updated/summary.json').read_text()),
                 'exp003':json.loads((root/'exp003/evaluation_validated/summary.json').read_text())}
    comparison=[];rows_by_experiment={}
    for experiment,summary in [('exp002',oldsummary),*newsummaries.items()]:
        basedir=original if experiment=='exp002' else root/experiment
        evaldir=basedir/('evaluation_updated' if experiment=='exp002r' else 'evaluation_validated')
        if experiment=='exp002r': gen=oldsummary
        else: gen=summary
        for backend in ['chgnet','mattersim']:
            rows=json.loads((evaldir/f'{backend}_candidate_results.json').read_text())
            reference_report=json.loads((basedir/f'{backend}_references.json').read_text())
            if experiment!='exp002': rows_by_experiment[(experiment,backend)]=rows
            model=summary['models'][backend]
            comparison.append({'experiment':experiment,'backend':backend,
                'generated_count':gen['actual_generated_count'],'prescreen_counts':gen['prescreen_counts'],
                'selected_candidates':len(rows),
                'successful_references':reference_report['successful'],'failed_references':reference_report['failed'],
                'reference_count':len(reference_report['records']),
                'reference_new_calculations':reference_report.get('new_calculations'),
                'reference_cache_hits':reference_report.get('cache_hits'),
                'reference_wall_seconds':reference_report.get('wall_seconds'),
                'successful_candidate_relaxations':sum(r['energy_record']['status']=='success' for r in rows),
                'valid_eos_count':sum((r['eos'] or {}).get('status')=='success' for r in rows),
                'bulk_moduli_gpa':[(r['eos'] or {}).get('bulk_modulus_gpa') for r in rows],
                'signed_hull_distances_ev_atom':[r['hull_sensitivity']['expanded_all'].get('signed_reference_hull_distance_ev_atom') for r in rows],
                'near_hull_pass_count':sum(r['components']['near_hull_local'] is True for r in rows),
                'near_hull_fail_count':sum(r['components']['near_hull_local'] is False for r in rows),
                'near_hull_unavailable_count':sum(r['components']['near_hull_local'] is None for r in rows),
                'novel_count':sum(r['components']['novel'] is True for r in rows),
                'unique_count':sum(r['components']['unique'] is True for r in rows),
                **summarize_sunp(rows),'gpu_compute_seconds':None})
    write_records_csv(destination/'cross_system_comparison.csv',comparison)
    atomic_json(destination/'cross_system_comparison.json',comparison)
    all_candidates=[{'experiment':exp,**row} for (exp,b),rows in rows_by_experiment.items() for row in rows]
    atomic_json(destination/'all_candidate_records.json',all_candidates)
    reference=load_reference(Path('results/mattersim_assets/reference_TRI2024correction.gz'))
    feedback_paths={}
    try:
        for experiment in ['exp002r','exp003']:
            rows=rows_by_experiment[(experiment,'chgnet')]
            config=json.loads((root/experiment/'run_config.json').read_text())
            matcher=StructureMatcher(**config['matcher'])
            collisions={}
            for row in rows:
                if row['energy_record']['status']!='success':
                    collisions[row['candidate_id']]=None;continue
                crystal=Structure.from_file(row['energy_record']['relaxed_cif'])
                system='-'.join(sorted(e.symbol for e in crystal.composition.elements))
                matches=sorted(str(e.entry_id) for e in reference.entries_by_chemsys.get(system,[])
                    if e.composition.reduced_formula==crystal.composition.reduced_formula and matcher.fit(crystal,e.structure))
                if (not matches)!=row['components']['novel']:
                    raise ValueError('novelty replay inconsistent')
                collisions[row['candidate_id']]=matches
            scalar,diagnostic=build_feedback(rows,novelty_collisions=collisions)
            folder=destination/experiment
            atomic_json(folder/'scalar_feedback.json',scalar)
            atomic_json(folder/'diagnostic_feedback.json',diagnostic)
            feedback_paths[experiment]={'scalar':str(folder/'scalar_feedback.json'),
                                        'diagnostic':str(folder/'diagnostic_feedback.json')}
    finally: reference.impl.cleanup()
    costs={};large_calls=set();retry_calls=set()
    for experiment in ['exp002r','exp003']:
        costs[experiment]={}
        for backend in ['chgnet','mattersim']:
            ref=json.loads((root/f'{experiment}/{backend}_references.json').read_text())
            costs[experiment][backend]={k:v for k,v in ref.items() if k not in ['records','attempt_ledger','model_identity']}
            for row in ref['attempt_ledger']:
                for attempt in row['attempts']:
                    if attempt['num_atoms']>64: large_calls.add(attempt['cache_key'])
                    if attempt['calculation_identity']['relaxation']['max_ionic_steps']==900:
                        retry_calls.add(attempt['cache_key'])
    if len(large_calls)>40: raise AssertionError('global large-reference budget exceeded')
    summary={'phase':'2.1','provisional':True,'benchmark_frozen':False,'element_policy_approved':False,
        'original_reference_retry_count':len(audits),
        'original_reference_retry_successes':sum(r['retry_status']=='success' for r in audits),
        'original_reference_retry_failures':sum(r['retry_status']!='success' for r in audits),
        'unique_large_model_specific_cache_records':len(large_calls),'large_budget':40,
        'unique_retry_cache_records_across_systems':len(retry_calls),
        'comparison':comparison,'reference_costs':costs,'feedback_paths':feedback_paths,
        'exp003_evaluation_summary':newsummaries['exp003'],
        'exp002r_evaluation_summary':newsummaries['exp002r'],
        'historical_files_verified':len(preserved),'gpu_compute_seconds':None,
        'reference_policy':plan['large_priority'],
        'limitations':['two high-DFT carbon structures remain uncomputed under the shared budget',
            'unsuccessful reference calculations remain explicit unknowns',
            'local corpus is approximate, not proof of complete thermodynamic reference coverage',
            'checkpoint-specific quantitative training coverage and proposal blacklist approval unresolved',
            'small pilots do not establish search efficiency or cross-system generalization statistically']}
    atomic_json(destination/'experiment_summary.json',summary)
    print(json.dumps({k:summary[k] for k in ['original_reference_retry_count','original_reference_retry_successes',
          'original_reference_retry_failures','unique_large_model_specific_cache_records']},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--original',type=Path,default=Path('results/exp002_20261127'))
    args=parser.parse_args()
    build_reports(args.output_dir,args.original)


if __name__=='__main__': main()
