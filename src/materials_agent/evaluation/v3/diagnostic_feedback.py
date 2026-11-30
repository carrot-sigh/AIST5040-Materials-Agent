"""Deterministic CHGNet-only feedback exports; never reads independent MatterSim labels."""
import math
from statistics import mean, median

from .local_hull import classify_sunp


def statistics(values):
    valid=[float(x) for x in values if x is not None and math.isfinite(x)]
    return {'valid_samples':len(valid),'missing_samples':len(values)-len(valid),
            'minimum':min(valid) if valid else None,'maximum':max(valid) if valid else None,
            'mean':mean(valid) if valid else None,'median':median(valid) if valid else None}


def build_feedback(rows, *, novelty_collisions=None):
    """Same trusted physical records produce scalar and diagnostic representations.

    Callers must pass only the CHGNet artifact; model identity is checked in
    addition to the row label. No unrecognized record fields are copied through.
    Missing information stays null, and a failed calculation is not instability.
    """
    ordered=sorted(rows,key=lambda r:(r['attempt'],r['candidate_id']))
    if len({r['candidate_id'] for r in ordered})!=len(ordered):
        raise ValueError('duplicate feedback candidate IDs')
    for row in ordered:
        if row['backend']!='chgnet' or row['energy_record']['calculation_identity']['model']['backend']!='chgnet':
            raise ValueError('feedback accepts CHGNet physical records only')
        if classify_sunp(row['components'])['status']!=row['status']:
            raise ValueError('inconsistent conjunction classification')
    components=['element','near_hull_local','unique','novel','bulk_modulus']
    scalar={'schema_version':'chgnet-feedback-1','source_backend':'chgnet','provisional':True,
        'attempted_candidates':len(ordered),
        'relaxation_successes':sum(r['energy_record']['status']=='success' for r in ordered),
        'relaxation_failures':sum(r['energy_record']['status']!='success' for r in ordered),
        'confirmed_hits':sum(r['status']=='hit' for r in ordered),
        'confirmed_non_hits':sum(r['status']=='non_hit' for r in ordered),
        'unresolved_potential_hits':sum(r['status']=='unresolved' for r in ordered),
        'constraints':{}}
    for key in components:
        count={name:sum(r['components'][key] is val for r in ordered)
               for name,val in [('pass',True),('fail',False),('missing',None)]}
        count['valid_samples']=count['pass']+count['fail']
        count['pass_rate']=count['pass']/count['valid_samples'] if count['valid_samples'] else None
        scalar['constraints'][key]=count
    hulls=[r['hull_sensitivity']['expanded_all'] for r in ordered]
    scalar['signed_hull_distance_ev_atom']=statistics([h.get('signed_reference_hull_distance_ev_atom') if h.get('valid') else None for h in hulls])
    scalar['bulk_modulus_gpa']=statistics([(r.get('eos') or {}).get('bulk_modulus_gpa')
        if (r.get('eos') or {}).get('status')=='success' else None for r in ordered])
    scalar['coverage_uncertain_candidates']=sum(h.get('approximate',True) or bool(h.get('failed_or_missing_references')) for h in hulls)
    diagnostic={'scalar':scalar,'candidates':[]}
    collisions=novelty_collisions or {}
    for r,h in zip(ordered,hulls):
        e=r['energy_record'];eos=r.get('eos') or {}
        failures=[]
        if e['status']!='success': failures.append('candidate_relaxation_failed_or_unconverged')
        if r['components']['near_hull_local'] is False: failures.append('near_hull_lower_bound_rejection')
        if r['components']['near_hull_local'] is None: failures.append('stability_unavailable_or_reference_incomplete')
        if r['components']['novel'] is False: failures.append('reference_novelty_collision')
        if eos.get('status')!='success': failures.append('bulk_modulus_unavailable')
        elif r['components']['bulk_modulus'] is False: failures.append('bulk_modulus_below_or_equal_threshold')
        diagnostic['candidates'].append({'candidate_id':r['candidate_id'],'attempt':r['attempt'],
            'formula':r['formula'],'composition':e['composition'],'relaxation_status':e['status'],
            'signed_hull_distance_ev_atom':h.get('signed_reference_hull_distance_ev_atom'),
            'competing_phases':h.get('decomposition'),'bulk_modulus_gpa':eos.get('bulk_modulus_gpa'),
            'eos_status':eos.get('status'),'eos_fit_rmse_ev_atom':eos.get('fit_rmse_ev_atom'),
            'novelty_collision_ids':collisions.get(r['candidate_id']),
            'components':dict(r['components']),'classification':r['status'],
            'failure_modes':failures,'calculation_error':e.get('error'),'eos_error':eos.get('error'),
            'coverage':h.get('coverage',{}),'failed_or_missing_reference_count':h.get('failed_or_missing_references'),
            'reference_hull_version':h.get('reference_hull_version'),
            'stability_interpretation':r.get('stability_interpretation'),
            'explanation_scope':'recorded constraints and decomposition only; no inferred microscopic mechanism'})
    return scalar,diagnostic
