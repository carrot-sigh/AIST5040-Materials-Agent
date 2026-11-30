"""Versioned auxiliary reward and dual S.U.N.P. endpoints, independent of policy."""
from dataclasses import asdict, dataclass
import math

from .local_hull import classify_sunp
from .diagnostic_feedback import statistics

@dataclass(frozen=True)
class RewardConfig:
    version: str='dense-proximity-1'
    stability_scale_ev_atom: float=.1
    bulk_modulus_scale_gpa: float=200.
    stability_weight: float=.4
    bulk_modulus_weight: float=.3
    novelty_weight: float=.15
    uniqueness_weight: float=.15

    def __post_init__(self):
        vals=[self.stability_weight,self.bulk_modulus_weight,self.novelty_weight,self.uniqueness_weight]
        if any(not math.isfinite(x) or x<0 for x in vals) or not math.isclose(sum(vals),1):raise ValueError('weights must be nonnegative and sum to one')
        if not math.isfinite(self.stability_scale_ev_atom) or self.stability_scale_ev_atom<=0 or not math.isfinite(self.bulk_modulus_scale_gpa) or self.bulk_modulus_scale_gpa<=0:raise ValueError('positive finite scales required')


def dual_endpoints(row,threshold=.1):
    hull=row['hull_sensitivity']['expanded_all']
    distance=hull.get('signed_reference_hull_distance_ev_atom')
    valid=hull.get('valid') and isinstance(distance,(int,float)) and math.isfinite(distance)
    operational=dict(row['components'])
    operational['near_hull_local']=distance<threshold if valid else None
    conservative=dict(row['components'])
    # Existing lower-bound logic is unchanged, with explicit absent-subsystem evidence.
    if conservative.get('near_hull_local') is True and hull.get('coverage',{}).get('missing_subsystems'):
        conservative['near_hull_local']=None
    return {'operational':{**classify_sunp(operational),'components':operational,
        'scope':'predeclared frozen successful approximate local reference hull; not complete-reference thermodynamic stability'},
        'conservative':{**classify_sunp(conservative),'components':conservative}}


def candidate_reward(row,config=None):
    config=config or RewardConfig()
    if row['backend']!='chgnet' or row['energy_record']['calculation_identity']['model']['backend']!='chgnet':raise ValueError('search reward requires CHGNet-only input')
    hull=row['hull_sensitivity']['expanded_all'];eos=row.get('eos') or {}
    h=hull.get('signed_reference_hull_distance_ev_atom');k=eos.get('bulk_modulus_gpa')
    valid_relax=row['energy_record']['status']=='success'
    valid_h=valid_relax and hull.get('valid') and isinstance(h,(float,int)) and math.isfinite(h)
    valid_k=valid_relax and eos.get('status')=='success' and isinstance(k,(float,int)) and math.isfinite(k) and k>0
    uncertain=bool(hull.get('failed_or_missing_references')) or bool(hull.get('coverage',{}).get('missing_subsystems'))
    values={'stability':math.exp(-max(h,0)/config.stability_scale_ev_atom) if valid_h else None,
        'bulk_modulus':min(k/config.bulk_modulus_scale_gpa,1.) if valid_k else None,
        'novelty':float(row['components']['novel']) if valid_relax and row['components'].get('novel') is not None else None,
        'uniqueness':float(row['components']['unique']) if valid_relax and row['components'].get('unique') is not None else None}
    weights={'stability':config.stability_weight,'bulk_modulus':config.bulk_modulus_weight,
             'novelty':config.novelty_weight,'uniqueness':config.uniqueness_weight}
    eligible=valid_relax and row['components'].get('element') is True
    contributions={name:weights[name]*(value if value is not None else 0) if eligible else 0. for name,value in values.items()}
    return {'candidate_id':row['candidate_id'],'eligible':eligible,'values':values,'weighted_contributions':contributions,
        'reward':sum(contributions.values()),'missing_components':[name for name,v in values.items() if v is None],
        'stability_distance_semantics':'lower_bound' if uncertain else 'resolved_frozen_local_hull',
        'reward_semantics':'optimistic_proxy_upper_bound_due_to_hull_lower_bound' if valid_h and uncertain else 'auxiliary_proxy_not_primary_metric',
        'failure_policy':'failed/invalid/element-rejected: zero total; missing component: zero contribution without renormalizing',
        'config':asdict(config)}


def reward_summary(rows,config=None):
    records=[candidate_reward(r,config) for r in rows]
    return {'schema_version':'dense-reward-summary-1','config':asdict(config or RewardConfig()),
        'reward_statistics':statistics([r['reward'] for r in records]),
        'valid_candidate_count':sum(r['eligible'] for r in records),
        'component_statistics':{name:statistics([r['values'][name] for r in records]) for name in ['stability','bulk_modulus','novelty','uniqueness']},
        'lower_bound_sample_count':sum(r['stability_distance_semantics']=='lower_bound' for r in records),
        'missing_component_count':sum(len(r['missing_components']) for r in records)},records
