"""Unified four-round runner: independent policy state, shared computation, oracle seal gate."""
from copy import deepcopy
from pathlib import Path
import json
from time import time
from pymatgen.core import Structure
from materials_agent.evaluation.v3.diagnostic_feedback import build_feedback, statistics
from materials_agent.evaluation.v3.search_reward import candidate_reward, dual_endpoints
from materials_agent.evaluation.v3.local_hull import classify_sunp
from .grounded_planner import evidence_catalog
from .journal import save, digest
from .registry import StructuralRegistry


def aggregate(rows, slots=16):
    """Fixed-slot curves; missing/unused slots produce no fabricated discovery.

    nAUC = sum cumulative unique hits / (K*(K+1)/2), the maximum K-slot
    discovery area if every slot discovers a new hit. Null outcomes stay null.
    """
    op = cons = 0; curve = []; potential = set(); confirmed = set()
    by_slot = {r['slot']:r for r in rows}
    for slot in range(1, slots+1):
        row = by_slot.get(slot)
        if row:
            reg = row.get('registry') or {}; credits = reg.get('discovery_credit', {})
            op += int(credits.get('operational', False)); cons += int(credits.get('conservative', False))
            cluster = reg.get('cluster_id')
            if reg.get('first_unresolved_potential'): potential.add(cluster)
            if credits.get('conservative'): confirmed.add(cluster)
        curve.append({'slot':slot,'operational_hits':op,'conservative_confirmed':cons,
                      'unresolved_clusters':len(potential-confirmed), 'candidate_present':row is not None})
    unknown = len(potential-confirmed)
    return {'operational_sunp':op, 'conservative_confirmed':cons, 'unresolved_potential_hits':unknown,
            'conservative_sunp':None if unknown else cons, 'conservative_count_bounds':[cons,cons+unknown],
            'conservative_non_hit_candidates':sum(r['endpoints']['conservative']['status']=='non_hit' for r in rows),
            'operational_nAUC':sum(p['operational_hits'] for p in curve)/(slots*(slots+1)/2),
            'discovery_curve':curve,'allocated_slots':slots,'attempted_slots':len(rows),'unused_slots':slots-len(rows),
            'relaxation_successes':sum(r['energy_record']['status']=='success' for r in rows),
            'eos_valid':sum((r.get('eos') or {}).get('status')=='success' for r in rows),
            'component_counts':{k:{'pass':sum(r['endpoints']['operational']['components'][k] is True for r in rows),
                                  'fail':sum(r['endpoints']['operational']['components'][k] is False for r in rows),
                                  'missing':sum(r['endpoints']['operational']['components'][k] is None for r in rows)}
                                for k in ['element','near_hull_local','unique','novel','bulk_modulus']}}


class ExperimentRunner:
    def __init__(self, root, config, pool, planner, pipeline, journal):
        self.root=Path(root);self.config=config;self.pool=pool;self.planner=planner;self.pipeline=pipeline;self.journal=journal
        self.variants=config.get('variants',['scalar','diagnostic']);self.rounds=config['rounds']
        self.generation_slots=config['generation_per_round'];self.evaluation_slots=config['evaluation_per_round']
        if self.rounds>4 or config['generation_per_round'] not in (8,16) or config['evaluation_per_round'] not in (2,4):
            raise ValueError('bounded EXP-006 configuration required')
        expected={'schema_version':1,'config':config,'pool_sha256':digest(pool)}
        path=self.root/'run_identity.json'
        if path.exists():
            if json.loads(path.read_text())!=expected:raise ValueError('experiment configuration changed on resume')
        else:save(path,expected)

    def load_rounds(self, variant):
        return [json.loads(p.read_text()) for p in sorted((self.root/'trajectories'/variant).glob('round-*.json'))]

    def payload(self, variant, rounds):
        feedback=[deepcopy(r['feedback']['scalar']) for r in rounds]
        if variant=='diagnostic':
            feedback=[{'scalar':deepcopy(r['feedback']['scalar']),
                       'diagnostic_candidates':deepcopy(r['feedback']['diagnostic_candidates'])} for r in rounds]
        else:feedback=[{'scalar':s} for s in feedback]
        result={'source_backend':'chgnet','objective':'Provisional element-compliant high-K novel unique near-hull discovery.',
                'allowed_action_pool':self.pool['executable_systems'],
                'remaining_generation_budget':getattr(self,'generation_slots',16)*(self.rounds-len(rounds)),
                'remaining_evaluation_budget':getattr(self,'evaluation_slots',4)*(self.rounds-len(rounds)),
                'previous_selected_chemical_systems':[r['chemical_system'] for r in rounds],
                'round_summaries':[{'chemical_system':r['chemical_system'],'mean_reward':r['mean_reward']} for r in rounds],
                'feedback_history':feedback, 'feedback_variant':variant if rounds else 'shared_no_feedback',
                'next_generation_seed':self.config['seed']+len(rounds),
                'action_reference_coverage':[{'chemical_system':a['chemical_system'],
                    'successful_reference_count':a['backends']['chgnet']['successful'],
                    'failed_reference_count':a['backends']['chgnet']['failed'],
                    'full_reference_count':a['full_reference_count'],
                    'missing_subsystems':a['coverage']['missing_subsystems'],'approximate':True}
                    for a in self.pool['actions'] if a['executable']]}
        result['evidence_catalog']=evidence_catalog(result)
        return result

    def annotate(self, rows, variant, round_number, backend):
        registry=StructuralRegistry(self.root/'registries'/f'{variant}_{backend}.json',self.config['physical']['matcher'],backend)
        results=[]
        for local,row in enumerate(rows,1):
            row=deepcopy(row);row['round']=round_number;row['slot']=(round_number-1)*self.evaluation_slots+local;row['attempt']=row['slot']
            row['physical_candidate_id']=row['candidate_id']
            row['candidate_id']=f'{variant}:r{round_number}:{row["candidate_id"]}'
            before=dual_endpoints(row);reg=None
            if row['energy_record']['status']=='success':
                structure=Structure.from_file(row['energy_record']['relaxed_cif'])
                qualifying={k: (True if v['status']=='hit' else False if v['status']=='non_hit' else None) for k,v in before.items()}
                reg=registry.register(row['candidate_id'],structure,qualifying=qualifying)
                row['components']['unique']=reg['structurally_first'] or any(reg['discovery_credit'].values())
            row['registry']=reg;row.update(classify_sunp(row['components']));row['endpoints']=dual_endpoints(row)
            if backend=='chgnet':
                reward=candidate_reward(row)
                reward['base_reward']=reward['reward']
                # Same cluster may receive its first qualifying discovery after an earlier non-hit.
                credited=reg is None or reg['structurally_first'] or any(reg['discovery_credit'].values())
                if not credited:reward['reward']=0.
                reward['duplicate_suppressed']=not credited
                row['reward']=reward
            results.append(row)
        return results

    def search(self):
        for variant in self.variants:
            rounds=self.load_rounds(variant)
            if (self.root/'seals'/f'{variant}.json').exists():
                self.verify_seal(variant);continue
            for number in range(len(rounds)+1,self.rounds+1):
                payload=self.payload(variant,rounds)
                decision_key='initial_shared' if number==1 else f'{variant}_{number}'
                decision_path=self.root/'decisions'/f'{decision_key}.json'
                if decision_path.exists():
                    saved=json.loads(decision_path.read_text())
                    if saved['payload_sha256']!=digest(payload):raise ValueError('decision payload changed')
                    decision=saved['decision']
                else:
                    save(self.root/'inputs'/f'{decision_key}.json',payload)
                    def choose():
                        self.planner.log_key=decision_key
                        decision=self.planner.select_system(payload)
                        if decision['selected_chemical_system'] not in self.pool['executable_systems']:raise ValueError('invalid policy action')
                        save(decision_path,{'payload_sha256':digest(payload),'decision':decision})
                        return decision
                    decision=self.journal.run('decision:'+decision_key,payload,choose)
                system=decision['selected_chemical_system'];seed=self.config['seed']+number-1
                # Reservation is idempotent and precedes generation/evaluation. Invalid generated
                # candidates and failed calculations never cause replacement slots or generation.
                reservation={'round':number,'generation_slots':self.generation_slots,'evaluation_slots':self.evaluation_slots,'seed':seed,'system':system}
                save(self.root/'reservations'/variant/f'round-{number}.json',reservation)
                generation=self.pipeline.generate(system,seed)
                screening=self.pipeline.screen(generation,system)
                raw=self.pipeline.evaluate(generation,system,screening,'chgnet')
                rows=self.annotate(raw,variant,number,'chgnet')
                scalar,diag=build_feedback(rows,novelty_collisions={r['candidate_id']:r.get('novelty_collision_ids') for r in rows})
                scalar['operational_hits']=sum((r.get('registry') or {}).get('discovery_credit',{}).get('operational',False) for r in rows)
                scalar['auxiliary_reward']=statistics([r['reward']['reward'] for r in rows])
                scalar['allocated_slots']=self.evaluation_slots;scalar['unused_slots']=self.evaluation_slots-len(rows)
                mean_reward=sum(r['reward']['reward'] for r in rows)/self.evaluation_slots
                record={'round':number,'chemical_system':system,'seed':seed,'decision':decision,
                        'generation':generation,'screening':screening,'candidates':rows,
                        'feedback':{'scalar':scalar,'diagnostic_candidates':diag['candidates']},'mean_reward':mean_reward,
                        'logical_budget':reservation,'unused_evaluation_slots':self.evaluation_slots-len(rows)}
                save(self.root/'trajectories'/variant/f'round-{number}.json',record)
                rounds.append(record)
                print('SEARCH',variant,number,system,'reward',mean_reward,'hits',scalar['operational_hits'],flush=True)
            files={str(p.relative_to(self.root)):digest(json.loads(p.read_text()))
                   for p in (self.root/'trajectories'/variant).glob('round-*.json')}
            for p in (self.root/'decisions').glob('*.json'):
                if p.stem=='initial_shared' or p.stem.startswith(variant+'_'):files[str(p.relative_to(self.root))]=digest(json.loads(p.read_text()))
            save(self.root/'seals'/f'{variant}.json',{'files':files,'sealed_unix':time(),
                'trajectory_sha256':digest(files),'generation_slots':self.generation_slots*self.rounds,'evaluation_slots':self.evaluation_slots*self.rounds})

    def verify_seal(self,variant):
        seal=json.loads((self.root/'seals'/f'{variant}.json').read_text())
        for filename,fingerprint in seal['files'].items():
            if digest(json.loads((self.root/filename).read_text()))!=fingerprint:raise ValueError('sealed search artifact changed')
        if digest(seal['files'])!=seal['trajectory_sha256']:raise ValueError('seal damaged')
        return seal

    def final_evaluate(self):
        # All search decisions and BOTH complete trajectories must predate any MatterSim invocation.
        for variant in self.variants:
            if len(self.load_rounds(variant))!=self.rounds:raise ValueError('both trajectories must be complete before MatterSim')
            self.verify_seal(variant)
        summary={}
        for variant in self.variants:
            rounds=self.load_rounds(variant);final=[]
            for record in rounds:
                output=self.root/'final'/variant/f'round-{record["round"]}.json'
                if output.exists():rows=json.loads(output.read_text())
                else:
                    raw=self.pipeline.evaluate(record['generation'],record['chemical_system'],record['screening'],'mattersim')
                    rows=self.annotate(raw,variant,record['round'],'mattersim');save(output,rows)
                final.extend(rows)
            chg=[r for record in rounds for r in record['candidates']]
            chg_metrics=aggregate(chg,self.evaluation_slots*self.rounds);ms_metrics=aggregate(final,self.evaluation_slots*self.rounds)
            first_chg=[r for r in chg if (r.get('registry') or {}).get('discovery_credit',{}).get('operational')]
            ms_by_slot={r['slot']:r for r in final}
            transferred=sum(ms_by_slot[r['slot']]['endpoints']['operational']['status']=='hit' for r in first_chg)
            summary[variant]={'chgnet':chg_metrics,'mattersim':ms_metrics,
                'cross_oracle_transfer_rate':transferred/len(first_chg) if first_chg else None,
                'cross_oracle_transfer_numerator':transferred,'cross_oracle_transfer_denominator':len(first_chg),
                'chemical_system_allocation':{s:sum(r['chemical_system']==s for r in rounds) for s in self.pool['executable_systems']},
                'dense_reward_trajectory':[r['mean_reward'] for r in rounds],
                'logical_generation_slots':self.generation_slots*self.rounds,'logical_evaluation_slots':self.evaluation_slots*self.rounds,
                'actual_generated_structures':sum(r['generation']['metadata']['actual_generated_count'] for r in rounds)}
        save(self.root/'summary.json',{'provisional':True,'elemental_policy_approved':False,'methods':summary,
             'reference_new_calculations':0,'gpu_compute_seconds':None,'actual_api_invoice_usd':None,
             'nAUC_definition':'sum cumulative unique operational discoveries / (K*(K+1)/2)',
             'interpretation':'Development pilot; approximate operational hits are not complete-reference thermodynamic discoveries.'})
        return summary
