"""Bounded non-LLM 2x(8->2) smoke tests through the shared runner."""
import argparse
from dataclasses import asdict
import json, math, os, subprocess, sys
from pathlib import Path
from time import perf_counter
from materials_agent.tools.mattergen_conditioned import ConditionedGenerationConfig, generate_conditioned, parse_outputs
from materials_agent.evaluation.v3.benchmark import _hash
from materials_agent.evaluation.v3.discovery_pilot import select_by_spe
from .journal import Journal, save, digest
from .physics import PhysicalPipeline
from .runtime import ExperimentRunner
from .baseline_policies import RandomSystem, LinUCB, MatterGenDirect

DIRECT_SHA256='67f7f5e28695776ed285a293b30160f8b546063cbac4a763a36f6ca3f6242db6'


def generate_direct(out,checkpoint,seed,budget,target=250.,runner=None):
    checkpoint=Path(checkpoint).resolve();out=Path(out).resolve()
    if _hash(checkpoint/'checkpoints/last.ckpt')!=DIRECT_SHA256:
        raise ValueError('ml_bulk_modulus weights unavailable or hash mismatch; no automatic download')
    out.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'-m','mattergen.scripts.generate',str(out/'raw'),f'--model_path={checkpoint}',
             f'--batch_size={budget}','--num_batches=1','--record_trajectories=False',f'--seed={seed}',
             '--properties_to_condition_on='+json.dumps({'ml_bulk_modulus':target}), '--diffusion_guidance_factor=2.0']
    metadata={'checkpoint':'ml_bulk_modulus','checkpoint_sha256':DIRECT_SHA256,'config_sha256':_hash(checkpoint/'config.yaml'),
              'seed':seed,'requested_generation_slots':budget,'target_bulk_modulus_gpa':target,'conditioned_on_chemistry':False,
              'actual_generated_count':None,'status':'started','command':command,'gpu_compute_seconds':None}
    save(out/'generation_metadata.json',metadata);start=perf_counter()
    try:
        env=os.environ.copy();env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
        with (out/'generation.log').open('w') as log:
            (runner or subprocess.run)(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        rows=parse_outputs(out/'raw/generated_crystals_cif.zip',out/'candidate_pool',budget,candidate_prefix=f'direct_{seed}')
        save(out/'candidate_manifest.json',rows);metadata.update(status='success',actual_generated_count=len(rows))
    except Exception as exc:
        metadata.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        metadata['wall_seconds']=perf_counter()-start;save(out/'generation_metadata.json',metadata)
    return rows


class BaselinePipeline(PhysicalPipeline):
    """Only generation/slot adapters; inherited CHGNet/MatterSim physics unchanged."""
    def __init__(self,*args,generation_slots=8,evaluation_slots=2,direct=False,**kwargs):
        super().__init__(*args,**kwargs);self.generation_slots=generation_slots;self.evaluation_slots=evaluation_slots;self.direct=direct
    def generate(self,system,seed):
        spec={'system':None if self.direct else system,'seed':seed,'slots':self.generation_slots,'direct':self.direct,'config':self.config,'pool':digest(self.pool)}
        key=digest(spec);out=self.root/'physical'/key
        def work():
            start=perf_counter()
            if self.direct:generate_direct(out/'generation',self.paths['direct'],seed,self.generation_slots)
            else:
                config=ConditionedGenerationConfig(chemical_system=system,generation_budget=self.generation_slots,
                    batch_size=self.generation_slots,seed=seed,candidate_prefix=f'p32_{system.replace("-","")}_{seed}')
                generate_conditioned(out/'generation',self.paths['mattergen'],config)
            return {'key':key,'directory':str(out),'metadata':json.loads((out/'generation/generation_metadata.json').read_text()),'wall_seconds':perf_counter()-start}
        return self.journal.run('generate:'+key,spec,work)
    def screen(self,generation,system):
        out=Path(generation['directory']);completed=out/'bounded_screening.json'
        if completed.exists():return json.loads(completed.read_text())
        if not self.direct:
            result=super().screen(generation,system)
            result={**result,'selected':result['selected'][:self.evaluation_slots]}
        else:
            # Same checks and SPE evaluator for each supported exact chemical system.
            # No chemistry-conditioned regeneration; every raw sample remains charged.
            groups=[];group_generations={}
            for action in self.pool['executable_systems']:
                folder=out/'system_routes'/action;folder.mkdir(parents=True,exist_ok=True)
                link=folder/'generation'
                if not link.exists():link.symlink_to((out/'generation').resolve(),target_is_directory=True)
                g={**generation,'directory':str(folder),'key':generation['key']+':'+action};group_generations[action]=g
                groups.append(super().screen(g,action))
            rows=[]
            for original in groups[0]['rows']:
                matches=[row for group in groups for row in group['rows'] if row['candidate_id']==original['candidate_id'] and row['chemical_system_adherence']]
                row=matches[0] if matches else {**original,'eligible':False,'outside_supported_chemical_space':True}
                rows.append(row)
            selected=select_by_spe(rows,self.evaluation_slots)
            result={'rows':rows,'selected':selected,'system_routes':group_generations,
                    'outside_supported_chemical_space_count':sum(r.get('outside_supported_chemical_space',False) for r in rows)}
        save(out/'bounded_selected_candidates.json',result['selected'])
        result['selection_sha256']=_hash(out/'bounded_selected_candidates.json');save(completed,result);return result
    def evaluate(self,generation,system,screening,backend):
        if not self.direct:return super().evaluate(generation,system,screening,backend)
        rows=[]
        for selected in screening['selected']:
            action=selected['chemical_system']
            rows.extend(super().evaluate(screening['system_routes'][action],action,{'selected':[selected]},backend))
        return rows


def export(root,summary):
    from collections import Counter
    import csv
    operations=[]
    for p in (root/'operations').glob('*/result.json'):
        operations.append((json.loads((p.parent/'intent.json').read_text())['key'],json.loads(p.read_text())['value']))
    kinds=Counter(k.split(':')[0] for k,v in operations)
    rows=[]
    for variant in summary['methods']:
        for backend,folder in [('chgnet','trajectories'),('mattersim','final')]:
            for p in sorted((root/folder/variant).glob('round-*.json')):
                d=json.loads(p.read_text()); candidates=d['candidates'] if backend=='chgnet' else d
                for row in candidates:
                    h=row['hull_sensitivity']['expanded_all'];e=row.get('eos') or {}
                    rows.append({'method':variant,'backend':backend,'slot':row['slot'],'candidate_id':row['candidate_id'],'formula':row['formula'],
                     'system':row['chemical_system'],'original_cif':row['original_cif'],'relaxed_cif':row['energy_record'].get('relaxed_cif'),
                     'relaxation_status':row['energy_record']['status'],'signed_hull_distance_lower_bound_ev_atom':h.get('signed_reference_hull_distance_ev_atom'),
                     'bulk_modulus_gpa':e.get('bulk_modulus_gpa'),'eos_status':e.get('status'),'novel':row['components']['novel'],
                     'unique':row['components']['unique'],'operational_status':row['endpoints']['operational']['status'],'conservative_status':row['endpoints']['conservative']['status']})
    if rows:
        with (root/'candidate_results.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    costs={'operation_counts':dict(kinds),'api_calls':0,'reference_calculations':0,'gpu_compute_seconds':None,
           'generation_wall_seconds':sum(v['wall_seconds'] for k,v in operations if k.startswith('generate:')),
           'spe_wall_seconds':sum(v['wall_seconds'] for k,v in operations if k.startswith('spe:')),
           'equilibrium_wall_seconds':sum(v.get('wall_seconds',0) for k,v in operations if k.startswith('relax:') and not v['cache_hit']),
           'energy_cache_hits':sum(v['cache_hit'] for k,v in operations if k.startswith('relax:')),
           'eos_valid':sum(v is not None and v['status']=='success' for k,v in operations if k.startswith('eos:')),
           'eos_wall_seconds':sum(v['runtime_seconds'] for k,v in operations if k.startswith('eos:') and v)}
    summary['costs']=costs;summary['development_smoke_not_formal_comparison']=True
    accounting={}
    for variant in summary['methods']:
        rounds=[json.loads(p.read_text()) for p in sorted((root/'trajectories'/variant).glob('round-*.json'))]
        screened=[row for rd in rounds for row in rd['screening']['rows']]
        accounting[variant]={'requested_generation_slots':sum(rd['logical_budget']['generation_slots'] for rd in rounds),
          'actual_generated':sum(rd['generation']['metadata']['actual_generated_count'] for rd in rounds),
          'allocated_evaluation_slots':sum(rd['logical_budget']['evaluation_slots'] for rd in rounds),
          'selected_candidates':sum(len(rd['candidates']) for rd in rounds),
          'unused_evaluation_slots':sum(rd['unused_evaluation_slots'] for rd in rounds),
          'structurally_valid':sum(row.get('structural_validity') is True for row in screened),
          'elemental_pass':sum(row.get('elemental_constraint_pass') is True for row in screened),
          'chemical_system_adherence':sum(row.get('chemical_system_adherence') is True for row in screened),
          'outside_supported_chemical_space':sum(row.get('outside_supported_chemical_space',False) for row in screened),
          'rejected_generation_slots':sum(not row.get('eligible') for row in screened),
          'systems':[rd['chemical_system'] for rd in rounds],
          'system_labels_are_routing_placeholders':variant=='direct'}
    summary['smoke_accounting']=accounting;save(root/'summary.json',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--policy',choices=['random','linucb','direct'],required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--seed',type=int,default=46);p.add_argument('--alpha',type=float,default=1.)
    p.add_argument('--stage',choices=['all','search','final','prepare'],default='all')
    p.add_argument('--direct-checkpoint-dir',type=Path,default=Path('../mattergen/checkpoints/ml_bulk_modulus'));a=p.parse_args()
    config=json.loads(Path('configs/exp006-multiround.json').read_text())
    config.update(rounds=2,seed=a.seed,generation_per_round=8,evaluation_per_round=2,variants=[a.policy],experiment_id='phase32-smoke')
    # Include alpha in persisted identity, rejecting changed-policy resume.
    config['policy']={'name':a.policy,'seed':a.seed,'alpha':a.alpha};config['physical']={**config['physical'],'generation_budget':8,'high_cost_candidate_budget':2}
    pool=json.loads(Path(config['action_pool']).read_text());paths=json.loads(Path('results/exp006_20261128/prepared.json').read_text())['paths']
    paths={**paths,'direct':str(a.direct_checkpoint_dir.resolve())}
    root=a.output_dir;root.mkdir(parents=True,exist_ok=True);j=Journal(root)
    with j.lock():
        identity={'config':config,'paths':paths,'pool_sha256':digest(pool)}
        if (root/'prepared.json').exists() and json.loads((root/'prepared.json').read_text())!=identity:raise ValueError('changed baseline configuration')
        save(root/'prepared.json',identity)
        if a.stage=='prepare':return
        if a.policy=='direct' and _hash(Path(paths['direct'])/'checkpoints/last.ckpt')!=DIRECT_SHA256:
            save(root/'blocker.json',{'reason':'Official ml_bulk_modulus checkpoint is an LFS pointer, not weights','expected_sha256':DIRECT_SHA256,'expected_bytes':511777406,'actual_bytes':(Path(paths['direct'])/'checkpoints/last.ckpt').stat().st_size,'no_generation_or_budget_charges':True});return
        policy={'random':RandomSystem(a.seed),'linucb':LinUCB(a.alpha,a.seed),'direct':MatterGenDirect()}[a.policy]
        pipeline=BaselinePipeline(root,pool,config['physical'],paths,j,direct=a.policy=='direct')
        start=perf_counter()
        try:
            runner=ExperimentRunner(root,config,pool,policy,pipeline,j)
            if a.stage in ['search','all']:runner.search()
            if a.stage in ['final','all']:
                runner.final_evaluate()
                export(root,json.loads((root/'summary.json').read_text()))
        finally:
            pipeline.close()
            timing={'wall_seconds':perf_counter()-start,'stage':a.stage,'gpu_compute_seconds':None}
            save(root/'invocation_timing.json',timing)
            with (root/'invocations.jsonl').open('a') as handle:handle.write(json.dumps(timing)+'\n')

if __name__=='__main__':main()
