"""Bounded four-system development pool. Reuses Phase 2.1 reference machinery."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

from pymatgen.core import Structure
from .benchmark import _hash
from .discovery_pilot import checkpoints, model_identity
from .eos import EOSConfig
from .local_reference import REFERENCE_VERSION, dft_nested_sets
from .pilot_v31 import make_calculator
from .reference_cache import ReferenceEnergyCache, atomic_json
from .remediation_pilot import select_large_references, evaluate_bounded_reference

SYSTEMS={'exp004':'B-N-Ti','exp005':'B-N-V'}
OLD=Path('results/phase21_20261127')


def bounded_manifest(manifest, approved_large, cap=150):
    if not isinstance(cap,int) or isinstance(cap,bool) or not 1<=cap<=150:
        raise ValueError('reference structure cap must be 1..150')
    records=manifest['records']
    eligible=[r for r in records if len(r['structure']['sites'])<=64 or r['structure_sha256'] in approved_large]
    # Keep all elemental phases first, then DFT near-hull priority. No candidate outcomes.
    eligible.sort(key=lambda r:('-' in r['chemical_system'],manifest['dft_distances'][r['structure_sha256']],
                                len(r['structure']['sites']),r['reference_id']))
    keep=eligible[:cap]
    terminals={r['chemical_system'] for r in keep if '-' not in r['chemical_system']}
    required=set(manifest['coverage']['subsystem_counts']) & {'B','C','Ti','V','N'}
    if not required<=terminals:raise ValueError('missing elemental terminals under cap')
    keys={r['structure_sha256'] for r in keep}
    # Keep original manifest order; zip(record, energy) semantics are preserved.
    result=deepcopy(manifest)
    result.update(included_structure_hashes=sorted(keys),
        nested_sets={k:[x for x in v if x in keys] for k,v in manifest['nested_sets'].items()},
        excluded_by_atom_cap=[{'reference_id':r['reference_id'],'num_atoms':len(r['structure']['sites']),
            'reason':'bounded reference inclusion policy, not calculation failure'} for r in records if r['structure_sha256'] not in keys],
        policy_version='phase22-bounded-extension-1',reference_structure_cap=cap,
        full_corpus_count=len(records))
    return result


def prepare(root):
    if (root/'action_pool_plan.json').exists():raise FileExistsError('plan already exists')
    root.mkdir(parents=True,exist_ok=True)
    if not (root/'preserved_hashes.json').exists():
        original_paths=[p for d in [Path('results/exp002_20261127'),OLD] for p in d.rglob('*') if p.is_file()]
        original_paths += [Path('src/materials_agent/agent')/name for name in
            ['prompts_v2.py','openai_planner_v2.py','openai_v2_experiment.py']]
        atomic_json(root/'preserved_hashes.json',{str(p):_hash(p) for p in original_paths})
    missing=[e for e in SYSTEMS if not (root/f'{e}_full_manifest.json').exists()]
    if missing:
        from ..reference_loader import load_reference
        from .local_reference import extract_reference
        reference=load_reference(Path('results/mattersim_assets/reference_TRI2024correction.gz'))
        try:
            for e in missing:
                records,coverage=extract_reference(reference,SYSTEMS[e])
                sets,distances=dft_nested_sets(records)
                atomic_json(root/f'{e}_full_manifest.json',{'records':records,'coverage':coverage,
                    'nested_sets':sets,'dft_distances':distances})
        finally:reference.impl.cleanup()
    manifests={e:json.loads((root/f'{e}_full_manifest.json').read_text()) for e in SYSTEMS}
    selected,excluded=select_large_references(list(manifests.values()),20)
    approved={x['record']['structure_sha256'] for x in selected}
    plan={'provisional':True,'element_policy_approved':False,'reference_policy_version':'phase22-bounded-extension-1',
        'cap_per_system_model':150,'max_large_unique_structures':20,'large_selected':selected,
        'large_omitted':excluded,'priority':'same reference-only DFT distance / size / ID ordering as Phase 2.1; staged union of two newly admitted systems',
        'retry_policy':'<=64 atoms: one 300-step attempt then at most one 900-step retry from original; >64: one 300-step attempt only',
        'expected_workload':'approximately 10-30 minutes shared cache dependent; no GPU-kernel estimate',
        'base_systems_reused':{'B-C-Ti':str(OLD/'exp002r'),'B-C-V':str(OLD/'exp003')}}
    for exp,manifest in manifests.items():
        destination=root/exp;destination.mkdir(exist_ok=False)
        bounded=bounded_manifest(manifest,approved)
        atomic_json(destination/'bounded_reference_manifest.json',bounded)
        config=json.loads(Path('configs/exp003-high-k-pilot.json').read_text())
        config.update(chemical_system=SYSTEMS[exp],experiment_id=exp.upper().replace('EXP','EXP-'),
            candidate_prefix=exp,reference_max_count=150,reference_primary_set=plan['reference_policy_version'],
            reference_exclusion_note=plan['priority'])
        atomic_json(destination/'run_config.json',config)
        config_path=Path('configs')/f'{exp}-high-k-pilot.json'
        if config_path.exists() and json.loads(config_path.read_text())!=config:
            raise ValueError('existing pilot configuration differs; refusing replacement')
        if not config_path.exists():atomic_json(config_path,config)
        n=len(bounded['included_structure_hashes'])
        plan[exp]={'chemical_system':SYSTEMS[exp],'included':n,'full_count':len(manifest['records']),
            'coverage':manifest['coverage'],'worst_case_attempts_per_model':2*n,
            'new_structure_limit_per_model':150}
    atomic_json(root/'action_pool_plan.json',plan)
    print(json.dumps({k:plan[k] for k in SYSTEMS},indent=2),flush=True)


def references(args):
    root=args.output_dir;out=root/args.experiment
    if (out/'reference_stage_cost.json').exists():raise FileExistsError('completed reference stage')
    plan=json.loads((root/'action_pool_plan.json').read_text())
    manifest=json.loads((out/'bounded_reference_manifest.json').read_text())
    keys=set(manifest['included_structure_hashes'])
    rows=[r for r in manifest['records'] if r['structure_sha256'] in keys]
    if len(rows)>150:raise ValueError('structure budget exceeded')
    approved={x['record']['structure_sha256'] for x in plan['large_selected']}
    if any(len(r['structure']['sites'])>64 and r['structure_sha256'] not in approved for r in rows):raise ValueError('unapproved large reference')
    started=perf_counter()
    for backend,checkpoint in checkpoints(args).items():
        tick=perf_counter();identity=model_identity(backend,checkpoint,args.device)
        cache=ReferenceEnergyCache(args.cache_dir,identity,REFERENCE_VERSION,EOSConfig())
        calculator=make_calculator(backend,checkpoint,args.device)
        initialization=perf_counter()-tick;records=[];ledger=[]
        for i,r in enumerate(rows,1):
            crystal=Structure.from_dict(r['structure'])
            record,attempts=evaluate_bounded_reference(crystal,r['reference_id'],cache,calculator,retry_allowed=len(crystal)<=64)
            records.append(record);ledger.append({'reference_id':r['reference_id'],'structure_sha256':r['structure_sha256'],
                                                 'attempts':attempts,'selected_cache_key':record['cache_key']})
            report={'records':records,'attempt_ledger':ledger,'model_identity':identity,
                'successful':sum(x['status']=='success' for x in records),'failed':sum(x['status']!='success' for x in records),
                'cache_hits':sum(a['cache_hit'] for row in ledger for a in row['attempts']),
                'new_calculations':sum(not a['cache_hit'] for row in ledger for a in row['attempts']),
                'wall_seconds':perf_counter()-tick,'initialization_wall_seconds':initialization,'gpu_compute_seconds':None}
            atomic_json(out/f'{backend}_references.json',report)
            print(args.experiment,backend,f'{i}/{len(rows)}',r['reference_id'],record['status'],[x['cache_hit'] for x in attempts],flush=True)
        del calculator
    atomic_json(out/'reference_stage_cost.json',{'wall_seconds':perf_counter()-started,'gpu_compute_seconds':None})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['prepare','references'],required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--experiment',choices=list(SYSTEMS),default='exp004')
    p.add_argument('--cache-dir',type=Path,default=Path('results/reference_energy_cache_v31'))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--chgnet-checkpoint',type=Path,default=Path('../.venvs/mattergen/lib/python3.10/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar'))
    p.add_argument('--mattersim-checkpoint',type=Path,default=Path('results/mattersim_assets/mattersim-v1.0.0-1M.pth'))
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.output_dir)
    else:references(a)

if __name__=='__main__':main()
