"""Phase 3C: pinned-reference audit and two CPU MatterSim validation structures.

Writes a fresh directory, never downloads or executes selection strategies.
"""
import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
from time import perf_counter

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from monty.json import MontyDecoder
from mattergen.evaluation.reference.reference_dataset import ReferenceDataset
from mattergen.evaluation.reference.correction_schemes import TRI110Compatibility2024
from mattergen.evaluation.metrics.evaluator import MetricsEvaluator
from mattergen.evaluation.utils.structure_matcher import DefaultOrderedStructureMatcher, DefaultDisorderedStructureMatcher
from mattergen.evaluation.utils.metrics_structure_summary import MetricsStructureSummary
from materials_agent.evaluation.mattersim_backend import MatterSimBackend
from materials_agent.evaluation.evaluator import BenchmarkConfig, run_benchmark, selected_rows, _cif
from materials_agent.evaluation.reference_loader import _get

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output-dir',type=Path,required=True)
p.add_argument('--reference',type=Path,default=Path('results/mattersim_assets/reference_TRI2024correction.gz'))
p.add_argument('--checkpoint',type=Path,default=Path('results/mattersim_assets/mattersim-v1.0.0-1M.pth'))
args=p.parse_args()
args.output_dir.mkdir(parents=True,exist_ok=False)
started=perf_counter()
backend=MatterSimBackend(args.checkpoint,device='cpu',reference=args.reference,correction='TRI2024',threshold=.1)
ref=backend.reference
matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False,allow_subset=False)
scheme=TRI110Compatibility2024()
report={'reference_name':ref.name,'reference_entries':len(ref),'correction_samples':0,
        'preservation_samples':0,'issues':[],'coverage':{},'structures':{}}
def save():
    (args.output_dir/'validation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
try:
    pool=[Structure.from_file(path) for path in sorted(Path('results/fixed_v0/candidate_pool').glob('*.cif'))]
    systems={tuple(sorted(e.symbol for e in s.composition.elements)) for s in pool}
    required=sorted({'-'.join(c) for s in systems for n in range(1,len(s)+1) for c in combinations(s,n)})
    index=ref.impl.num_entries_by_chemsys_reduced_formulas
    for system in required:
        if system not in index:
            report['coverage'][system]={'entries':0,'finite_energy':0}
            continue
        entries=ref.entries_by_chemsys[system]
        report['coverage'][system]={'entries':len(entries),'finite_energy':sum(math.isfinite(e.energy) for e in entries)}
        for entry in entries[:3]:
            report['correction_samples']+=1
            probe=entry.copy()
            probe.energy_adjustments=[]
            expected=scheme.get_adjustments(probe)
            if abs(sum(a.value for a in expected)-entry.correction)>1e-6 or any('MP2020' in a.name for a in entry.energy_adjustments):
                report['issues'].append({'system':system,'entry_id':str(entry.entry_id),'error':'reference correction mismatch'})
        # Compare decoded entries directly with original serialized fields, no aliases.
        formula=next(iter(index[system]))
        with ref.impl.env.begin() as txn:
            raw=_get(txn,f'{system}.{formula}.0')
        decoded=next(ref.impl.get_entries_by_chemsys_reduced_formula(system,formula))
        assert decoded.entry_id==raw['entry_id']
        assert decoded.uncorrected_energy==raw['energy']
        assert decoded.parameters==MontyDecoder().process_decoded(raw['parameters'])
        assert decoded.data==MontyDecoder().process_decoded(raw['data'])
        assert decoded.structure==Structure.from_dict(raw['structure'])
        assert math.isclose(decoded.energy,raw['energy']+sum(a['value'] for a in raw['energy_adjustments']),abs_tol=1e-9)
        assert [(a.name,a.value) for a in decoded.energy_adjustments]==[(a['name'],a['value']) for a in raw['energy_adjustments']]
        report['preservation_samples']+=1
    report['missing_elemental_endpoints']=[key for key,value in report['coverage'].items() if '-' not in key and value['finite_energy']==0]
    save()
    assert not report['missing_elemental_endpoints'] and not report['issues']
    print('Reference audit passed',report['reference_entries'],report['correction_samples'],report['preservation_samples'],flush=True)

    def validate(name,source,energy,final,source_path,evaluated_path):
        # An exact subsystem slice contains every reference phase used by this hull,
        # including the full-system entries used for same-formula novelty.
        elements=sorted(e.symbol for e in final.composition.elements)
        phases=[]
        used=[]
        for n in range(1,len(elements)+1):
            for combo in combinations(elements,n):
                system='-'.join(combo)
                entries=ref.entries_by_chemsys.get(system,[])
                used.append({'system':system,'entries':len(entries),'finite_energy':sum(math.isfinite(e.energy) for e in entries)})
                for entry in entries:
                    copied=entry.copy()
                    copied.data['material_id']=str(copied.entry_id)
                    phases.append(copied)
        subset=ReferenceDataset.from_entries(ref.name,phases)
        official=MetricsEvaluator.from_structures_and_energies([final],[energy],reference=subset,
                    original_structures=[source],structure_matcher=DefaultOrderedStructureMatcher(),
                    energy_correction_scheme=scheme,stability_threshold=.1)
        hull=backend.stability(final,energy)
        official_hull=float(official.energy_capability.energy_above_hull[0])
        assert math.isclose(hull,official_hull,abs_tol=1e-9)
        refs=backend.reference_structures(final)
        matches=[entry for entry in ref.entries_by_reduced_formula.get(final.composition.reduced_formula,[]) if matcher.fit(final,entry.structure)]
        novel=not any(matcher.fit(final,s) for s in refs)
        assert novel==bool(official.is_novel[0])
        assert bool(official.is_unique[0])
        corrected=MetricsStructureSummary.from_structure_and_energy(final,energy,original_structure=source,energy_correction_scheme=scheme).entry
        report['structures'][name]={
            'source_cif':str(source_path),'evaluated_cif':str(evaluated_path),'formula':final.composition.reduced_formula,
            'mattersim_total_energy_ev':energy,'corrected_total_energy_ev':corrected.energy,
            'energy_adjustments':[{'name':a.name,'value':a.value} for a in corrected.energy_adjustments],
            'energy_above_hull_ev_atom':hull,'stable':bool(hull<=.1),'unique':True,'novel':novel,
            'sun':bool(hull<=.1 and novel),'reference_phases':used,
            'reference_phase_entry_ids':[str(e.entry_id) for e in phases if math.isfinite(e.energy)],
            'matching_reference_entry_ids':[str(e.entry_id) for e in matches],
            'official_hull_ev_atom':official_hull,'official_ordered_novel':bool(official.is_novel[0]),
            'official_default_disordered_novel':not any(DefaultDisorderedStructureMatcher().fit(final,s) for s in refs),
            'reference_subset_note':'all entries in all subsystems; identical hull phase set and exact-formula novelty corpus'}
        save()

    simple=sorted((e for e in ref.entries_by_reduced_formula['LiF'] if math.isfinite(e.energy) and e.structure.is_ordered),
                  key=lambda e:e.energy_per_atom)[0]
    simple_path=args.output_dir/'simple_reference_LiF.cif'
    simple.structure.to(filename=str(simple_path),fmt='cif')
    evaluated=args.output_dir/'simple_mattersim_LiF.cif'
    final,energy=backend.evaluate(simple.structure,evaluated)
    validate('reference_LiF',simple.structure,energy,final,simple_path,evaluated)
    print('LiF real evaluation passed',report['structures']['reference_LiF']['energy_above_hull_ev_atom'],flush=True)

    fixed=Path('results/fixed_v0')
    first_id,row=selected_rows(fixed)[0]
    assert first_id=='gen_56-8428c1213ba7'
    result=run_benchmark(BenchmarkConfig(fixed,args.output_dir/'fixed_candidate',backend='mattersim',
             checkpoint=args.checkpoint,reference=args.reference,reference_name='Alex-MP-TRI2024',
             reference_version='5244495dd9a979ff71abc7548a0b14b9deb0069a',
             reference_energy_convention='DFT-PBE-MP-compatible',correction='TRI2024',
             device='cpu',budget=8,max_candidates=1),backend=backend)
    with (args.output_dir/'fixed_candidate/per_candidate_results.csv').open() as f:
        record=next(csv.DictReader(f))
    assert record['candidate_id']==first_id and result['sun_count'] is not None
    assert not (args.output_dir/'fixed_candidate/evaluation_errors.jsonl').read_text()
    final_path=Path(record['evaluated_cif'])
    source_path=_cif(fixed,row['relaxed_cif'])
    validate(first_id,Structure.from_file(source_path),float(record['mattersim_total_energy_ev']),
             Structure.from_file(final_path),source_path,final_path)
    report['passed']=True
    report['wall_seconds']=perf_counter()-started
    save()
    print('Phase 3C real evaluation passed',json.dumps({k:{a:v[a] for a in ['energy_above_hull_ev_atom','stable','unique','novel','sun']} for k,v in report['structures'].items()}),flush=True)
finally:
    temp_path=Path(ref.impl.env.path()).parent
    backend.close()
    report['temporary_reference_cleaned']=not temp_path.exists()
    save()
