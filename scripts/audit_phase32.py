"""CPU-only final Phase3.2 audit; never calls an API or scientific calculator."""
from pathlib import Path
import json,hashlib
from materials_agent.search.journal import digest,save
from materials_agent.search.baseline_experiment import export
root=Path('results/phase32_20261128')
hashes=json.loads((root/'preserved_before.json').read_text())
# Bytecode is interpreter-generated; protected scientific source is .py, and ALL
# prior EXP-006 artifacts are separately protected regardless of extension.
protected={p:h for p,h in hashes.items() if p.endswith('.py') or p.startswith('results/exp006_20261128/')}
changes=[p for p,h in protected.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
assert changes==['src/materials_agent/search/runtime.py'],changes
historical=json.loads(Path('results/exp006_20261128/preserved_hashes.json').read_text())
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in historical.items())
checks={}
for policy in ['random','linucb']:
 r=root/policy
 summary=json.loads((r/'summary.json').read_text());export(r,summary)
 summary=json.loads((r/'summary.json').read_text())
 seal=json.loads((r/'seals'/f'{policy}.json').read_text())
 assert digest(seal['files'])==seal['trajectory_sha256']
 for p,h in seal['files'].items():assert digest(json.loads((r/p).read_text()))==h
 times=[];pending=[]
 for p in (r/'operations').glob('*/intent.json'):
  d=json.loads(p.read_text())
  if not (p.parent/'result.json').exists():pending.append(d['key'])
  if d['key'].startswith('relax:mattersim:'):times.append(d['started_unix'])
 assert not pending and min(times)>=seal['sealed_unix']
 metrics=summary['methods'][policy]
 assert metrics['logical_generation_slots']==16 and metrics['logical_evaluation_slots']==4
 assert not (r/'api_requests.jsonl').exists()
 checks[policy]={'seal_verified':True,'mattersim_after_seal':True,'pending_operations':[],
                 'api_calls':0,'logical_generation_slots':16,'logical_evaluation_slots':4,'summary':summary}
report={'historical_hashes_checked':len(historical),'historical_changed':[],
        'exp006_files_unchanged':True,'intentional_existing_source_changes':changes,
        'frozen_GPT_and_physics_modules_changed':False,'checks':checks}
save(root/'final_audit.json',report)
print(json.dumps({p:v['summary']['methods'][p] for p,v in checks.items()},indent=2))
