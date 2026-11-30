"""Replay only completed non-LLM smokes, assert no new operations or charges."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
from time import perf_counter
from materials_agent.search.journal import save
root=Path('results/phase32_20261128');reports=[]
for method in ['random','linucb']:
 r=root/method;assert (r/'summary.json').exists()
 def snapshot():
  return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['operations','physical','trajectories','final','decisions','inputs','reservations','registries','seals'] for p in (r/folder).rglob('*') if p.is_file()}
 # Retain original measured invocation rather than replacing it with replay time.
 saved=root/f'{method}_timing_before_replay.json'
 if not saved.exists():save(saved,json.loads((r/'invocation_timing.json').read_text()))
 before=snapshot();start=perf_counter()
 with (root/f'{method}_completed_replay.log').open('w') as log:
  result=subprocess.run([sys.executable,'-m','materials_agent.search.baseline_experiment','--policy',method,'--seed','46','--output-dir',str(r)],env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT)
 assert result.returncode==0 and before==snapshot()
 reports.append({'method':method,'protected_files':len(before),'unchanged':True,'new_api_calls':0,'new_physics_operations':0,'new_budget_charges':0,'replay_wall_seconds':perf_counter()-start})
save(root/'completed_resume_verification.json',{'passed':True,'checks':reports});print(json.dumps(reports,indent=2))
