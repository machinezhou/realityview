"""Run the fixed experiment contract once, serially, with fail-fast bounded phases."""
from pathlib import Path
import json,subprocess,hashlib,time,os,sys
R=Path(__file__).resolve().parents[2];os.chdir(R)
C=json.loads((R/'work/configs/g3_controlled_v2.json').read_text());L=json.loads((R/'work/configs/resource_limits.json').read_text());status=R/'runs/g3_controlled_v2_sequence.json'
C['arms'] = [arm for arm in C['arms'] if not arm.get('spatial')]
assert not status.exists(),'Do not restart an existing controlled experiment'
assert hashlib.sha256((R/C['baseline']).read_bytes()).hexdigest()==C['baseline_sha256']
assert int(subprocess.check_output(['du','-sB1',str(R)]).split()[0])+C['additional_disk_estimate_bytes']<L['project_disk_bytes']
started=time.time();done=[]
def update(stage,**kw):
 status.write_text(json.dumps(dict(stage=stage,completed=done,started_unix=started,**kw),indent=2)+'\n')
for arm in C['arms']:
 for phase,script in [('train','train_g3_controlled_v2.py'),('eval','eval_g3_controlled_v2.py')]:
  name='g3_v2_'+arm['name']+('_eval' if phase=='eval' else '')
  update('RUNNING',arm=arm['name'],phase=phase)
  code=subprocess.call([sys.executable,'work/scripts/bounded_run.py','--name',name+'_monitor','--',sys.executable,'work/scripts/'+script,'--arm',arm['name']])
  if code:update('FAIL',arm=arm['name'],phase=phase,exit_code=code);raise SystemExit(code)
  result=json.loads((R/'runs'/name/'result.json').read_text())
  if phase=='train' and not result['equal_step_budget_pass']:update('FAIL',arm=arm['name'],phase=phase,reason='Unequal step budget');raise SystemExit(1)
  done.append(name)
assert hashlib.sha256((R/C['baseline']).read_bytes()).hexdigest()==C['baseline_sha256']
update('COMPLETE',elapsed_s=time.time()-started)
