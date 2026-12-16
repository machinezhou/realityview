"""Authorized gated sequence: smoke loaded inference -> training increment -> fine-tune."""
import json,time,subprocess,os
from pathlib import Path
r=Path(__file__).resolve().parents[2];os.chdir(r);status=r/'runs/g3_six_expansion_sequence.json'
def update(stage,**kw):status.write_text(json.dumps(dict(stage=stage,**kw),indent=2)+'\n')
update('WAIT_SMOKE_LOADED_INFERENCE')
for _ in range(740):
 p=r/'runs/g3_six_adapter_smoke_eval_monitor/execution.json'
 if p.exists():
  info=json.loads(p.read_text())
  if 'exit_code' in info:break
 time.sleep(10)
else:raise SystemExit('No successful smoke completion')
assert info['exit_code']==0,info
train=json.loads((r/'runs/g3_six_adapter_smoke/result.json').read_text());assert train['first_step']['status']=='PASS' and train['front_initialization_equivalence']=='PASS'
probe=json.loads((r/'runs/g3_six_adapter_smoke_eval/result.json').read_text());assert probe['status'].startswith('INFERENCE_PASS')
limits=json.loads((r/'work/configs/resource_limits.json').read_text());limit=limits['model_experiment_seconds']
disk=int(subprocess.check_output(['du','-sB1',str(r)],text=True).split()[0]);assert disk+10000000000<limits['project_disk_bytes']
steps=[('CAPTURE_INCREMENT',['python','work/scripts/bounded_run.py','--name','g3_six_increment_capture_monitor','--kind','setup','--seconds',str(limit),'--',str(r/'.conda/envs/g3_carla/bin/python'),'work/scripts/run_g3_capture.py','--name','g3_six_increment_server','--capture-config','work/configs/g3_training_increment.json']),('VALIDATE_INCREMENT',['python','work/scripts/validate_g3_increment.py']),('FINETUNE',['python','work/scripts/bounded_run.py','--name','g3_six_expanded_monitor','--seconds',str(limit),'--','python','work/scripts/train_g3_six_adapter.py','--name','g3_six_expanded','--steps','1200','--data','data/carla/g3_smoke_v1','data/carla/g3_train_increment_v1','--resume','runs/g3_six_adapter_smoke/adapter.pt']),('EVALUATE',['python','work/scripts/bounded_run.py','--name','g3_six_expanded_eval_monitor','--seconds',str(limit),'--','python','work/scripts/eval_g3_six_adapter.py','--name','g3_six_expanded_eval','--adapter','runs/g3_six_expanded/adapter.pt'])]
for stage,cmd in steps:
 update(stage);code=subprocess.call(cmd)
 if code:update('FAIL',failed_stage=stage,exit_code=code);raise SystemExit(code)
update('COMPLETE')
