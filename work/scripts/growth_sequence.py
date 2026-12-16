"""Serial bounded experiment with locked selection before any new test inference."""
from pathlib import Path
import json,sys,subprocess,hashlib
R=Path(__file__).resolve().parents[2]
O=R/'reports/g3_growth'
def read(path):return json.loads((R/path).read_text())
def run(name,script,*args):
    subprocess.run([sys.executable,'work/scripts/bounded_run.py','--name','growth_'+name+'_monitor','--',
                    sys.executable,'work/scripts/'+script,*args],check=True,cwd=R)
    return read('runs/growth_'+name+'/result.json')
assert read('runs/growth_capture/execution.json')['exit_code']==0
subprocess.run([sys.executable,'work/scripts/growth_check.py'],check=True,cwd=R)
run('cache','growth_eval.py','cache')
cfg=read('work/configs/g3_controlled_v2.json')
models={'reference':dict(path=cfg['baseline'],hash=cfg['baseline_sha256'])}
selected={}
for group in ['A','B']:
    t=run(group,'train_g3_controlled_v2.py','--arm','six','--growth',group)
    assert t['equal_step_budget_pass'] and t['lr']==cfg['learning_rate']
    if group=='A':first=t
    for k in ['initial_validation_loss','window_schedule_sha256','baseline_sha256','validation_scenes','combined_trainable_parameters','weights_sha256']:
        assert first[k]==t[k],k
    final=group+'_end'
    models[final]=dict(path=f'runs/growth_{group}/last_adapter.pt',hash=t['last_adapter_sha256'])
    step=t['selected_step']
    if step in (0,t['steps_completed']):
        selected[group]='reference' if step==0 else final
    else:
        selected[group]=group+'_best'
        models[group+'_best']=dict(path=f'runs/growth_{group}/adapter.pt',hash=t['adapter_sha256'])
with (O/'lock.json').open('x') as f:
    json.dump(dict(models=models,selected=selected,primary='A_end vs B_end on four new test scenes'),f,indent=2)
    f.write('\n')
for key in models:run(key,'growth_eval.py',key)
print('COMPLETE')
