"""One bounded job per model experiment. No training resume or automatic retry."""
from pathlib import Path
import json,sys,subprocess,hashlib,shutil
R=Path(__file__).resolve().parents[2]
O=R/'reports/g3_scale'
def read(p):return json.loads((R/p).read_text())
def run(name,script,*args):
    subprocess.run([sys.executable,'work/scripts/bounded_run.py','--name','scale_'+name+'_monitor','--',
                    sys.executable,'work/scripts/'+script,*args],check=True,cwd=R)
    return read('runs/scale_'+name+'/result.json')
C=read('work/configs/g3_scale.json')
assert int(subprocess.check_output(['du','-sB1',R]).split()[0])+C['reserve_bytes']<read('work/configs/resource_limits.json')['project_disk_bytes']
assert shutil.disk_usage(R).free>C['reserve_bytes']
for path,h in read('reports/g3_growth/data.json')['manifests'].items():
    assert hashlib.sha256((R/path/'manifest.json').read_bytes()).hexdigest()==h
subprocess.run([sys.executable,'work/scripts/scale_freeze.py'],check=True,cwd=R)
if sys.argv[1:]==['--after-cache']:
    seal=read('reports/g3_scale/cache_seal.json')
    assert read('runs/scale_cache_monitor/execution.json')['exit_code']==0
    assert read('runs/scale_cache/result.json')['status']=='PASS'
    assert seal['manifest']==read('reports/g3_scale/freeze.json')['manifest']
    folder=R/'data/carla/encoded_gcd_six'/seal['manifest'][:16]
    assert len(seal['files'])==200
    for filename,h in seal['files'].items():
        assert hashlib.sha256((folder/filename).read_bytes()).hexdigest()==h
else:
    assert not sys.argv[1:]
    run('cache','scale_eval.py','cache')
cfg=read('work/configs/g3_controlled_v2.json')
models={'reference':dict(path=cfg['baseline'],hash=cfg['baseline_sha256'])}
for group in ['small','large']:
    t=run(group,'train_g3_controlled_v2.py','--arm','six','--scale',group)
    assert t['steps_completed']>=C['control_steps'] and t['lr']==cfg['learning_rate']
    if group=='small':first=t
    for k in ['initial_validation_loss','baseline_sha256','validation_scenes','combined_trainable_parameters','weights_sha256']:
        assert first[k]==t[k],k
    models[group]=dict(path=f'runs/scale_{group}/matched.pt',hash=t['matched_sha256'])
def windows(g):return [i for n,i in read(f'runs/scale_{g}/schedule.json')][:C['control_steps']]
assert windows('small')==windows('large')
step=t['selected_step']
selected={0:'reference',C['control_steps']:'large'}.get(step,'full')
if selected=='full':models['full']=dict(path='runs/scale_large/adapter.pt',hash=t['adapter_sha256'])
with (O/'lock.json').open('x') as f:
    json.dump(dict(models=models,selected=selected,step=step),f,indent=2)
    f.write('\n')
for key in [*models,'last']:run(key+'_eval','scale_eval.py',key)
print('COMPLETE')
