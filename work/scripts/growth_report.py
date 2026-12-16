"""Summarize paired scene-level effects, keeping old and new tests separate."""
from pathlib import Path
from collections import Counter
import json,hashlib,shutil,subprocess
from statistics import mean

o=Path('reports/g3_growth')
def read(p):return json.loads(Path(p).read_text())
lock=read(o/'lock.json')
results={}
for k,v in lock['models'].items():
    assert hashlib.sha256(Path(v['path']).read_bytes()).hexdigest()==v['hash']
    scores=read(f'runs/growth_{k}/result.json')['scenes']
    for s in scores.values():
        for mode in ['six','repeat','wrong']:
            s[mode]=mean(row[mode] for row in s['checks'])
    results[k]=scores
fields=['mae','psnr','temporal_delta_mae','within','boundary','six','repeat','wrong']
summary={}
for group,names in [('validation',[n for n in scores if n.startswith('val')]),('new',[n for n in scores if n.startswith('test_')]),('old',['test0'])]:
    table={}
    for key,data in results.items():
        table[key]={f:round(mean(data[n][f] for n in names),7) for f in fields}
        table[key]['view_wins']=sum(data[n]['six']<data[n]['repeat'] for n in names)
    table['B_mae_wins']=sum(results['B_end'][n]['mae']<results['A_end'][n]['mae'] for n in names)
    summary[group]=table
    print(group,[(k,v['mae'],v['temporal_delta_mae'],v['view_wins']) for k,v in table.items() if isinstance(v,dict)],table['B_mae_wins'])
for n in sorted(scores):
    if n.startswith('test_'):print(n,[(round(d[n]['mae'],5),round(d[n]['temporal_delta_mae'],5)) for d in results.values()])
for key in ['A','B']:
    path=Path('runs/growth_'+key)
    t=read(path/'result.json')
    schedule=read(path/'schedule.json')
    assert schedule==[[r['scene'],r['window_start']] for r in read(path/'curve.json')]
    assert set(Counter(x[0] for x in schedule).values())=={100 if key=='A' else 50}
    print(key,t['selected_step'],t['initial_validation_loss'],t['best_validation_loss'])
    shutil.copy2(path/'schedule.json',o/(key+'_schedule.json'))
    shutil.copy2(path/'curve.json',o/(key+'_curve.json'))
for key in ['cache','A','B',*lock['models']]:
    shutil.copy2(f'runs/growth_{key}/result.json',o/(key+'.json'))
for i in range(2):shutil.copy2(f'runs/growth_blind{i}.jpg',o/f'blind{i}.jpg')
resources={}
for key in ['capture']+[k+'_monitor' for k in ['cache','A','B',*lock['models']]]:
    folder=Path('runs/growth_'+key)
    resources[key]=read(folder/'execution.json')
    assert resources[key]['exit_code']==0
    (o/(key+'.csv')).write_text((folder/'resources.csv').read_text())
    print(key,round(resources[key]['elapsed_s']))
for p,h in read(o/'data.json')['manifests'].items():
    assert hashlib.sha256((Path(p)/'manifest.json').read_bytes()).hexdigest()==h
for p,h in read('reports/gcd/baseline_integrity.json')['files'].items():
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
paths=[*Path('work/scripts').glob('growth_*.py'),*[Path('work/scripts')/n for n in ['collect_g3.py','run_g3_capture.py','train_g3_controlled_v2.py','g3_six_adapter.py','g3_controlled_v2.py','g3_gcd_common.py','g3_gcd_lora.py','bounded_run.py']],*Path('work/configs').glob('g3_*json')]
for key,value in [('resources',resources),('metrics',results),('summary',summary),('hashes',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})]:
    (o/(key+'.json')).write_text(json.dumps(value,indent=2)+'\n')
print(subprocess.check_output(['du','-sB1','.']).decode())
