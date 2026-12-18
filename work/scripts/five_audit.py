"""Post-run integrity check and measured resource summary, no model calls."""
from pathlib import Path
import json,csv
from collections import Counter
from continuity_metrics import read,sha

o=Path('reports/g3_five')
data=read(o/'freeze.json')
old={n for n,d in read('reports/g3_scale/freeze.json')['routes'].items() if d['split']=='train'}
new=set(data['routes'])
assert (len(old),len(new),len(old|new))==(180,720,900)
for key,names,times in [('A',old,10),('B',old|new,2)]:
    path=Path('runs/five_'+key)
    meta=read(o/(key+'.json'))
    schedule=read(path/'schedule.json')
    assert sha(path/'schedule.json')==meta['schedule']
    assert Counter(map(tuple,schedule))==Counter({(n,i):times for n in names for i in (0,14,28,42,50)})
    assert [r[0] for r in read(path/'curve.json')]==list(range(9001,18001))
    assert all(sha(path/f'{step}.pt')==h for step,h in meta['adapters'].items())
for key in ['rng','lr','trainable','start','loss_config','steps']:
    assert read(o/'A.json')[key]==read(o/'B.json')[key]
assert read(o/'A.json')['start']==sha('runs/temporal_ab/A_9000.pt')
for p,h in read(o/'hashes.json').items():
    assert sha(p)==h,p
videos=read(o/'videos.json')
assert len(videos)==240
for name,d in videos.items():
    assert sha(Path('runs/five_media')/name)==d['sha256'] and d['frames']==64
resources={}
for name in ('initial','pack','expanded','capture','more','supplement','cache_monitor','A_monitor','B_monitor','replay_monitor'):
    p=Path('runs/five_'+name)
    r=read(p/'execution.json')
    assert r['exit_code']==int(name=='capture') and not r['stop_reason']
    rows=list(csv.DictReader((p/'resources.csv').open()))
    r['max_gpu_mib']=max(int(row['gpu_used_mib']) for row in rows if row['gpu_used_mib'])
    r['min_available_mib']=min(int(row['system_available_kib']) for row in rows if row['system_available_kib'])//1024
    resources[name]=r
result=dict(status='PASS',resources=resources,media_bytes=sum(v['size'] for v in videos.values()),
            excluded=Counter(v.split(',')[0] for vs in data['excluded'].values() for v in vs))
(o/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(result['excluded'],result['media_bytes'])
for k,d in resources.items():print(k,round(d['elapsed_s']),d['max_gpu_mib'],d['min_available_mib'])
