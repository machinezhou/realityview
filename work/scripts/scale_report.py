"""Archive verified scale evidence and unblended six-panel scene comparisons."""
from pathlib import Path
from statistics import mean
from collections import Counter
import json,hashlib,shutil
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path('reports/g3_scale')
M=Path('runs/scale_media')
M.mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_text())
def write(name,d):(O/name).write_text(json.dumps(d,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
data=Path('data/carla/g3_scale')
freeze=read(O/'freeze.json')
assert sha(data/'manifest.json')==freeze['manifest']
for p,h in read('reports/gcd/baseline_integrity.json')['files'].items():assert sha(p)==h
lock=read(O/'lock.json')
keys=['reference','small','large','full','last']
names=sorted(k for k,q in freeze['routes'].items() if q['split']=='test')
assert len(names)==20
resources={}
for p in sorted(Path('runs').glob('scale_*/execution.json')):
    resources[p.parent.name]=read(p)
    (O/(p.parent.name+'.csv')).write_text((p.parent/'resources.csv').read_text())
write('resources.json',resources)
trains={}
fig,ax=plt.subplots(figsize=(7,4))
for group in ['small','large']:
    folder=Path('runs/scale_'+group)
    t=read(folder/'result.json')
    curve=read(folder/'curve.json')
    schedule=read(folder/'schedule.json')
    assert [[x['scene'],x['window_start']] for x in curve]==schedule[:len(curve)]
    assert len(set(n for n,i in schedule))==(36 if group=='small' else 180)
    assert all(n.startswith('train') for n,i in schedule)
    assert all(n.startswith('val') for n in t['validation_scenes'])
    trains[group]=t
    write(group+'_training.json',t)
    write(group+'_curve.json',curve)
    vals=[(0,t['initial_validation_loss'])]+[(x['step'],x['validation_loss']) for x in curve if 'validation_loss' in x]
    ax.plot(*zip(*vals),label=group,marker='o')
ax.set(xlabel='Updates',ylabel='Validation loss (20 routes)')
ax.legend();fig.tight_layout();fig.savefig(O/'curve.png',dpi=150)
folders={k:Path('runs/scale_'+k+('' if k=='reference' else '_eval')) for k in keys}
D={}
for k,p in folders.items():
    r=read(p/'result.json')
    expected=lock['models'].get(k,dict(path='runs/scale_large/last_adapter.pt',hash=trains['large']['last_adapter_sha256']))
    assert r['adapter']==expected['hash']==sha(expected['path'])
    assert sorted(r['scenes'])==names
    D[k]=r['scenes']
    write(k+'_eval.json',r)
summary={}
for tag in ['all','turn','bend','straight','junction','side','extra']:
    ns=[n for n in names if tag=='all' or tag in freeze['routes'][n]['tags']]
    row={'n':len(ns)}
    for k in keys:
        row[k]={}
        for f in D[k][ns[0]]:
            values=[D[k][n][f] for n in ns if D[k][n][f] is not None]
            row[k][f]=mean(values) if values else None
        row[k]['event_wins']=sum(D[k][n]['event']<D[k][n]['repeat_event'] for n in ns if D[k][n]['event'] is not None)
        row[k]['wins']={other:sum(D[k][n]['mae']<D[other][n]['mae'] for n in ns) for other in keys}
    summary[tag]=row
write('summary.json',summary)
scripts=[*Path('work/scripts').glob('*scale*.py'),*[Path('work/scripts')/n for n in ['run_g3_capture.py','train_g3_controlled_v2.py','bounded_run.py','g3_six_adapter.py','g3_controlled_v2.py','g3_gcd_common.py','g3_gcd_lora.py']],Path('work/configs/g3_scale.json'),Path('work/configs/g3_controlled_v2.json')]
write('hashes.json',{str(p):sha(p) for p in scripts})
media={}
for name in names:
    gt=np.stack([np.array(Image.open(p)) for p in sorted((data/name/'follow').glob('*.png'))])
    labels=['Follow GT','Frozen reference','36 routes / 3600','180 routes / 3600','180 routes / 2700','180 routes / 7200']
    panels=[gt]
    for k in keys:
        w=np.load(folders[k]/(name+'.npz'))['windows']
        pred=np.concatenate([*w[:-1],w[-1][-8:]])
        assert abs(float(np.abs(pred.astype(float)-gt).mean()/255)-D[k][name]['mae'])<1e-5
        panels.append(pred)
    path=M/(name+'.mp4')
    with imageio.get_writer(path,fps=10,codec='libx264',quality=8,pixelformat='yuv420p') as writer:
        for i in range(64):
            canvas=Image.new('RGB',(1152,576),(18,18,18))
            draw=ImageDraw.Draw(canvas)
            for j,a in enumerate(panels):
                x=j%3*384;y=j//3*288
                draw.text((x+8,y+6),f'{labels[j]}   {name}   {i:02d}',fill='white')
                canvas.paste(Image.fromarray(a[i]),(x,y+32))
            writer.append_data(np.array(canvas))
            if i in [13,32,56]:canvas.resize((576,288)).save(M/f'{name}_{i}.jpg')
    with imageio.get_reader(path) as reader:
        assert reader.count_frames()==64 and reader.get_meta_data()['fps']==10
    media[name]=sha(path)
write('videos.json',media)
