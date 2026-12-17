"""Paired validation diagnostics. Never load test predictions or test labels."""
from pathlib import Path
from PIL import Image
import numpy as np
from scipy.stats import spearmanr
import json,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(p):return json.loads(Path(p).read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
R=Path('runs/selection')
O=Path('reports/g3_selection')
O.mkdir(exist_ok=True)
meta=read(R/'result.json')
T=read('runs/scale_large/result.json')
F=read('reports/g3_scale/freeze.json')['routes']
steps=[0,2700,3600,7200]
names=meta['names']
assert names==T['validation_scenes'] and len(names)==20
assert all(sha(s['path'])==s['hash'] for s in meta['models'].values())
M={}
examples=[]
def mae(x):return float(np.abs(x).mean())
def avg(vals):return float(np.mean(vals)) if len(vals) else None
def half(x):return x.reshape(64,128,2,192,2,3).mean((2,4))
for j,n in enumerate(names):
    assert F[n]['split']=='val'
    path=Path('data/carla/g3_scale')/n
    assert sha(path/'qc.json')==F[n]['qc_sha'] and sha(path/'instances.npz')==F[n]['labels_sha']
    q=read(path/'qc.json')
    gt=np.stack([np.array(Image.open(p)) for p in sorted((path/'follow').glob('*.png'))]).astype('float32')/255
    g=half(gt)
    ids=np.load(path/'instances.npz')['ids'][:,6]
    other=(ids!=0)&(ids!=q['hero'])
    yaw=np.abs(np.gradient(np.unwrap(np.deg2rad(np.array(q['poses'])[:,2]))))*180/np.pi*10
    ev=set(map(tuple,q['events']))
    M[n]={}
    for step in steps:
        w=np.load(R/f'{step}_{n}.npz')['windows'].astype('float32')/255
        rgb=np.concatenate([*w[:4],w[4,-8:]])
        p=half(rgb)
        error=p-g
        delta=np.diff(rgb-gt,axis=0)
        d=np.abs(delta).mean((1,2,3))
        idx=np.array([13,27,41,55])
        inner=np.delete(d,idx)
        # Align by absolute frame, including 55/56 at local 5/6 in the last window.
        controls=[7,21,35,50]
        shifted=[]
        for i,start in zip(idx,controls,strict=True):
            b=meta['starts'].index(start)
            local=int(i)-start
            assert 0<=local<w.shape[1]-1
            shifted.append(mae(w[b,local+1]-w[b,local]-(gt[i+1]-gt[i])))
        shifted=np.array(shifted)
        overlap=mae(w[3,-6:]-w[4,:6])
        score=dict(loss=T['per_scene_loss'][step//900][j],mae=mae(rgb-gt),ego=mae(error[ids==q['hero']]),
                   other=mae(error[other]),temporal=float(d.mean()),inside=float(inner.mean()),
                   cut=float(d[idx].mean()),shift=float(shifted.mean()),overlap=overlap,
                   motion=mae(np.diff(rgb,axis=0)),gt_motion=mae(np.diff(gt,axis=0)))
        scores={k:[] for k in ['object','edge','jitter','event','turning','slow','vacated','incoming']}
        tracks={}
        for i,v in q['traffic']:
            mask=ids[i]==v
            color=error[i][mask].mean(0)
            tracks[i,v]=color
            e=mae(error[i][mask])
            scores['object'].append(e)
            scores['turning' if yaw[i]>=10 else 'slow'].append(e)
            if (i,v) in ev:scores['event'].append(e)
            edge=mask[:,1:]!=mask[:,:-1]
            if edge.any():
                def contrast(x):return mae(np.diff(x[i],axis=1)[edge])
                scores['edge'].append(abs(contrast(p)-contrast(g)))
            if (i-1,v) in tracks:scores['jitter'].append(mae(color-tracks[i-1,v]))
            if step==2700 and q['yaw']>=30 and mask.sum()>=100:
                examples.append([e,'object',n,i,v])
            for offset,key in [(-1,'vacated'),(1,'incoming')]:
                t=i+offset
                if t<0 or t>=64 or (ids[t]==v).sum()<24:continue
                zone=(ids[t]==v)&(ids[i]==0)
                if zone.sum()<24:continue
                now=g[i][zone];old=g[t][zone];pred=p[i][zone]
                if mae(old-now)<.12:continue
                lag=mae(pred-now)-mae(pred-old)
                scores[key].append(lag)
                if step==2700 and offset==-1 and zone.sum()>=80:
                    examples.append([lag,key,n,i,v])
        score.update({k:avg(v) for k,v in scores.items()})
        score['pairs']=[[int(i),float(d[i]),float(z)] for i,z in zip(idx,shifted)]
        M[n][step]=score
        if step==2700:
            for i,z in zip(idx,shifted):examples.append([float(d[i]-z),'cut',n,int(i),0])
save(O/'scenes.json',M)
save(R/'examples.json',sorted(examples,reverse=True))
keys=[k for k in score if k!='pairs']
groups={}
for tag in ['all','turn','other']:
    subset=[n for n in names if tag=='all' or ('turn' in F[n]['tags'])==(tag=='turn')]
    groups[tag]={s:{k:avg([M[n][s][k] for n in subset if M[n][s][k]!=None]) for k in keys} for s in steps}
save(O/'means.json',groups)
assoc={}
rng=np.random.default_rng(4321)
for k in ['mae','other','ego','object','event','edge','jitter','temporal','inside','cut','overlap']:
    x=np.array([[M[n][s]['loss'] for s in steps] for n in names])
    y=np.array([[M[n][s][k] for s in steps] for n in names],float)
    valid=np.isfinite(y).all(1)
    x=x[valid];y=y[valid]
    rho=np.array([spearmanr(a,b).statistic for a,b in zip(x,y)])
    rho=rho[np.isfinite(rho)]
    boot=rng.choice(rho,(10000,len(rho))).mean(1)
    assoc[k]=dict(n=len(rho),mean_rank_corr=float(rho.mean()),scene_bootstrap95=np.percentile(boot,[2.5,97.5]).tolist(),
                  across_means=float(spearmanr(x.mean(0),y.mean(0)).statistic),
                  across_routes={s:float(spearmanr(x[:,j],y[:,j]).statistic) for j,s in enumerate(steps)},
                  same_best=int((x.argmin(1)==y.argmin(1)).sum()),last_beats_selected=int((y[:,3]<y[:,1]).sum()))
save(O/'association.json',assoc)
fig,axs=plt.subplots(2,2,figsize=(9,6))
for ax,k in zip(axs.flat,['loss','mae','other','temporal']):
    for n in names:ax.plot(steps,[M[n][s][k] for s in steps],color='#98adba',alpha=.28)
    ax.plot(steps,[groups['all'][s][k] for s in steps],'o-',color='#006965',linewidth=2.5)
    ax.set_xticks(steps,labels=['0','2.7k','3.6k','7.2k'])
    ax.set_title(dict(loss='Diffusion loss',mae='Frame MAE',other='Other vehicle MAE',temporal='Temporal delta MAE')[k])
fig.tight_layout();fig.savefig(O/'validation.png',dpi=150)
for src in [R/'result.json',Path('runs/selection_monitor/execution.json')]:shutil.copy2(src,O/src.name)
(O/'resources.csv').write_text(Path('runs/selection_monitor/resources.csv').read_text())
# Sensitivity to omitting one validation route; no candidate promotion.
diagnostic={}
for k in ['loss','mae','other','temporal','cut']:
    winners=[min(steps,key=lambda s:np.mean([M[n][s][k] for n in names if n!=drop])) for drop in names]
    diagnostic[k]={s:winners.count(s) for s in steps}
for s in steps:
    pairs=[p for n in names for p in M[n][s]['pairs']]
    both=[M[n][s] for n in names if all(M[n][s][k] is not None for k in ['turning','slow'])]
    diagnostic[s]=dict(cut_worse=sum(a>b for i,a,b in pairs),pairs=len(pairs),
        paired_routes=len(both),turning=avg([v['turning'] for v in both]),slow=avg([v['slow'] for v in both]))
save(O/'sensitivity.json',diagnostic)
save(O/'hashes.json',{str(p):sha(p) for p in [*Path('work/scripts').glob('selection_*.py'),
    Path('work/scripts/g3_six_adapter.py'),Path('work/scripts/g3_controlled_v2.py'),
    Path('work/scripts/g3_gcd_common.py'),Path('runs/scale_large/result.json')]})
