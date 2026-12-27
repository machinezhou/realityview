"""Decode the full playback catalog. Verify selection without acquiring a CUDA context."""
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np

from collect24 import digest,read,write
from diagnostics.side_report import video


def verify(stage):
    cfg=read(stage/'config.json')
    assert digest(Path(cfg['catalog']))==cfg['catalog_sha']
    result=read(stage/'result.json')
    assert result['config']==digest(stage/'config.json') and result['updates']==120000
    assert cfg['checkpoint']==digest(Path('runs/m25train01/best15.pt')) and cfg['seed']==4127
    assert all(digest(Path(p))==h for p,h in cfg['source'].items())
    history=[read(stage/f'eval{e}.json') for e in range(16,21)]
    assert history==result['history']
    base=read(stage/'baseline.json')
    for entry in [base,*history]:
        assert set(entry['dev']['groups'])=={'near_side','lead','far','rare'}
        score=float(np.mean([g['mae']+g['gradient'] for g in entry['dev']['groups'].values()]))
        assert np.isclose(score,entry['score']) and np.isfinite(score)
        assert entry['validation']['mae']+entry['validation']['gradient']==entry['guard']
        if entry is not base:
            assert entry['eligible']==(entry['guard']<=1.02*base['guard'])
    eligible=[e for e in history if e['eligible']]
    assert bool(eligible)==result['within_tolerance']
    if eligible:
        winner=min(eligible,key=lambda e:(e['score'],e['epoch']))
        assert result['best_epoch']==winner['epoch']
        assert digest(stage/f"best{winner['epoch']}.pt")==result['best_sha']
    assert digest(stage/'final.pt')==result['final_sha']==digest(stage/'epoch20.pt')
    return cfg,result


def plot(stage,result,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (stage/'curve.csv').open() as f:
        data=np.array([[float(row[k]) for k in ('step','total','grad','lr','time')] for row in csv.DictReader(f)])
    assert np.isfinite(data).all() and np.array_equal(data[:,0],np.arange(115001,235001))
    x,y,g,lr,t=data.T
    fig,axes=plt.subplots(1,3,figsize=(13.4,3.8),layout='constrained')
    axes[0].plot(x[199::200]/1000,y.reshape(-1,200).mean(1),lw=.9,color='#00645a')
    axes[0].set(title='Training loss · 200-step mean',xlabel='AdamW updates (thousands)')
    rows=[result['baseline'],*result['history']]
    for ax,key,title in zip(axes[1:],['guard','score'],['Town05 · RGB + horizontal gradient','Development · four equal groups']):
        v=[r[key] for r in rows]
        ax.plot(range(6),v,'o-',lw=1.6,markersize=4,color='#00645a')
        if key=='guard':
            ax.axhline(v[0]*1.02,ls='--',color='#a23d1c',label='102% limit')
        if result['best_epoch']:
            i=result['best_epoch']-15
            ax.scatter([i],[v[i]],s=62,c='#ed922b',zorder=5,label='Selected')
        ax.set(title=title,xlabel='Continuation round')
        ax.set_xticks(range(6),['Parent',1,2,3,4,5])
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=.16)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'curve.png',dpi=155)
    plt.close(fig)
    return dict(first=float(y[:500].mean()),last=float(y[-500:].mean()),median_step=float(np.median(np.diff(t))),
                lr=[float(lr[0]),float(lr[-1])],grad_peak=float(g.max()))


def report(stage,out):
    cfg,result=verify(stage)
    catalog=read(Path(cfg['catalog']))
    assert len(catalog)==992
    roles=['best','final'] if result['within_tolerance'] else ['final']
    index={}
    for s in catalog:
        name=s['name']
        key=s['split'] if s['split']!='train' else ('added' if 'input_sha' in s else 'original')
        index.setdefault(key,[]).append(name)
    totals={}
    files=[]
    for role in roles:
        scores=result[role]
        assert set(scores)=={s['name'] for s in catalog}
        totals[role]={key:{metric:float(np.mean([scores[n][metric] for n in names]))
                         for metric in scores[names[0]]} for key,names in index.items()}
        files.extend(stage/role/(name+'.mp4') for name in scores)
    with ThreadPoolExecutor(max_workers=5) as pool:
        records=dict(pool.map(video,files))
    assert len(records)==len(files)
    write(out/'videos.json',records)
    with (stage/'resources.csv').open() as f:
        samples=list(csv.DictReader(f))
    peak={k:int(max(int(s[k]) for s in samples if s[k])) for k in ('gpu_used_mib','gpu_temp_c')}
    peak['min_available_kib']=min(int(s['system_available_kib']) for s in samples)
    peak['bytes']=int(subprocess.check_output(['du','-sB1',str(stage)]).split()[0])
    write(out/'report.json',dict(roles=roles,clips={k:len(v) for k,v in index.items()},
          totals=totals,videos=len(records),evidence=digest(out/'videos.json'),curve=plot(stage,result,out),
          resources=peak,source=digest(Path(__file__)),result=digest(stage/'result.json')))


if __name__=='__main__':
    report(*map(Path,sys.argv[1:]))
