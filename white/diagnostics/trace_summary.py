"""Reproduce grouped readouts. Only consumes recorded offline measurements."""
import json
from pathlib import Path
from collections import Counter
import numpy as np

def read(p):return json.loads(p.read_text())
def aggregate(size,clips,root):
    r=Counter()
    for n in clips:r.update(read(Path(root,size+'_'+n+'.json')))
    return r
def layer(size,clips):
    d=aggregate(size,clips,'runs/trace_layers02')
    res={}
    for obj in ('environment','building','lead','road','coarse'):
        a={k.split('.')[1]:v for k,v in d.items() if k.startswith(obj+'.')}
        res[obj]={k:round(x/a['num'],5) for k,x in a.items()}
        res[obj]['num']=int(a['num'])
        if 'all' in a:res[obj]['all']=int(a['all']);res[obj]['fraction_visible']=round(a['num']/a['all'],5)
    for region in ('all','hit','aligned','strict','evidence','px1','px4','px8'):
        res[region]={k:round(d[region+'.'+k]/max(d[region+'.gt'],1),5) for k in ('oracle','raw','mixed','out','ref')}
        res[region]['n']=int(d[region+'.edges'])
    hist={}
    for n in clips:
        with np.load(Path('runs/trace_layers02',size+'_'+n+'.npz')) as a:
            for k in a.files:hist[k]=hist.get(k,0)+a[k].astype(float)
    res['auc']={k:round(float((b*(a.cumsum()-.5*a)).sum()/max(a.sum()*b.sum(),1)),5) for k,(a,b) in hist.items()}
    return res

def tail(size,clips,shift=False):
    d=aggregate(size,clips,'runs/trace_shift01' if shift else 'runs/trace_tail01')
    r={'gate':d['gate']/d['count'],'peak_gt':d['gt_peak']/d['count'],'count':d['count'],
       'power':[] if shift else [round(d['energy'+str(j)]/d['energy5'],4) for j in range(6)]}
    for tag in ('clean','zero','half','mono','pass_band') if shift else ('clean','blur','fixed_gate','boost','mute'):
        r[tag]=dict(edge=d[tag+'.signed']/d['target'],mae=d[tag+'.mae']/len(clips)/100,
            false=d[tag+'.false']/len(clips)/100,peak=d[tag+'.peak']/d['count'],strong=d[tag+'.strong']/d[tag+'.den'])
    return r
def inputs(size):
    data=read(Path('runs/trace_inputs01',size+'.json'))
    val=[v for k,v in data.items() if k.startswith(('m5','val'))]
    assert len(val)==10 and len(data)==15
    return {t:{k:float(np.mean([v[t][k] for v in val])) for k in val[0][t]} for t in val[0]}
if __name__=='__main__':
    splits={'val':['validation','valcurve','m5r02'],'train':['city','cross']}
    out={}
    for size in ['s','m']:
        out[size]=dict(inputs=inputs(size))
        for group,clips in splits.items():
            out[size][group]=dict(layer=layer(size,clips),tail=tail(size,clips),shift=tail(size,clips,True))
    Path('runs/trace_review/summary.json').write_text(json.dumps(out,indent=2))
