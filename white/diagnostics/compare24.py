"""Additional offline metrics on 410 clips. Both M weights use the corrected grids."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from collect24 import ROOT,guard,digest,read,write
from fit_data import to_device
from fit_review import write_video
from gen_trial import model
from multi_train import loader
from overfit import pixels,truth

BASE = Path('runs/m23train')
NEW = Path('runs/m24train01')
REVIEW = {'city','occlusion','cross_right','m2r04_missing'}


def curves(out,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    values = defaultdict(list)
    with (NEW/'curve.csv').open() as f:
        for r in csv.DictReader(f):
            values[int(r['epoch'])].append([float(r[k]) for k in ['step','total','mae','lr','time']])
    fig,axes = plt.subplots(1,3,figsize=(13,4.1),layout='constrained')
    xs,ys = [],[]
    stats = []
    for epoch,samples in values.items():
        rows = np.asarray(samples)
        assert rows.shape==(10000,5) and np.isfinite(rows).all()
        assert np.all(rows[:,0]==np.arange(1,10001)+10000*(epoch-1))
        xs.extend((rows[99::100,0]/10000).tolist())
        ys.extend(rows[:,1].reshape(-1,100).mean(1).tolist())
        stats.append(dict(epoch=epoch,mean_total=float(rows[:,1].mean()),
                     mean_rgb=float(rows[:,2].mean()*255),median_step_s=float(np.median(np.diff(rows[:,4]))),
                     lr=float(rows[-1,3])))
    axes[0].plot(xs,ys,color='#065e63')
    axes[0].set_title('Training loss · 100-step mean')
    for split,c in [('train','#167279'),('validation','#c45224')]:
        x = [e['epoch'] for e in result['history']]
        for ax,fields in zip(axes[1:],[['mae'],['mae','gradient']]):
            y = [sum(e[split][k] for k in fields) for e in result['history']]
            ax.plot(x,y,'o-',color=c,label='Fixed train sample' if split=='train' else 'Town05')
            ax.axvline(result['best_epoch'],color='#8c99a3',ls=':',zorder=-1)
    axes[1].set_title('RGB MAE · 0–255')
    axes[2].set_title('RGB + gradient MAE')
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'curve.png',dpi=150)
    plt.close(fig)
    write(out/'epochs.json',stats)


def measures(rgb,gt,grid,valid,instance,line,lamp,sem,prev):
    err = (rgb-gt)*255
    diff = err.abs().mean(1)
    bg = (sem==3)|(sem==9)
    dx = rgb.mean(1).diff(dim=2)*255
    ref = gt.mean(1).diff(dim=2)*255
    mask = bg[:,:,:-1]&bg[:,:,1:]
    strong = mask & (ref.abs()>20)
    flat = mask & (ref.abs()<5)
    # Compare prediction errors for the same surface, including across window boundaries.
    history = torch.cat([err,instance[:,None].float(),lamp[:,None].float()],1)
    start = int(prev is None)
    last = history[:-1] if prev is None else torch.cat([prev,history[:-1]])
    warped = F.grid_sample(last,grid[start:],align_corners=False)
    keep = valid[start:] & ((warped[:,3]-instance[start:]).abs()<.01)
    light = F.max_pool2d(lamp[:,None].float(),11,1,5)[:,0]
    keep &= (light[start:]==0)&(warped[:,4]==0)
    d = (warped[:,:3]-err[start:]).abs().mean(1)
    counts = dict(rgb=diff.sum(),pixels=diff.numel(),bg=(diff*bg).sum(),bg_pixels=bg.sum(),
        signed=(dx*ref.sign()*strong).sum(),edge=(ref.abs()*strong).sum(),
        extra=((dx.abs()>20)&flat).sum(),flat=flat.sum(),
        motion=(d*keep).sum(),valid=keep.sum())
    for key,region in [('car',instance>0),('lead',instance==2),('line',line),('lamp',lamp)]:
        counts[key]=(diff*region).sum()
        counts[key+'_pixels']=region.sum()
    return {k:float(v) if isinstance(v,int) else v.double() for k,v in counts.items()},history[-1:]


def ratios(counts):
    keys = [('rgb','pixels'),('bg','bg_pixels'),('signed','edge'),('extra','flat'),('motion','valid')]
    keys.extend((k,k+'_pixels') for k in ['car','lead','line','lamp'])
    return {key:counts[key]/counts[n] if counts[n] else None for key,n in keys}


def summary(records):
    result = {}
    for split in ['common','added','validation']:
        rows = [v for v in records.values() if v['group']==split]
        item = dict(clips=len(rows))
        for tag in ['m23','m24']:
            if tag not in rows[0]:
                continue
            counts = [r[tag] for r in rows]
            item[tag] = ratios({k:sum(c[k] for c in counts) for k in counts[0]})
            item[tag]['clipwise'] = {k:float(np.mean(v)) if v else None for k in ratios(counts[0])
                if (v:=[m for c in counts if (m:=ratios(c)[k]) is not None])}
        result[split] = item
    return result


def checkpoint(folder,rig):
    result = read(folder/'result.json')
    path = folder/f"best{result['best_epoch']}.pt"
    assert digest(path)==result['best_sha']
    net = model(rig,'full',48)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['net'],strict=True)
    return net.eval().requires_grad_(False),result


@torch.inference_mode()
def run(out):
    assert read(out/'execution.json')['kind']=='model'
    guard(18_000_000_000)
    torch.set_num_threads(2)
    torch.manual_seed(4127)
    cfg,old = [read(p/'config.json') for p in (NEW,BASE)]
    assert cfg['rig']==old['rig'] and cfg['clips'][:110]==old['clips']
    assert cfg['parameters']==old['parameters']==21060913
    assert cfg['seed']==old['seed']==4127 and cfg['init']=='random'
    assert cfg['prepared']==digest(ROOT/'prepared.json')
    assert all(digest(Path(f))==v for f,v in cfg['source'].items())
    m23,baseline = checkpoint(BASE,cfg['rig'])
    m24,trained = checkpoint(NEW,cfg['rig'])
    assert baseline['best_epoch']==15
    curves(out,trained)
    prior = read(Path('runs/coord_eval01/results.json'))['rows']
    clips = cfg['clips']
    write(out/'config.json',dict(config=[digest(p/'config.json') for p in (BASE,NEW)],
          weights=[baseline['best_sha'],trained['best_sha']],source=digest(Path(__file__)),
          seed=4127,inputs=cfg['prepared'],reference=digest(Path('runs/coord_eval01/results.json'))))
    results = {}
    for j,(paired,inputs,target) in enumerate(loader(clips,3)):
        assert not paired
        idx,step = divmod(j,25)
        clip = clips[idx]
        name = clip['name']
        validation = clip['split']=='validation'
        group = 'validation' if validation else ('common' if idx<110 else 'added')
        nets = {'m23':m23,'m24':m24} if idx<110 else {'m24':m24}
        review = validation or name in REVIEW
        if step==0:
            history,prev = {},{}
            totals = {tag:defaultdict(float) for tag in nets}
            changes = {tag:defaultdict(float) for tag in nets}
            if review:
                video=write_video(out,name,'3840x720')
        x = to_device(inputs)
        predictions = {}
        with torch.autocast('cuda',torch.bfloat16):
            for tag,net in nets.items():
                rgb,_,history[tag],grid,valid = net(x,history.get(tag))
                predictions[tag]=rgb
                if validation:
                    # Independent zero-image recurrence. Reset test uses one step at a time.
                    no_fish,_,history[tag+'blank'],_,_=net([torch.zeros_like(x[0]),*x[1:]],
                                                            history.get(tag+'blank'))
                    reset = torch.cat([net([a[t:t+1] for a in x])[0] for t in range(4)])
                    for key,perturbed in [('blank',no_fish),('reset',reset)]:
                        changes[tag][key] += (perturbed-rgb).abs().mean()*255/25
        # No target used above. GT regions, motion checks and videos are evaluation only.
        gt = truth([target[0].cuda()])
        instance,line,bits,sem = [a.cuda() for a in target[1:]]
        for tag,rgb in predictions.items():
            counts,prev[tag]=measures(rgb,gt,grid,valid,instance,line,bits>0,sem,prev.get(tag))
            for k,v in counts.items():
                totals[tag][k]+=v
        if review:
            stack=pixels(torch.cat([gt,predictions['m23'],predictions['m24']],3))
            video.stdin.write(stack.tobytes())
            if step in [7,8,11,12,14,21,22]:
                np.save(out/f'{name}_{step:02}.npy',stack)
        if step==24:
            if review:
                video.stdin.close()
                assert video.wait()==0
            row = dict(group=group,interventions={t:{k:float(v) for k,v in c.items()} for t,c in changes.items()})
            for tag in nets:
                counts={k:float(v) for k,v in totals[tag].items()}
                row[tag]=counts
                expected=trained['best'][name] if tag=='m24' else prior[name]['data']['m_both']
                assert abs(ratios(counts)['rgb']-expected['mae'])<.005,(tag,name)
            results[name]=row
            write(out/(name+'.json'),row)
    assert len(results)==410
    write(out/'summary.json',dict(summary=summary(results),rows=results,peak=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    run(Path(sys.argv[1]))
