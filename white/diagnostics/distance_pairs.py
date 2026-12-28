"""Paired near/far comparison. Do not infer a common distance law from pooled pixels."""
import argparse
from pathlib import Path

import numpy as np
import torch

from collect24 import digest, guard, read, write
from diagnostics.compare24 import checkpoint
from diagnostics.side_validation import verify
from fit_data import to_device
from multi_train import loader
from overfit import pixels
from temporal import target_rays

STAGE = Path('runs/m25train01')


def count_edges(x, y, mask, road):
    # x, y are mean RGB on the 0..255 scale. Markings use transitions to road only.
    rows = []
    for dim in (1,2):
        def ends(field):
            return field.narrow(dim,0,field.size(dim)-1), field.narrow(dim,1,field.size(dim)-1)
        a,b = ends(mask)
        valid = a&b
        if road is not None:
            l,r = ends(road)
            valid = (a&r)|(b&l)
        dx,dy = x.diff(dim=dim),y.diff(dim=dim)
        strong = valid&(dy.abs()>20)
        rows.append(torch.stack([t.sum((1,2)) for t in (
            strong, strong*dy.abs(), strong*dx*dy.sign(),valid*dy.abs(),valid*dx.abs())],1))
    return sum(rows)


def basic(v):
    return dict(positive=int((v>0).sum()),reverse=int((v<0).sum()),tie=int((v==0).sum()),
                eligible=len(v),median=float(np.median(v)) if len(v) else None)


def summarize(pairs, floor):
    # Each pair = one frame, one semantic type, at least floor eligible edges at BOTH ranges.
    j = (pairs[:,:,0]>=floor).all(1)
    near,far = pairs[j].transpose(1,0,2)
    return dict(total=len(pairs),excluded=int((~j).sum()),
        aligned=basic(near[:,2]/near[:,1]-far[:,2]/far[:,1]),
        contrast=basic(near[:,4]/near[:,3]-far[:,4]/far[:,3]))


@torch.inference_mode()
def run(src,out):
    guard(200_000_000)
    assert read(out/'execution.json')['kind']=='model'
    torch.set_num_threads(2)
    torch.manual_seed(4127)
    plan,prev = read(src/'plan.json'),read(src/'report.json')
    assert prev['plan']==digest(src/'plan.json') and read(src/'execution.json')['exit_code']==0
    assert plan['base']==digest(STAGE/'config.json') and plan['distances']==[0,15,30,60]
    cfg = read(STAGE/'config.json')
    assert cfg['torch']==torch.__version__ and all(digest(Path(k))==v for k,v in cfg['source'].items())
    clips = [c for c in plan['clips'] if c['split']=='validation']
    assert len(clips)==3
    for c in clips:
        verify(c)
    net,metadata = checkpoint(STAGE,cfg['rig'])
    assert metadata['best_sha']==plan['weights']
    write(out/'plan.json',dict(source=digest(Path(__file__)),baseline=digest(src/'report.json'),
        weights=plan['weights'],seed=4127,updates=0,order=['strong','reference','signed','ref_all','pred_all'],
        bins=[[0,15],[30,60]],minimum=100,sensitivity=[10,30,300],types=['building','vegetation','marking']))
    rays = target_rays(1).cuda()
    scores = {}
    for j,(paired,inputs,targets) in enumerate(loader(clips,2)):
        assert not paired
        idx,k = divmod(j,25)
        name = clips[idx]['name']
        if k==0:
            history = None
            part = {s:[] for s in ('building','vegetation','marking')}
        with torch.autocast('cuda',torch.bfloat16):
            rgb,_,history,_,_=net(to_device(inputs),history)
        if k==14:
            assert np.array_equal(pixels(rgb),np.load(src/(name+'.npy'),mmap_mode='r')[0])
        depths=[]
        for t in range(k*4,k*4+4):
            path = Path('runs/trace_depth01')/name/f'{t:03}.npz'
            assert digest(path)==prev['clips'][name]['depth'][t]
            with np.load(path) as db:
                depths.append(db['target'].astype('f4'))
        z = torch.from_numpy(np.stack(depths)).cuda()*.01
        d = torch.hypot(rays[0]*z-8,rays[1]*z)
        sem = targets[4].cuda()
        x = rgb.mean(1)*255
        y = targets[0].cuda().float().mean(3)
        for title,code in [('building',3),('vegetation',9),('marking',24)]:
            records = []
            for lo,hi in [(0,15),(30,60)]:
                area = (d>=lo)&(d<hi)&(z>0)&(z<655.35)
                road = area&(sem==1) if code==24 else None
                records.append(count_edges(x,y,area&(sem==code),road))
            part[title].append(torch.stack(records,1))
        if k==24:
            scores[name] = {key:torch.cat(v).cpu().numpy().astype('f8') for key,v in part.items()}
            for key in ('building','vegetation'):
                for b,zone in enumerate(('near','far')):
                    ref=prev['clips'][name]['sums'][key+'_'+zone]
                    val=scores[name][key].sum(0)[b]
                    assert val[0]==ref['edges'] and abs(val[2]-ref['signed'][0])<5.
    np.savez(out/'pairs.npz',**{n+'_'+k:v for n,c in scores.items() for k,v in c.items()})
    sets = dict(scores)
    sets['combined']={k:np.concatenate([v[k] for v in scores.values()]) for k in part}
    result = {}
    for name,c in sets.items():
        c['background']=np.concatenate([c['building'],c['vegetation']])
        result[name] = {k:{str(n):summarize(v,n) for n in [10,30,100,300]} for k,v in c.items()}
    write(out/'report.json',dict(plan=digest(out/'plan.json'),counts=digest(out/'pairs.npz'),results=result))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(args.source,args.out)
