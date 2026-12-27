"""Region definitions for checkpoint selection. No tuning or peeking at final holdouts."""
from pathlib import Path
import math

import numpy as np
import torch

from collect24 import read
from fit_data import to_device
from side.train_side import scores

GROUPS=('near_side','lead','far','rare')
RARE=('truck','bus','van','pickup','pedestrian','rider','motorcycle_rider')
PROTOCOL=dict(near_side='car, d<8 and abs(y)>2',lead='car, x>0, abs(y)<=2 and d<20',
              far='car, d>=20',rare=RARE,metric='mean of 4 group MAE + xy gradient MAE in 0..255',
              area='same-tick visible scripted instance, pixel weighted within group',
              guard='Town05 mean RGB MAE + horizontal gradient MAE <= 102% of parent on V3')


def classify(actor):
    if actor['category'] in RARE:
        return 4
    x,y,_=actor['bottom']
    d=math.hypot(x,y)
    if d>=20:
        return 3
    if x>0 and abs(y)<=2:
        return 2
    if d<8 and abs(y)>2:
        return 1
    return 0


def lookup(clip):
    dst=Path(clip['dst'])/'input'
    tags=np.zeros((100,4),'u1')
    for t in range(100):
        actors=read(dst/f'{t:03}.json')['actors']
        for i,actor in enumerate(actors[1:],2):
            tags[t,i]=classify(actor)
    return tags


def reduce_scores(row):
    if not row[1]:
        return None
    return dict(mae=row[0]/row[1],gradient=(row[2]+row[6])/max(1,row[3]+row[7]),
                edge_ratio=(row[4]+row[8])/max(1,row[5]+row[9]),pixels=int(row[1]))


@torch.inference_mode()
def regions(net,clips,batches):
    assert all(s['split']=='dev' for s in clips)
    net.eval()
    per_clip={}
    total=np.zeros((4,10))
    for j,(pair,inputs,target) in enumerate(batches):
        assert not pair
        clip=clips[j//25]
        start=j%25*4
        if start==0:
            history=None
            tags=lookup(clip)
            counts=torch.zeros((4,10),device='cuda',dtype=torch.float64)
        x=to_device(inputs)
        with torch.autocast('cuda',torch.bfloat16):
            rgb,_,history,_,_=net(x,history)
        pred=rgb.permute(0,2,3,1).float()*255
        truth=target[0].cuda(non_blocking=True).float()
        ids=target[1].cuda(non_blocking=True).long()
        keys=torch.from_numpy(tags[start:start+4]).cuda()
        pixels=keys[torch.arange(4,device='cuda')[:,None,None],ids]
        for k in np.unique(tags[start:start+4]):
            if k:
                counts[int(k)-1]+=scores(pred,truth,pixels==int(k))
        if start==96:
            values=counts.cpu().numpy()
            total+=values
            per_clip[clip['name']]={g:reduce_scores(v) for g,v in zip(GROUPS,values,strict=True)}
    net.train()
    assert len(per_clip)==len(clips)==10 and (total[:,1]>0).all(),total
    groups={g:reduce_scores(row) for g,row in zip(GROUPS,total,strict=True)}
    grade=float(np.mean([a['mae']+a['gradient'] for a in groups.values()]))
    assert math.isfinite(grade)
    return dict(clips=per_clip,groups=groups,score=grade)


def choose(rows):
    passing=[r for r in rows if r['eligible']]
    return min(passing,key=lambda row:(row['score'],row['epoch'])) if passing else None
