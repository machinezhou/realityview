"""Publish only aggregate CARLA evidence. Exclude all development, validation and blind clips."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from collect24 import read,digest,write
from expand.catalog import analyze,check


def ledger(root,out):
    seal=read(root/'sealed.json')
    assert seal['stage']=='full' and digest(root/'catalog.json')==seal['catalog']
    assert digest(root/'coverage.json')==seal['coverage']
    coverage=read(root/'coverage.json')
    check(coverage,'full')
    rows=[c for c in read(root/'catalog.json') if c['split']=='train' and 'input_sha' in c]
    assert len(rows)==520
    categories=Counter()
    layout=Counter()
    variants=Counter()
    weather=Counter()
    observations=[]
    targets=Counter()
    commands=Counter()
    occlusion=Counter()
    actors=Counter()
    for s in rows:
        src,dst=map(Path,[s['src'],s['dst']])
        job=read(src/'job.json')
        fleet=read(src/'rig.json')['fleet']
        weather[str(job['weather'][0])]+=1
        layout[job.get('layout',{}).get('type',s['kind'])]+=1
        if s['name']!=s['group']:
            variants[job['variant']]+=1
        with np.load(dst/'coverage.npz') as f:
            objects=f['observations']
        for i,a in enumerate(fleet,1):
            k=a['category'] if i>1 else 'ego'
            categories[k]+=1
            group=objects[objects[:,1]==i]
            assert len(group)==100
            targets[k]+=int(group[:,5].sum())
            if i>1:
                actors[a['model']]+=1
                occlusion['no_target_pixels']+=int((group[:,5]==0).sum())
                occlusion['under_501']+=int(((group[:,5]>0)&(group[:,5]<=500)).sum())
                occlusion['over_500']+=int((group[:,5]>500).sum())
            if k not in ('ego','pedestrian','rider','motorcycle_rider'):
                observations.append(group)
        for r in read(dst/'supervision.json'):
            for i,row in enumerate(r['optical']['actors'][1:],1):
                for key,state,request in zip('BLR',row['state'],r['optical']['request'][i],strict=True):
                    if request:
                        commands[key+'_requested']+=1
                    commands[key+('_unknown' if state is None else '_on' if state else '_off')]+=1
    data=np.concatenate(observations)
    dist=np.searchsorted([8.,20.,40.],np.hypot(data[:,2],data[:,3]),side='right')
    ranges=[analyze([data[dist==k]]) if (dist==k).any() else None for k in range(4)]
    grid=[r for r in coverage['grid'] if r[1]<3]
    hits=sum(r[-1]>=5 and r[-2]>=100 for r in grid)
    assert len(grid)==72 and coverage['cars']==analyze(observations)
    output=dict(catalog=seal['catalog'],source=digest(Path(__file__)),train=len(rows),towns=coverage['counts'],
                groups=coverage['train_groups'],variants=variants,types=categories,visible_pixels=targets,
                vehicles=coverage['models'],layout=layout,sun_altitude=weather,all_traffic_appearance=actors,
                traffic_optical=commands,traffic_pixel_ranges=occlusion,near_budget=coverage['near_budget'],
                other_cars=coverage['cars'],distance_bands_m=[0,8,20,40],bands=ranges,
                grid_columns=['side LCR','band','yaw / 45','truth','overlap','seen','qualified','routes'],
                grid=grid,met=hits)
    write(out/'ledger.json',output)
    print('grid',hits,'ranges',ranges,'ego',targets['ego'],'traffic',commands)


if __name__=='__main__':
    ledger(*map(Path,sys.argv[1:]))
