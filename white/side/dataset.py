"""Seal only qualified supplemental clips. Replay complete old route groups."""
from collections import defaultdict
from pathlib import Path
import random

import numpy as np

from collect24 import read, digest
from coverage23 import overlap, trace
from prepare24 import verify_pair
from side.plan_side import BASE, BASE_HASH, SEED, TOWNS


def replay_blocks(clips,coverage):
    families = defaultdict(list)
    for clip in clips:
        if clip['split']=='train':
            families[coverage[clip['name']]['route']].append(clip['name'])
    assert len(families)==320 and sum(map(len,families.values()))==400
    groups = sorted(families.values())
    assert all(len(g) in [1,2] for g in groups)
    random.Random(SEED).shuffle(groups)
    blocks = [[] for _ in range(5)]
    for size in (2,1):
        for j,group in enumerate(g for g in groups if len(g)==size):
            blocks[j%5].extend(group)
    assert all(len(b)==len(set(b))==80 for b in blocks)
    return blocks


def check_route(town,points,old):
    if town not in TOWNS:
        raise ValueError('Held-out map')
    if town=='Town04' and np.linalg.norm(points-[285.,-210.],axis=1).min()<48:
        raise ValueError('Inside the parking evaluation area')
    high = max([0.]+[overlap(points,p) for p in old
               if np.linalg.norm(points[0]-p[0])<=len(points)+len(p)+4])
    if high>=.30:
        raise ValueError(('Route overlap',high))
    return high


def development(info,paths):
    # One broadside pass per side, maximizing distance from the other passes.
    # No RGB, predictions, vehicle visibility scores or target labels enter this decision.
    chosen = []
    for side in (-1,1):
        choices = {}
        for name,row in info.items():
            if row['map']!='Town04' or side*row['offset']<=0 or row['angle']<75:
                continue
            choices[name] = min(float(np.linalg.norm(paths[name][:,None]-path[None,:],axis=2).min())
                                for k,path in paths.items() if k!=name and info[k]['map']==row['map'])
        if not choices:
            raise ValueError('Need left and right independent development clips')
        chosen.append(max(sorted(choices),key=choices.get))
    return chosen


def supplement(dst,rig):
    raw = read(dst/'manifest.json')
    src = Path(raw['source'])
    assert src.name==dst.name
    check = verify_pair(src,dst,False)
    ref = read(src.parent/'rig.json')
    plan = read(src.parent/'plan.json')
    assert plan['name']==src.name and ref['rig']==rig and ref['map']==plan['town']
    assert ref['split']=='train' and ref['map'] in TOWNS
    for key in ['rig','inventory','markings','roads']:
        assert digest(src.parent/(key+'.json'))==raw[key]
    masks = read(dst/'supervision.json')
    inputs = read(dst/'inputs.json')
    assert len(masks)==len(inputs['frames'])==len(raw['frames'])==100
    poses,signals,times = [],[],[]
    side_count = pixels = 0
    for i,(row,item,m) in enumerate(zip(raw['frames'],inputs['frames'],masks,strict=True)):
        name = f'{i:03}'
        assert digest(dst/'input'/(name+'.npz'))==row['geometry']
        assert digest(dst/'input'/(name+'.json'))==item['sr_sha']
        assert digest(dst/(name+'.npz'))==m['mask']
        assert digest(src/(name+'_seg.npz'))==m['raw']
        assert digest(src/(name+'.json'))==row['source']
        sig = read(src/(name+'_ego2.json'))
        sr = read(dst/'input'/(name+'.json'))
        frame = read(src/(name+'.json'))
        assert sig['frame']==row['frame']==frame['frame']==sr['frame']
        assert frame['ns']==sr['ns']==row['ns']
        assert frame['exposure_ns']==[row['ns']]*4
        assert len(frame['ids'])==len(sr['actors'])==3 and m['pixels'][0]>0
        if i:
            assert times[-1][0]+1==row['frame'] and abs(row['ns']-times[-1][1]-10**8)<1000
        for k,actor in enumerate(sr['actors'][1:],1):
            x,y,_ = actor['bottom']
            if 70<=abs(np.degrees(np.arctan2(y,x)))<=100 and m['pixels'][k]>500:
                side_count += 1
                pixels += m['pixels'][k]
        signals.append([float(v or 0) for v in sig['state']]+sig['valid'])
        times.append([row['frame'],row['ns']])
        poses.append(frame['poses'][0])
    assert side_count>0,(dst,side_count)
    clip = dict(name=src.name,map=ref['map'],split='train',src=str(src),dst=str(dst),
                audit=check['audit'],labels=check['supervision'],times=times,signals=signals)
    record = dict(map=ref['map'],angle=plan['angle'],offset=plan['offset'],surface=plan['surface'],
                  visible_instances=side_count,side_pixels=pixels,plan=digest(src.parent/'plan.json'))
    return clip,record,trace(poses)


def seal(roots,base):
    assert digest(BASE)==BASE_HASH
    old = defaultdict(list)
    for c in base['clips']:
        if c['split']=='train':
            old[c['map']].append(trace([read(Path(c['src'])/f'{t:03}.json')['poses'][0] for t in range(100)]))
    clips,detail,paths = [],{},{}
    for root in roots:
        plan = read(root/'plan.json')
        assert plan['meta']['parent']==BASE_HASH
        assert all(digest(Path(p))==h for p,h in plan['source'].items())
        for audit in sorted((root/'pairs').glob('*/audit.json')):
            clip,row,pts = supplement(audit.parent,base['rig'])
            name,town = clip['name'],clip['map']
            assert name not in detail
            assert read(Path(clip['src']).parent/'plan.json') in plan['jobs'][town]
            row['max_overlap'] = check_route(town,pts,old[town])
            old[town].append(pts)
            clips.append(clip)
            detail[name],paths[name] = row,pts
    assert len(clips)==42
    held = development(detail,paths)
    for c in clips:
        if c['name'] in held:
            c['split'] = 'development'
    return clips,dict(detail=detail,development=held,training=40,clips=42,
                      batches={str(r):digest(r/'plan.json') for r in roots})
