"""Assign remaining yaw and side slots from accepted training instances, never holdouts."""
from pathlib import Path

import numpy as np

from collect24 import digest,read,write
from expand.catalog import group_coverage,load_batch


def observed(roots):
    items=[]
    for name,h in roots.items():
        folder=Path(name)
        assert digest(folder/'receipt.json')==h
        for spec in load_batch(folder):
            if spec['split']!='train' or spec['kind']=='vru':
                continue
            with np.load(Path(spec['dst'])/'coverage.npz') as data:
                rows=data['observations']
                items.append((spec['group'],rows[rows[:,1]>1]))
    prior=group_coverage(items)
    balance=np.zeros((3,4,8,2),dtype='i8')
    for side,distance,angle,_,_,_,frames,routes in prior:
        balance[side,distance,angle]=[frames,routes]
    return balance


def priority(balance,cell):
    frames,routes=balance[cell]
    return (min(1.,routes/5.)+min(1.,frames/100.),routes,frames)


def allocate(balance,tasks):
    # Project one contribution per independent route. Variants never add routes.
    for job in tasks:
        layout=job.get('layout')
        if (job['kind']=='traffic' and job['split']=='train' and
                (balance[1,1,0,1]<7 or balance[1,1,0,0]<150)):
            job['layout']=dict(type='follow')
            balance[1,1,0]+=[42,1]
            continue
        if not layout or job['split']!='train':
            continue
        if layout['type']=='distant':
            pair=[]
            previous=None
            for _ in range(2):
                cells=[(p,2,yaw) for p in range(3) if p!=previous for yaw in range(8)]
                best=min(cells,key=lambda c:priority(balance,c))
                side,_,yaw=best
                pair.append([side-1,(-yaw*45)%360])
                previous=side
                balance[best]+=[70,1]
            layout['cells']=pair
        elif layout['type']=='cross':
            def central(k):
                near=priority(balance,(1,0,k))
                middle=priority(balance,(1,1,k))
                return min(near[0],middle[0]),near[0]+middle[0],near[1]+middle[1],near[2]
            yaw=min(range(1,8),key=central)
            layout.update(yaw=(-yaw*45+180)%360-180,end_gap=5.65 if yaw==4 else 6.05)
            balance[1,0,yaw]+=[14 if yaw==4 else 17,1]
            balance[1,1,yaw]+=[30,1]
        elif layout['type']=='park':
            def edge(p,k):
                near=priority(balance,(p,0,k))
                middle=priority(balance,(p,1,k))
                return min(near[0],middle[0]),near[0]+middle[0],near[1]+middle[1],near[2]
            side,first=min([(p,k) for p in (0,2) for k in range(8)],key=lambda t:edge(*t))
            second=min([k for k in range(8) if k!=first],key=lambda k:edge(side,k))
            job['preferred_sign']=side-1
            layout['yaws']=[(-k*45)%360 for k in (first,second)]
            for k in (first,second):
                balance[side,0,k]+=[50,1]
                balance[side,1,k]+=[23,1]


def rebalance(request,folder):
    if not request.get('references') or not any(t.get('layout') for t in request['tasks']):
        return
    balance=observed(request['references'])
    write(folder/'observed.json',dict(source=digest(Path(__file__)),counts=balance.tolist(),
          axes=['left / centre / right','near / mid / far / beyond','yaw in 45 degrees','count / groups']))
    allocate(balance,request['tasks'])
