"""Training coverage only. Full semantic matrix plus independent raw fish color samples.

Projected pixels are candidates: a target-facing surface can still be hidden from a
fisheye. No camera label, target pixel or metric enters the network or static map.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from collect24 import read,digest,write
from diagnostics.geometry26 import MATCH
from expand.inputs import ASSETS,ExpandedClip
from geometry import F
from pair import project
from rebuild.codec import decode_rgb
from rebuild.replay import clips,checked
from rebuild.scene import survey_reader,SurveyClip

CLASSES=dict(MATCH,Pedestrian=(12,17),Rider=(13,20),Bicycle=(19,20),Motorcycle=(18,20),
             Bus=(16,2),Truck=(15,2))


def sample_index(name):
    return int(hashlib.sha256(name.encode()).hexdigest()[:10],16)%100


def optics(clip,t,arrays,mask,sem,fish,gt):
    z,_,c,ids,_,_=arrays
    sr,view=clip.snapshot(t)
    transform=np.linalg.inv(view@sr['ego'])
    # Deterministic phase of an 8 px lattice. Work entirely in pixel-centre coordinates.
    v,u=np.mgrid[(t%8):720:8,((t*3)%8):1280:8]
    good=z[v,u]>0
    u,v=u[good],v[good]
    d=z[v,u]
    rays=np.column_stack([(u+.5-640)/F,(v+.5-360)/F,np.ones_like(d)])
    xyz=(rays*d[:,None])@transform[:3,:3].T+transform[:3,3]
    candidates=np.zeros(len(d),bool)
    closest=np.zeros(len(d),bool)
    error=np.full(len(d),np.inf)
    fish_count=np.zeros(len(d),int)
    target=gt[v,u].astype('f4')
    for i,(projection,cam) in enumerate(zip(project(xyz,clip.rig),clip.rig['rig'],strict=True)):
        a,b,front=projection.T
        ok=(front>0)&(np.hypot(a-320,b-320)<319)
        candidates|=ok
        if not ok.any():
            continue
        j=np.flatnonzero(ok)
        x,y=a[j].astype(int),b[j].astype(int)
        eye=np.array([cam[1],-cam[2],cam[3]])
        depth=np.linalg.norm(xyz[j]-eye,axis=1)
        # Reject collisions with nearer projected samples from this same target view.
        # Occlusion by objects outside the target view remains unknown.
        nearest=np.full((640,640),np.inf)
        np.minimum.at(nearest,(y,x),depth)
        usable=depth<=nearest[y,x]+.10
        q=j[usable]
        closest[q]=True
        residual=np.abs(fish[i,y[usable],x[usable]].astype('f4')-target[q]).mean(1)
        first=fish_count[q]==0
        error[q[first]]=residual[first]
        fish_count[q]+=1
    counts=[]
    for label,(truth,tag) in CLASSES.items():
        aligned=(sem[v,u]==truth)&(c[v,u]==tag) if tag is not None else np.zeros(len(d),bool)
        chosen=aligned&closest
        counts.append([aligned.sum(),(candidates&aligned).sum(),chosen.sum(),fish_count[chosen].sum(),
                       error[chosen].sum()])
    objects=[]
    for k,actor in enumerate(sr['actors'][1:],2):
        x,y,_=actor['bottom']
        ok=(ids[v,u]==k)&(mask[v,u]==k)
        active=ok&closest
        objects.append([k,np.hypot(x,y),ok.sum(),active.sum(),fish_count[active].sum()])
    return np.array(counts),objects


def audit(out,folder):
    meta=read(folder/'sealed.json')
    specs=json.loads(checked(folder/'catalog.json',meta['catalog']))
    old=clips()
    assert specs[:452]==old
    records=read(Path('runs/s24r1/coverage.json'))['records']
    matrices=np.load('runs/s26geo05/pixels.npz')['new']
    reader=survey_reader(ASSETS)
    records_out=[]
    names=list(CLASSES)
    counts=np.zeros((len(names),5))
    routes=defaultdict(set)
    total=np.zeros((29,23),'i8')
    objects=[]
    for j,s in sorted(enumerate(specs),key=lambda item:item[1]['map']):
        if s['split']!='train':
            continue
        name=s['name']
        t=sample_index(name)
        dst,src=Path(s['dst']),Path(s['src'])
        if j>=452:
            clip=ExpandedClip(s)
            group=s['group']
            with np.load(dst/'coverage.npz') as data:
                cross=data['cross']
            fish=clip.fish(t)
            labels=json.loads(checked(dst/'supervision.json',s['labels']))
            gt=decode_rgb((src/f'{t:03}_gt.png').read_bytes(),(720,1280,3),labels[t]['gt'])
        else:
            clip=SurveyClip(s)
            group=records[name]['route'] if name in records else name
            cross=matrices[j]
            fish=np.load(src/f'{t:03}_fish.npy')
            gt=np.load(src/f'{t:03}_gt.npy')
        total+=cross
        for key,(truth,tag) in CLASSES.items():
            if cross[truth].sum()>0:
                routes[key].add(group)
        with np.load(dst/f'{t:03}.npz') as data:
            semantic,instance=data['semantic'],data['target']
        arrays=reader.read(clip,t)
        sampled,actors=optics(clip,t,arrays,instance,semantic,fish,gt)
        counts+=sampled
        records_out.append((name,group,t))
        objects.extend([[j,t,*row] for row in actors])
    reader.close()
    stats={}
    for key,obs in zip(names,counts,strict=True):
        truth,tag=CLASSES[key]
        n=int(total[truth].sum())
        match=int(total[truth,tag]) if tag else None
        drawn=int(total[:,tag].sum()) if tag else None
        stats[key]=dict(truth=n,routes=len(routes[key]),empty=int(total[truth,0]),same=match,drawn=drawn,
                        mismatch=drawn-match if tag else None,sampled=obs.tolist(),
                        fish_rgb_error=obs[-1]/obs[2] if obs[2] else None)
    assert total.sum()==len(records_out)*100*720*1280
    np.savez(out/'support.npz',cross=total,sampled=counts,objects=np.array(objects))
    write(out/'support.json',dict(summary=stats,frames=records_out,source=digest(Path(__file__)),
          seal=digest(folder/'sealed.json'),cache=digest(out/'support.npz'),
          columns=['aligned','projected','frontmost candidate','views','first camera RGB error sum']))


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
