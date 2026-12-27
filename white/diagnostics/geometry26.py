"""Score the new input geometry after rasterization. Never train or optimize a model."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import argparse
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from rebuild.replay import CONFIG_SHA, checked, clips, digest, require
from rebuild.scene import SurveyClip, survey_reader, sources
from diagnostics.visibility26 import observations, publish
from scenery import PALETTE

PALETTE3 = np.vstack([PALETTE,[[224,175,152],[165,155,91],[140,125,91],[97,114,163],
                               [113,80,102],[239,112,94],[240,125,35],[230,80,35],
                               [210,64,43],[84,142,208],[102,94,84]]]).astype('u1')
MATCH = {'Sidewalks':(2,12),'Vegetation':(9,7),'GuardRail':(28,10),'Buildings':(3,3),
         'Walls':(4,8),'Fences':(5,9),'TrafficLight':(7,5),'Signs':(8,6),'Terrain':(10,13),
         'Roads':(1,1),'Sky':(11,None),'Car':(14,2),'Bridge':(26,15),'Ground':(25,14)}


def report(m):
    data = {}
    for name,(gt,k) in MATCH.items():
        den = int(m[gt].sum())
        if not den:
            continue
        row = dict(total=den,empty=float(m[gt,0]/den))
        if k is not None and k<m.shape[1]:
            correct = int(m[gt,k])
            predicted = int(m[:,k].sum())
            row.update(recall=correct/den,precision=correct/max(1,predicted),
                       iou=correct/(den+predicted-correct))
        data[name] = row
    return data


def score(clip,t,arrays,labels,old,example):
    z,n,c,k,m,a = arrays
    require(c.max()<len(PALETTE3) and np.isfinite(z).all(),(clip.root,t))
    require(np.array_equal(c>0,z>0) and np.array_equal(c>0,(a[:,:,3]&1)>0),('valid',clip.root,t))
    require(not np.any((k==1)&(c!=2)),('ego',clip.root,t))
    if t==0:
        require(not np.any(a[:,:,3]&2),'history leakage')
    if t in (0,25,50,75,99):
        require(np.isfinite(m).all() and np.isfinite(n).all(),'nonfinite geometry')
        require(not np.any((a[:,:,0]>0)&(c!=2)),'lamp leakage')
        require(not np.any(m[(a[:,:,3]&2)==0]),'invalid motion')
    with np.load(io.BytesIO(checked(clip.root/f'{t:03}.npz',labels[t]['mask']))) as f:
        semantic = f['semantic']
        instance = f['target']
    if example is not None:
        rgb = np.load(clip.src/f'{t:03}_gt.npy')
        frames = [rgb,PALETTE3[c]]
        if clip.path(t).exists():
            with np.load(clip.path(t)) as g:
                frames.insert(1,PALETTE[g['semantic']])
        Image.fromarray(np.hstack(frames)).save(example)
    def matrix(pred):
        return np.bincount((semantic.astype('u2')*len(PALETTE3)+pred).ravel(),
                           minlength=29*len(PALETTE3)).reshape(29,-1)
    base = None
    if old:
        with np.load(clip.path(t)) as g:
            base = matrix(g['semantic'])
    compare = np.array([((k==1)&(instance==1)).sum(),((k==1)|(instance==1)).sum(),
                        ((k==instance)&(instance>1)).sum(),(instance>1).sum(),
                        (k==1).sum(),(instance==1).sum()])
    objects = observations(clip,t,k,instance,labels[t]) if clip.spec['split']=='train' else []
    return matrix(c),base,compare,digest(c.tobytes()),objects


def audit(out,assets,sample):
    started = time.monotonic()
    cfg = clips()
    old = Path('runs/trainClassCoverage01')
    plan = json.loads((old/'plan.json').read_bytes())
    baseline = np.load(old/'coverage.npz')['cross']
    require(plan['clips']==[[s[k] for k in ('name','map','labels','audit')] for s in cfg
                            if s['split']=='train'],'different population')
    old_train = {s[0]:m for s,m in zip(plan['clips'],baseline,strict=True)}
    code = sources()
    reader = survey_reader(assets)
    matrix = np.zeros((len(cfg),29,len(PALETTE3)),np.int64)
    previous = np.zeros_like(matrix)
    stats = np.zeros((len(cfg),6),np.int64)
    frames = {}
    examples = set()
    rows = []
    records = []
    def finish(index,job):
        result,ref,counts,sha,objects = job.result()
        records.extend([[index,*row] for row in objects])
        matrix[index] += result
        if ref is not None:
            previous[index] += ref
        stats[index] += counts
        rows.append(sha)

    with ThreadPoolExecutor(max_workers=5) as pool:
        for index,s in sorted(enumerate(cfg),key=lambda p:(p[1]['map'],p[1]['name'])):
            if sample and index%10!=0 and s['split']=='train':
                continue
            clip = SurveyClip(s)
            labels = json.loads(checked(clip.root/'supervision.json',s['labels']))
            need_old = sample or s['split']!='train'
            if not need_old:
                previous[index,:,:12] = old_train[s['name']]
            key = (s['map'],s['split'])
            save = key not in examples
            examples.add(key)
            rows = []
            jobs = deque()
            for t in ([24,25,26,75] if sample else range(100)):
                arrays = reader.read(clip,t)
                path = out/(s['name']+f'-{t:03}.png') if save and 24<=t<=26 else None
                jobs.append(pool.submit(score,clip,t,arrays,labels,need_old,path))
                if len(jobs)>9:
                    finish(index,jobs.popleft())
            while jobs:
                finish(index,jobs.popleft())
            require(np.array_equal(previous[index].sum(1),matrix[index].sum(1)),s['name'])
            frames[s['name']] = rows
    reader.close()
    require(sources()==code,'source changed')
    with (out/'pixels.npz').open('xb') as f:
        np.savez(f,new=matrix,old=previous,stats=stats)
    with (out/'rt2.json').open('x') as f:
        json.dump(frames,f)
    info = dict(config=CONFIG_SHA,code=code,diagnostic=digest(Path(__file__).read_bytes()),
                baseline=digest((old/'coverage.npz').read_bytes()),assets=str(assets),
                rt2=digest((out/'rt2.json').read_bytes()),measurement=digest((out/'pixels.npz').read_bytes()),
                sample=sample,elapsed=time.monotonic()-started)
    for group in ('train','validation','development'):
        ids = [i for i,s in enumerate(cfg) if s['split']==group]
        a,b,c,d,e,f = stats[ids].sum(0)
        info[group] = dict(frames=int(matrix[ids].sum()//921600),ego_iou=float(a/b),
                           other_instance_recall=float(c/max(1,d)),
                           old=report(previous[ids].sum(0)[:,:12]),new=report(matrix[ids].sum(0)))
    if not sample:
        publish(out,info,cfg,records)
    with (out/'metrics.json').open('x') as f:
        json.dump(info,f,indent=2)
    print('PASS',len(frames),info['elapsed'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('assets',type=Path)
    p.add_argument('--sample',action='store_true')
    args = p.parse_args()
    audit(args.out,args.assets,args.sample)
