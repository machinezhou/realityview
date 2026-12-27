"""Verify sealed cohorts and coverage measurements, retaining every skipped attempt in its receipt."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys

import numpy as np

from collect24 import read,digest,write
from expand.inputs import ASSETS
from expand.plan import FIRST,TOTAL,SEED,TOWNS,SURVEY,HELD
from expand.roads import Registry
from rebuild.replay import CONFIG_SHA,checked,clips,require
from rebuild.scene import sources


def load_batch(folder):
    record=read(folder/'receipt.json')
    plan=json.loads(checked(folder/'plan.json',record['plan']))
    accepted={}
    jobs={}
    for src,hash_value in plan['batches'].items():
        root=Path(src)
        batch=json.loads(checked(root/'batch.json',hash_value))
        receipt=read(root/'receipt.json')
        require(receipt['batch']==hash_value and batch['meta']['config']==CONFIG_SHA,root)
        for job in batch['jobs']:
            name=job['name']
            require(name not in jobs and job['town'] in TOWNS,name)
            jobs[name]=job
            require(job==read(root/name/'job.json'),name)
            if name in record['passed']:
                accepted[name]=receipt['complete'][name]
    require(set(jobs)==set(record['passed'])|set(record['rejected']),'incomplete receipt')
    require(set(accepted)==set(record['passed']) and not set(accepted)&record['rejected'].keys(),folder)
    for name,sha in record['passed'].items():
        dst=folder/name
        spec=json.loads(checked(dst/'clip.json',sha))
        src=Path(spec['src'])
        audit=json.loads(checked(dst/'audit.json',spec['audit']))
        require(audit['raw']==accepted[name]==digest(src/'raw.json') and audit['frames']==100,name)
        require(audit['inputs']==spec['input_sha']==digest(dst/'inputs.json'),name)
        require(audit['labels']==spec['labels']==digest(dst/'supervision.json'),name)
        require(audit['sources']==sources() and digest(ASSETS/(spec['map']+'.json'))==audit['assets'],name)
        require(digest(dst/'coverage.npz')==audit['coverage'],name)
        require(jobs[name]==read(src/'job.json') and spec['name']==name and dst==Path(spec['dst']),name)
        require(spec['map']==jobs[name]['town'] and spec['split']==jobs[name]['split'],name)
        yield spec


def analyze(items):
    data=np.concatenate(items)
    t,k,x,y,yaw,gt,drawn,common=data.T
    valid=(common>500)&(common*3>=gt+drawn)
    near=np.hypot(x,y)<8
    return dict(observations=len(data),visible=int(gt.sum()),common=int(common.sum()),
                aligned=int(valid.sum()),near_valid=int((near&valid).sum()),near_common=int(common[near].sum()))


def group_coverage(items):
    groups=defaultdict(set)
    pixels=np.zeros((3,4,8,4),'i8')
    for name,data in items:
        for t,k,x,y,yaw,gt,drawn,common in data:
            d=int(np.searchsorted([8,20,40],np.hypot(x,y),side='right'))
            pos=0 if y>2 else 2 if y< -2 else 1
            key=(pos,d,int(np.floor(yaw/45+.5))%8)
            valid=(common>500 if d<2 else common>0) and common*3>=gt+drawn
            pixels[key]+=[int(gt),int(common),int(gt>0),int(valid)]
            if valid:
                groups[key].add(name)
    return [[*key,*pixels[key].tolist(),len(groups[key])] for key in np.ndindex(3,4,8)]


def summary(specs):
    registry={t:Registry(read(SURVEY/(t+'.json'))['previous']) for t in TOWNS}
    paths={}
    grouped={}
    grid=[]
    models=Counter()
    splits=defaultdict(Counter)
    near,allcars=[],[]
    counts=Counter()
    cross=np.zeros((29,23),'i8')
    for spec in specs:
        name,town,split,kind,group=[spec[k] for k in ('name','map','split','kind','group')]
        src=Path(spec['src'])
        job=read(src/'job.json')
        require(name not in paths and job['kind']==kind and split in ('train','dev','blind'),name)
        with np.load(Path(spec['dst'])/'coverage.npz') as f:
            data=f['observations']
            path=f['path']
            if split=='train':
                cross+=f['cross']
        require(town!='Town04' or np.linalg.norm(path-[285.,-210.],axis=1).min()>=48,name)
        if group in grouped:
            require(grouped[group]==(town,split) and split=='train',name)
            np.testing.assert_allclose(path,paths[group],atol=.0002,rtol=0)
        else:
            require(group==name and registry[town].free(path),('overlap',name))
            registry[town].add(path)
            grouped[group]=(town,split)
        paths[name]=path
        splits[split][kind]+=1
        if split!='train':
            continue
        counts[town]+=1
        fleet=read(src/'rig.json')['fleet']
        require(len(data)==100*len(fleet),name)
        for i,item in enumerate(fleet[1:],2):
            if item['category'] in ('pedestrian','rider','motorcycle_rider'):
                continue
            models[item['model']]+=1
            a=data[data[:,1]==i]
            allcars.append(a)
            grid.append((group,a))
            if kind in ('traffic','parking','change'):
                near.append(a)
    return dict(counts=counts,train_groups=sum(s=='train' for t,s in grouped.values()),
                splits=dict(splits),models=models,near_budget=analyze(near),cars=analyze(allcars),
                cross=cross.tolist(),grid=group_coverage(grid))


def check(c,stage):
    if stage=='pilot':
        require(c['splits']=={'train':FIRST},'pilot distribution')
        require(c['near_budget']['near_valid']>=2907 and c['near_budget']['near_common']>=38190000,c['near_budget'])
    if stage=='full':
        require(c['splits']=={'train':TOTAL,'dev':HELD,'blind':HELD},'split')
        require(c['train_groups']>=364 and len(c['models'])>=20,'variety')
        require(c['near_budget']['near_valid']>=38754 and c['near_budget']['near_common']>=509128771,c['near_budget'])
        require(c['cars']['visible']+196287699>=634582448,c['cars'])


def seal(out,stage,folders):
    specs=[s for f in folders for s in load_batch(f)]
    result=summary(specs)
    write(out/'coverage.json',result)
    print({k:v for k,v in result.items() if k not in ('cross','grid')},flush=True)
    check(result,stage)
    catalog=clips()+specs
    require(len(set(c['name'] for c in catalog))==len(catalog),'duplicate names')
    write(out/'catalog.json',catalog)
    write(out/'sealed.json',dict(stage=stage,config=CONFIG_SHA,seed=SEED,catalog=digest(out/'catalog.json'),
          receipts={str(f):digest(f/'receipt.json') for f in folders},coverage=digest(out/'coverage.json'),
          source=digest(Path(__file__))))
    print('PASS',len(catalog))


if __name__=='__main__':
    seal(Path(sys.argv[1]),sys.argv[2],list(map(Path,sys.argv[3:])))
