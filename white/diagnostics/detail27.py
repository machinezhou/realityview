"""Post-selection car detail check. Only the evaluator sees these IDs and RGB targets."""
from collections import defaultdict
from pathlib import Path
import math
import sys

import numpy as np

from collect24 import digest, read, write


def detail(rgb, common):
    """Compare adjacent pixels strictly inside both target and SR silhouettes.

    RGB is a stack of uncompressed 8-bit frames, target first. A match requires
    the same location and sign, and at least half the reference contrast.
    This measures alignment and contrast together, not semantic correctness.
    """
    y,x=np.nonzero(common)
    matched=np.zeros(len(rgb)-1,'i8')
    n=0
    if len(y):
        box=np.s_[y.min():y.max()+1,x.min():x.max()+1]
        grey=np.stack([a[box].astype('i2').sum(-1,dtype='i2') for a in rgb])
        inside=common[box]
        for dim in (0,1):
            a=np.moveaxis(inside,dim,0)
            grad=np.diff(np.moveaxis(grey,dim+1,1),axis=1)
            chosen=a[1:]&a[:-1]&(abs(grad[0])>60)
            delta=grad[:,chosen]
            n+=delta.shape[1]
            matched+=np.sum(2*delta[1:]*np.sign(delta[0])>=abs(delta[0]),axis=1)
    return [int(len(y)),n,*matched.tolist()]


def observations(spec):
    src,dst=map(Path,(spec['src'],spec['dst']))
    assert digest(dst/'audit.json')==spec['audit']
    assert digest(dst/'inputs.json')==spec['input_sha']
    assert digest(src/'rig.json')==read(dst/'inputs.json')['rig']
    assert digest(dst/'coverage.npz')==read(dst/'audit.json')['coverage']
    fleet=read(src/'rig.json')['fleet']
    with np.load(dst/'coverage.npz') as f:
        for t,k,x,y,yaw,gt,drawn,common in f['observations']:
            actor=fleet[int(k)-1]
            if k==1 or actor['category'] in ('pedestrian','rider','motorcycle_rider'):
                continue
            d=math.hypot(x,y)
            band=int(d>=8)+int(d>=20)+int(d>=40)
            cell=(0 if y>2 else 2 if y< -2 else 1,band,math.floor(yaw/45+.5)%8)
            valid=common>(500 if band<2 else 0) and common*3>=gt+drawn
            yield (int(t),int(k)),cell,actor['model'],int(common),bool(valid)


def summarize(rows):
    counts=[sum(v) for v in zip(*(r['counts'] for r in rows))]
    if not counts:
        return dict(observations=0)
    common,n,p,c=counts
    return dict(observations=len(rows),clips=len({r['name'] for r in rows}),common=common,
                strong=n,parent=p,continued=c,per_frame_better=sum(r['counts'][3]>r['counts'][2] for r in rows),
                per_frame_worse=sum(r['counts'][3]<r['counts'][2] for r in rows))


def report(folder,comparison,out):
    result=read(comparison/'result.json')
    seal=read(folder/'sealed.json')
    assert digest(folder/'catalog.json')==result['catalog']==seal['catalog']
    assert digest(folder/'coverage.json')==seal['coverage']
    assert digest(Path(__file__))==result['detail_code']
    specs=[s for s in read(folder/'catalog.json') if 'input_sha' in s]
    groups=defaultdict(set)
    frames=defaultdict(int)
    for spec in specs:
        if spec['split']!='train':
            continue
        for _,cell,model,_,valid in observations(spec):
            if valid:
                for key in (cell,(*cell,model)):
                    groups[key].add(spec['group'])
                    frames[key]+=1
    assert all(frames[tuple(r[:3])]==r[-2] and len(groups[tuple(r[:3])])==r[-1]
               for r in read(folder/'coverage.json')['grid'])
    train=[[*k,frames[k],len(groups[k])] for k in sorted(frames) if len(k)==4 and frames[k]]
    rows=[]
    for spec in specs:
        if spec['split']!='blind':
            continue
        name=spec['name']
        path=comparison/(name+'.json')
        assert digest(path)==result['blind_records'][name]
        data=read(path)
        assert data['order']==['reference','parent','continued']
        for (t,k),cell,model,common,valid in observations(spec):
            counts=data['interior'][t].get(str(k),[0,0,0,0])
            assert counts[0]==common
            key=(*cell,model)
            rows.append(dict(name=name,t=t,instance=k,cell=cell,model=model,valid=valid,counts=counts,
                             routes=len(groups[cell]),frames=frames[cell],model_routes=len(groups[key]),
                             model_frames=frames[key]))
    near=[r for r in rows if r['valid'] and r['cell'][1]==0]
    matched=[r for r in near if r['model_frames']>=100 and r['model_routes']>=5]
    per_clip={s['name']:summarize([r for r in near if r['name']==s['name']])
              for s in specs if s['split']=='blind'}
    write(out/'detail.json',dict(catalog=result['catalog'],source=digest(Path(__file__)),
          comparison=digest(comparison/'result.json'),summary=summarize(near),same_model=summarize(matched),
          train_columns=['position','distance','yaw','model','qualified','routes'],train=train,
          clips=per_clip,columns=['common','strong','parent','continued'],observations=rows))


if __name__=='__main__':
    report(*map(Path,sys.argv[1:]))
