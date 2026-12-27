"""Supervision only. Resolve the simulator's instance codes using same-frame 3D boxes."""
import io
import json
import numpy as np

from collect23 import models
from collect24 import digest
from geometry import F
from lamp_visibility import evaluate
from pair import RouteRejected
from rebuild.replay import checked


def associate(sem,code,depth,poses,rig):
    v,u=np.nonzero(code)
    keys=code[v,u]
    d=depth[v,u]*.001
    rays=np.column_stack([d,(u+.5-640)*d/F,(360-v-.5)*d/F])
    camera=poses[0]@rig['sensors']['target'][0]
    points=rays@camera[:3,:3].T+camera[:3,3]
    # Sample each connected ID independently; no fit against the white model.
    table={}
    for i,(pose,info) in enumerate(zip(poses,rig['fleet'],strict=True),1):
        local=(points-pose[:3,3])@pose[:3,:3]-info['base']
        size=np.array(info['size'])
        local[:,2]-=size[2]*.5
        role=info['category']
        padding=.32 if role=='pedestrian' or role.endswith('rider') else .17
        inside=(np.abs(local)<=size*.5+padding).all(1)
        if role=='pedestrian':
            inside &= sem[v,u]==12
        elif role.endswith('rider'):
            inside &= np.isin(sem[v,u],[13,18,19])
        else:
            inside &= np.isin(sem[v,u],[14,15,16])
        hits,counts=np.unique(keys[inside],return_counts=True)
        for key,n in zip(hits,counts):
            if n<4 or n<.70*np.count_nonzero(keys==key):
                continue
            if key in table:
                raise RouteRejected(('ambiguous actor',i,int(key)))
            table[int(key)]=i
    return table


def regions(frame,rig,target,depth):
    # Only the continuous prefix of actors with calibrated witness ROIs is eligible.
    count=0
    for actor in rig['fleet']:
        if actor['model'] not in models:
            break
        count+=1
    subset=dict(poses=frame['poses'][:count])
    arrays=dict(poses=np.array(subset['poses']),target=target,target_mm=depth)
    rows=[]
    for i,box in enumerate(evaluate(subset,rig,arrays,views=('target',))):
        for ch in 'BLR':
            parts={k:v for k,v in box['target'].items() if v['channel']==ch}
            rows.append(dict(actor=i,channel=ch,regions={'target':parts}))
    return rows


def masks(src,dst,t,frame,rig,ref):
    with np.load(io.BytesIO(checked(src/f'{t:03}_seg.npz',ref['seg'])),allow_pickle=False) as f:
        sem,code,depth=f['semantic'],f['code'],f['depth']
    assert sem.shape==code.shape==depth.shape==(720,1280)
    codes=associate(sem,code,depth,np.asarray(frame['poses']),rig)
    lookup=np.zeros(65536,'u1')
    for key,value in codes.items():
        lookup[key]=value
    target=lookup[code]
    pixels=np.bincount(target.ravel(),minlength=len(rig['fleet'])+1)[1:].tolist()
    if not pixels[0]:
        raise RouteRejected(('ego occluded',t))
    out=dst/f'{t:03}.npz'
    with out.open('xb') as f:
        np.savez_compressed(f,target=target,semantic=sem)
    return dict(codes=codes,pixels=pixels,mask=digest(out),gt=ref['raw']['gt'],
                untracked=int(np.count_nonzero((code!=0)&(target==0))),
                labels=regions(frame,rig,target,depth)),target,sem
