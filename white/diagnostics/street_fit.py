"""Causal rigid alignment of static car proxies to previously completed sweeps."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from diagnostics.outdoor24 import planar
from diagnostics.park24 import cameras,points
from diagnostics.real24_camera import local,read,save,sha


def shell(vertices):
    # Retain actual supporting planes, thinning almost parallel normals.
    hull=ConvexHull(vertices).equations
    _,keep=np.unique(np.rint(hull[:,:3]*9),axis=0,return_index=True)
    return hull[keep]


def residual(xyz,box,planes):
    """Signed largest supporting-plane distance in metres and planar Jacobian."""
    T=planar(*box[:3])
    p=(xyz-T[:3,3])@T[:3,:3]
    normals=planes[:,:3]/box[3:]
    scale=np.linalg.norm(normals,axis=1)
    normals/=scale[:,None]
    gap=p@normals.T+planes[:,3]/scale
    k=gap.argmax(axis=1)
    n=normals[k]
    J=np.c_[-(n@T[:3,:3].T)[:,:2],
            n[:,0]*p[:,1]-n[:,1]*p[:,0]]
    return gap[np.arange(len(k)),k],J


def select(xyz,box):
    T=planar(*box[:3])
    x,y,z=((xyz-T[:3,3])@T[:3,:3]).T
    return xyz[(abs(x)<box[3]/2+.3)&(abs(y)<box[4]/2+.3)&(z>.25)&(z<box[5]+.2)]


def thin(xyz):
    # Do not allow a high-density return or a single near view to dominate.
    _,idx=np.unique(np.floor(xyz/.10),axis=0,return_index=True)
    return xyz[idx]


def adjust(points,anchor,planes):
    box=anchor.copy()
    if len(points)<40:
        return box
    bound=np.array([.32,.32,np.deg2rad(8)])
    prior=np.diag((.055/np.array([.17,.17,.075]))**2)
    for i in range(9):
        gap,J=residual(points,box,planes)
        weight=(abs(gap)<.38)/(1+(gap/max(.065,.18-.025*i))**2)
        if np.count_nonzero(weight)<40:
            return anchor.copy()
        A=J.T*weight
        offset=box[:3]-anchor[:3]
        step=np.linalg.solve(A@J+len(points)*prior,A@gap+len(points)*prior@offset)
        box[:3]=anchor[:3]+np.clip(offset-step,-bound,bound)
    return box


def scan_frame(base,rec,B,T):
    xyz=(points(base,rec['scan'],rec['scan_sha'])-B[:3,3])@B[:3,:3]
    return xyz@T[:3,:3].T+T[:3,3]


def visible_since(item,t,row):
    if t<item['since']:
        return False
    if t==item['since']:
        if (item['ns'],item['scan'],item['images'])!=(row['ns'],row['previous_scan'],row['hashes']):
            raise ValueError('Mismatched survey keyframe')
    return True


def prepare(base,mesh,out,survey):
    obs=read(base/'roadobs03/observations.json')
    for k in ('calibration','sequence','anchors'):
        assert sha(base/(k+'.json'))==obs[k]
    meta=read(mesh/'mesh.json')
    assert meta['source']==sha(Path('white/geometry.py'))
    assert meta['asset']==sha(Path('data/models/dr_mesh/sedan.glb'))
    assert meta['mesh']==sha(mesh/'sedan.npy')
    planes=shell(np.load(mesh/'sedan.npy')[:,:3])
    _,B,_=cameras(base/'calibration.json')
    cfg=read(base/'calibration.json')
    prior=dict(scan=cfg['prior_scan'],scan_sha=cfg['prior_sha'],ns=cfg['prior_ns'])
    seq=read(base/'sequence.json')['records']
    labels=read(survey)
    assert labels['original']==obs['anchors']
    objects=labels['vehicles']
    assert all(0<=o['since']<len(seq) for o in objects)
    anchors=np.array([o['box'] for o in objects],float)
    anchors[:,2]=np.deg2rad(anchors[:,2])
    original=np.array(read(base/'anchors.json')['cars'],float)
    original[:,2]=np.deg2rad(original[:,2])
    T=np.eye(4)
    boxes=anchors.copy()
    history=[np.empty((0,3)) for _ in anchors]
    seen=set()
    rows=[]
    for t,r in enumerate(obs['records']):
        rec=seq[t-1] if t else prior
        assert rec['ns']<r['ns']==seq[t]['ns'] and rec['scan_sha']==r['previous_scan']
        if t:
            T=T@obs['odometry'][t]['step']
        active=[i for i,o in enumerate(objects) if visible_since(o,t,r)]
        if rec['scan_sha'] not in seen:
            cloud=scan_frame(base,rec,B,T)
            seen.add(rec['scan_sha'])
            for i in active:
                a=anchors[i]
                history[i]=thin(np.vstack([history[i],select(cloud,a)]))
                if (t-objects[i]['since'])%5==0:
                    estimate=adjust(history[i],a,planes)
                    if t>objects[i]['since']:
                        # Damp corrections rather than using a later sweep to smooth past poses.
                        estimate=boxes[i]+.5*(estimate-boxes[i])
                    boxes[i]=estimate
        parked=[]
        for i in active:
            box=boxes[i]
            p=planar(*box[:3])
            xyz=(cloud-p[:3,3])@p[:3,:3]
            good=(abs(xyz[:,:2])<box[3:5]/2+.18).all(1)&(xyz[:,2]>.3)&(xyz[:,2]<box[5]+.25)
            if good.sum()>=10:
                parked.append(dict(track=i+2,matrix=(np.linalg.inv(r['pose'])@p).tolist(),
                                   size=box[3:].tolist(),support=int(good.sum())))
        rows.append(dict(ns=r['ns'],latest=rec['ns'],digest=rec['scan_sha'],parked=parked,
                         boxes=[box.tolist() if i in active else None for i,box in enumerate(boxes)],
                         count=[len(x) for x in history]))
    save(out/'fit.json',dict(records=rows,anchors=anchors.tolist(),mesh=meta,
        original=original.tolist(),survey=sha(survey),
        source=sha(Path(__file__)),registration=sha(Path('white/diagnostics/outdoor24.py')),
        observations=sha(base/'roadobs03/observations.json')))


def evaluate(base,mesh,fit,out):
    """Read the disjoint next sweep only after serializing the whole prediction stream."""
    frozen=sha(fit/'fit.json')
    values=read(fit/'fit.json')
    assert values['source']==sha(Path(__file__))
    assert values['observations']==sha(base/'roadobs03/observations.json')
    obs=read(base/'roadobs03/observations.json')
    assert sha(base/'sequence.json')==obs['sequence']
    assert values['mesh']['mesh']==sha(mesh/'sedan.npy')
    planes=shell(np.load(mesh/'sedan.npy')[:,:3])
    _,B,_=cameras(base/'calibration.json')
    seq=read(base/'sequence.json')['records']
    anchors=np.array(values['original'])
    seen={read(base/'prefix.json')['scan_sha']}
    errors=[[] for _ in anchors]
    for t,row in enumerate(values['records']):
        seen.add(row['digest'])
        if seq[t]['scan_sha'] in seen:
            continue
        assert row['latest']<row['ns']==seq[t]['ns']
        pose=np.array(obs['records'][t]['pose'])
        cloud=scan_frame(base,seq[t],B,pose)
        for actor in obs['records'][t]['parked']:
            i=actor['track']-2
            sample=thin(select(cloud,anchors[i]))
            if len(sample)<10:
                continue
            assert i+2 in [p['track'] for p in row['parked']]
            errors[i].append(np.array([abs(residual(sample,b,planes)[0])
                for b in [anchors[i],np.asarray(row['boxes'][i])]]))
    def stats(data):
        x=np.hstack(data)
        return dict(rows=len(data),points=x.shape[1],median=np.median(x,1).tolist(),
                    mean=x.mean(1).tolist(),near=(x<.15).mean(1).tolist())
    result=dict(cars=[stats(x) if x else None for x in errors],
                total=stats([pair for car in errors for pair in car]),fit=frozen)
    assert sha(fit/'fit.json')==frozen
    save(out/'check.json',result)
    print(result['total'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('base','mesh','out'):
        parser.add_argument(key)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check')
    mode.add_argument('--survey')
    args=parser.parse_args()
    if args.check:
        evaluate(local(args.base),local(args.mesh),local(args.check),local(args.out))
    else:
        prepare(local(args.base),local(args.mesh),local(args.out),local(args.survey))
