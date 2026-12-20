"""Recheck ambiguous foreground rays across time. Uses no target labels or colour."""
from functools import lru_cache
from pathlib import Path
import sys

import cv2
import numpy as np
from numba import njit,prange

from paired_common import OUT,N,digest,meta,save
from paired_depth import geometry
from paired_volume import lookup_grid,resources,query
from paired_project import archive
from paired_history import read


@njit(inline='always',cache=True)
def cameras(x,y,z,proj,depth,mask,lookup):
    choice=-1
    for c in range(4):
        q=query(c,x,y,z,proj,depth,mask,lookup)
        if q==-2:
            return -2
        if q>=0 and choice<0:
            choice=q
    return choice


@njit(cache=True,parallel=True)
def check_ray(ys,xs,first,dirs,centre,base_z,proj,depth,mask,lookup,ground):
    chosen=np.full(len(ys),-1,np.int32)
    distance=np.full(len(ys),np.inf,np.float32)
    for k in prange(len(ys)):
        r,col=ys[k],xs[k]
        dx,dy,dz=dirs[r,col]
        stop=min(40.,(ground+.05-centre[2])/dz,(base_z[r,col]-.20)/1.02)
        for tick in range(int(round(first[r,col]*10)),int(np.floor(stop*10))+1):
            d=tick*.1
            x,y,z=centre[0]+d*dx,centre[1]+d*dy,centre[2]+d*dz
            v=cameras(x,y,z,proj[0],depth[0],mask[0],lookup)
            if v<0:
                continue
            support=0
            for j in range(1,len(proj)):
                other=cameras(x,y,z,proj[j],depth[j],mask[j],lookup)
                if other==-2:
                    support=-1
                    break
                support+=int(other>=0)
            if support>=1:
                chosen[k]=v
                distance[k]=d
                break
    return chosen,distance


def velocity(maps,mounts,ego,load):
    rows=[]
    y,x=np.mgrid[:294,:504]
    rays=np.stack([x,y,np.ones_like(x)],-1).astype('f') @ np.linalg.inv(maps[0]['k']).T
    for t in range(N):
        z,seg=load(t)
        values=[]
        for j in (0,1):
            good=seg[j]&(z[j]>.5)&(z[j]<35)
            p=ego[t] @ mounts[j]
            values.extend((rays[good] @ p[0,:3]*z[j,good]+p[0,3]).tolist())
        rows.append(float(np.percentile(values,10)) if len(values)>=60 else None)
    slopes=[(b-a)/5 for a,b in zip(rows,rows[5:]) if a is not None and b is not None]
    assert len(slopes)>5
    return dict(step=float(np.median(slopes)),positions=rows,slopes=slopes)


def run(mode):
    assert mode in ('fixed','scripted','estimated')
    p=dict(np.load(OUT/'poses.npz'))
    maps,mounts=geometry(p,2)
    lookup=lookup_grid(maps)
    valid=lookup>=0
    k=maps[0]['k'].copy()
    k[:2,2]+=.5
    src=OUT/'mid_visual2'
    data=meta(src/'log.json')
    trace=meta(OUT/'volume_tangent/summary.json')
    alpha,dynamic=read('mid_moving')
    @lru_cache(maxsize=18)
    def load(t):
        z,fg,_=resources('tangent',t,lookup,None,valid)
        return z,fg
    speed=velocity(maps,mounts,p['ego'],load) if mode=='estimated' else dict(step=-.45 if mode=='scripted' else 0.)
    print('translation',speed['step'],'m per timestamp',flush=True)
    folder=OUT/('volume_'+mode)
    folder.mkdir()
    y,x=np.mgrid[:480,:832]
    mount=p['mid']
    dirs=np.stack([x,y,np.ones_like(x)],-1).astype('f') @ np.linalg.inv(p['mid_k']).T @ mount[:3,:3].T
    proj=k @ np.linalg.inv(mounts)[:,:3]
    poses=p['ego']
    rows=[]
    arms={}
    if mode=='estimated':
        for name in ['guard','guess']:
            root=OUT/('mid_'+mode+'_'+name)
            (root/'frames_pc').mkdir(parents=True)
            (root/'camera_pose.npz').symlink_to(src/'camera_pose.npz')
            arms[name]=dict(folder=root,alpha=[],dyn=[],rows=[])
    for t in range(N):
        path=OUT/f'volume_tangent/{t:03d}.npz'
        assert digest(path)==trace['rows'][t]['sha256']
        with np.load(path) as d:
            initial=d['z']
            ys,xs=np.where(d['idx']>=0)
        geo=src/f'records/{t:03d}.npz'
        assert digest(geo)==data['frames'][t]['geometry']
        with np.load(geo) as d:
            z=d['z']
        projections,depths,targets=[],[],[]
        for gap in [0,-4,4,-8,8]:
            j=t+gap
            if not 0<=j<N:
                continue
            change=poses[t].copy()
            change[0,3]+=speed['step']*gap
            transfer=np.linalg.inv(poses[j]) @ change
            projections.append(proj @ transfer if gap else proj)
            other,fg=load(j)
            depths.append(other)
            targets.append(fg)
        choice,dist=check_ray(ys,xs,initial,dirs,mount[:3,3],z,np.stack(projections),np.stack(depths),
                              np.stack(targets),lookup,float(mount[2,3]-6))
        idx=np.full_like(z,-1,dtype=np.int32)
        first=np.full_like(z,np.inf)
        idx[ys,xs]=choice
        first[ys,xs]=dist
        candidate=idx>=0
        out=folder/f'{t:03d}.npz'
        np.savez_compressed(out,idx=idx,z=first)
        rows.append(dict(t=t,candidate=int(candidate.sum()),removed=int((candidate&alpha[t]).sum()),sha256=digest(out)))
        for name,arm in arms.items():
            rgb=cv2.imread(str(src/f'frames_pc/{t:04d}.png'))
            keep=alpha[t].copy()
            motion=dynamic[t].copy()
            assert not np.any(candidate&motion)
            if name=='guess':
                rgb[candidate]=np.load(OUT/f'lenses/{t:03d}.npy').reshape(-1,3)[idx[candidate]]
                keep[candidate]=True
                motion[candidate]=True
            else:
                rgb[candidate]=0
                keep[candidate]=False
            file=arm['folder']/f'frames_pc/{t:04d}.png'
            assert cv2.imwrite(str(file),rgb,[cv2.IMWRITE_PNG_COMPRESSION,2])
            arm['alpha'].append(keep)
            arm['dyn'].append(motion)
            arm['rows'].append(dict(t=t,rgb=digest(file)))
    for arm in arms.values():
        archive(**arm,mesh=data['mesh'])
    save(folder/'summary.json',dict(mode=mode,source=src.name,rows=rows,velocity=speed,
                                   script=digest(Path(__file__))))
    print('candidate count',sum(r['candidate'] for r in rows))


if __name__=='__main__':
    run(sys.argv[1])
