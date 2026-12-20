"""Hypothesize possible occluders behind foreground silhouettes. Never access target truth."""
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from numba import njit, prange

from paired_common import N, OUT, SIZE, meta, digest, save
from paired_depth import geometry
from paired_mask_io import get, projected
from paired_project import archive


@njit(cache=True,inline='always')
def query(c,x,y,z,proj,depth,mask,lookup):
    # One view per physical centre. A nearer measured surface means this centre cannot veto.
    best = 0.
    which = -1
    ix,iy = 0,0
    for j in range(2*c,2*c+2):
        m = proj[j]
        vz = m[2,0]*x+m[2,1]*y+m[2,2]*z+m[2,3]
        if vz<=best:
            continue
        vx = m[0,0]*x+m[0,1]*y+m[0,2]*z+m[0,3]
        vy = m[1,0]*x+m[1,1]*y+m[1,2]*z+m[1,3]
        if 0<=vx<504*vz and 0<=vy<294*vz:
            best,which,ix,iy = vz,j,int(vx/vz),int(vy/vz)
    if which<0:
        return -1
    dist = depth[which,iy,ix]
    if dist<.25 or lookup[which,iy,ix]<0:
        return -1
    tolerance = .20+.02*best
    if mask[which,iy,ix]:
        if dist-tolerance<=best<=dist+2.2:
            return lookup[which,iy,ix]
    elif dist>best+tolerance:
        return -2
    return -1


@njit(cache=True,parallel=True)
def sweep(dirs,centre,base_z,blocked,proj,depth,mask,lookup,ground):
    output = np.full((480,832),-1,np.int32)
    first = np.full((480,832),np.inf,np.float32)
    for r in prange(480):
        for col in range(832):
            if blocked[r,col]:
                continue
            dx,dy,dz = dirs[r,col]
            if dz>=-.001:
                continue
            start = max(.4,(ground+4.2-centre[2])/dz)
            stop = min(40.,(ground+.05-centre[2])/dz,(base_z[r,col]-.20)/1.02)
            for tick in range(int(np.ceil(10*start)),int(np.floor(10*stop))+1):
                d = .1*tick
                x,y,z = centre[0]+dx*d,centre[1]+dy*d,centre[2]+dz*d
                found = -1
                for c in range(proj.shape[0]//2):
                    result = query(c,x,y,z,proj,depth,mask,lookup)
                    if result==-2:
                        found = -1
                        break
                    if result>=0 and found<0:
                        found = result
                if found>=0:
                    output[r,col] = found
                    first[r,col] = d
                    break
    return first,output


def lookup_grid(maps):
    lookup = []
    for m in maps:
        x,y = np.moveaxis(np.rint(m['uv']).astype('int32'),-1,0)
        lookup.append(np.where(m['valid'],m['c']*SIZE**2+y*SIZE+x,-1))
    return np.stack(lookup).astype('int32')


def resources(mode,t,lookup,cos,valid):
    if mode.startswith('known'):
        with np.load(OUT/f'source_truth/{t:03d}.npz') as d:
            depth = d['d'].ravel()[lookup]*cos
            labels = d['category']
            assert labels.shape==(4,SIZE,SIZE)
            motion = (labels==14)|(labels==15)
    else:
        folder = OUT/'pi2x3'
        file = folder/f'{t:03d}.npz'
        assert meta(folder/'info.json')['frames'][t]==digest(file)
        with np.load(file) as d:
            depth = np.where(d['confidence']>.1,d['z'],0).astype('f')
    depth[~valid] = 0
    if mode=='known':
        fg = motion.ravel()[lookup]&valid
    elif mode in ('known_lens','lens'):
        motion = get('lens',t)
        fg = motion.ravel()[lookup]&valid
    elif mode=='tangent':
        motion = projected('tangent',t)
        fg = get('tangent',t)&valid
    else:
        raise ValueError(mode)
    return depth,fg,motion


def run(mode):
    start = time.monotonic()
    prefix = 'mid_' if mode=='tangent' else 'mid_'+mode+'_'
    src = OUT/('mid_limit2' if mode.startswith('known') else 'mid_visual2')
    params = dict(np.load(OUT/'poses.npz'))
    maps,mounts = geometry(params,2)
    lookup = lookup_grid(maps)
    valid = lookup>=0
    k = maps[0]['k'].copy()
    k[:2,2] += .5
    proj = k @ np.linalg.inv(mounts)[:,:3]
    y,x = np.mgrid[:294,:504]
    cos = (1/np.linalg.norm(np.stack([x+.5,y+.5,np.ones_like(x)],-1) @ np.linalg.inv(k).T,axis=2)).astype('f')
    y,x = np.mgrid[:480,:832]
    target = params['mid']
    dirs = np.stack([x,y,np.ones_like(x)],-1).astype('f') @ np.linalg.inv(params['mid_k']).T @ target[:3,:3].T
    ground = float(target[2,3]-6.)
    log = meta(src/'log.json')
    with np.load(src/'masks.npz') as m:
        alpha,ego = [np.unpackbits(m[k]).reshape(m['shape']).astype(bool) for k in ['alpha','dynamic']]
    root = OUT/('volume_'+mode)
    root.mkdir()
    arms = ['moving','guard','guess']
    saved = {}
    for arm in arms:
        path = OUT/(prefix+arm)
        (path/'frames_pc').mkdir(parents=True)
        (path/'camera_pose.npz').symlink_to(src/'camera_pose.npz')
        saved[arm] = dict(folder=path,alpha=[],dyn=[],rows=[])
    rows = []
    for t in range(N):
        depth,mask,motion = resources(mode,t,lookup,cos,valid)
        file = src/f'records/{t:03d}.npz'
        frame = src/f'frames_pc/{t:04d}.png'
        assert digest(file)==log['frames'][t]['geometry'] and digest(frame)==log['frames'][t]['rgb']
        with np.load(file) as d:
            z,owner = d['z'],d['owner']
        marked = (owner>=0)&motion.ravel()[owner]
        dyn = ego[t]|marked
        first,idx = sweep(dirs,target[:3,3],z,dyn,proj,depth,mask,lookup,ground)
        candidate = idx>=0
        assert not (candidate&dyn).any()
        rgb = cv2.imread(str(frame))
        hypotheses = root/f'{t:03d}.npz'
        np.savez_compressed(hypotheses,idx=idx,z=first)
        observed = np.load(OUT/f'lenses/{t:03d}.npy').reshape(-1,3)
        for arm,record in saved.items():
            path = record['folder']/f'frames_pc/{t:04d}.png'
            keep = alpha[t].copy()
            move = dyn.copy()
            if arm=='moving':
                path.symlink_to(frame)
            else:
                colors = rgb.copy()
                if arm=='guard':
                    colors[candidate] = 0
                    keep[candidate] = False
                else:
                    colors[candidate] = observed[idx[candidate]]
                    keep[candidate] = True
                    move[candidate] = True
                assert cv2.imwrite(str(path),colors,[cv2.IMWRITE_PNG_COMPRESSION,2])
                assert np.array_equal(colors[~candidate],rgb[~candidate])
            assert not (move&~keep).any()
            record['alpha'].append(keep)
            record['dyn'].append(move)
            record['rows'].append(dict(t=t,rgb=digest(path)))
        rows.append(dict(t=t,observed_motion=int(marked.sum()),candidate=int(candidate.sum()),
                         removed=int((candidate&alpha[t]).sum()),sha256=digest(hypotheses)))
    for arm,d in saved.items():
        archive(**d,mesh=log['mesh'])
    save(root/'summary.json',dict(mode=mode,source=src.name,script=digest(Path(__file__)),rows=rows,
                                time_s=time.monotonic()-start))
    print(mode,'pixels flagged / removed',sum(r['candidate'] for r in rows),sum(r['removed'] for r in rows))


if __name__=='__main__':
    run(sys.argv[1])
