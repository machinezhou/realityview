"""Forward project only source observations. Keep a per-pixel source index and optical depth."""
from pathlib import Path
import sys

import cv2
import numpy as np
from numba import njit

from paired_common import ROOT, OUT, SIZE, N, digest, meta, save, rays
from paired_depth import geometry

sys.path.append(str(ROOT/'.conda/envs/driverender/lib/python3.12/site-packages'))
from realityview.render import composite
from realityview.vehicle import load_black_car, layer


@njit(cache=True)
def raster(grid,vector,origins,z,idx,k,buf,owner):
    # Four neighbouring pixels. Use the nearest fragment and preserve its exact provenance.
    for j in range(len(z)):
        d = z[j]
        if d<.25 or d>120 or not np.isfinite(d):
            continue
        m = grid[j]
        x = vector[j,0]*d + origins[m,0]
        y = vector[j,1]*d + origins[m,1]
        depth = vector[j,2]*d + origins[m,2]
        if depth<.05:
            continue
        u = x*k[0,0]/depth + k[0,2]
        v = y*k[1,1]/depth + k[1,2]
        if u<=-1 or v<=-1 or u>=832 or v>=480:
            continue
        ix,iy = int(np.floor(u)),int(np.floor(v))
        for b in range(max(0,iy),min(480,iy+2)):
            for a in range(max(0,ix),min(832,ix+2)):
                if depth<buf[b,a] and abs(a-u)<1 and abs(b-v)<1:
                    buf[b,a] = depth
                    owner[b,a] = idx[j]


def rig(p,mode):
    grid,indices,dir_cam,factors,views = [],[],[],[],[]
    if mode=='native':
        vec,valid = rays()
        y,x = np.where(valid)
        for i,m in enumerate(p['mounts']):
            indices.append(i*SIZE**2+y*SIZE+x)
            grid.append(np.full(len(x),i,np.int16))
            dir_cam.append(vec[valid] @ m[:3,:3].T)
            factors.append(np.ones(len(x),'f'))
            views.append(m)
        select = None
    else:
        count = int(mode[-1])
        maps,mounts = geometry(p,count)
        y,x = np.mgrid[:294,:504]
        select = np.stack([m['valid'] for m in maps])
        for j,(m,ext) in enumerate(zip(maps,mounts)):
            uv = np.rint(m['uv'][m['valid']]).astype('int32')
            indices.append(m['c']*SIZE**2+uv[:,1]*SIZE+uv[:,0])
            grid.append(np.full(len(uv),j,np.int16))
            vec = np.stack([x,y,np.ones_like(x)],-1)[m['valid']].astype('f') @ np.linalg.inv(m['k']).T
            dir_cam.append(vec @ ext[:3,:3].T)
            factors.append(1/np.linalg.norm(vec,axis=1))
            views.append(ext)
    return (np.concatenate(grid),np.concatenate(indices).astype('int32'),np.concatenate(dir_cam),
            np.concatenate(factors),np.stack(views)[:,:3,3],select)


def model_setup(p,target,folder):
    m,k = p[target],p[target+'_k']
    intr = k[[0,1,0,1],[0,1,2,2]].copy()
    cams = p['ego'] @ m
    asset = ROOT/'data/models/dr_mesh/sedan.glb'
    car = load_black_car(asset)
    car[0][:,0] += p['mid'][0,3]+10.
    vehicle = layer(car,m,intr,p['mid'][2,3]-6.)
    np.savez_compressed(folder/'camera_pose.npz',cam_c2w_world=cams,intrinsics=np.tile(intr,(len(cams),1)))
    return vehicle,digest(asset)


def archive(folder,alpha,dyn,rows,mesh):
    np.savez_compressed(folder/'masks.npz',alpha=np.packbits(alpha),dynamic=np.packbits(dyn),shape=np.shape(alpha))
    save(folder/'log.json',dict(frames=rows,script=digest(Path(__file__)),mesh=mesh,inputs=digest(OUT/'inputs.json'),
                                 masks=digest(folder/'masks.npz'),poses=digest(folder/'camera_pose.npz')))


def project(mode,target):
    assert mode in ['native','limit1','limit2','visual1','visual2','single2']
    assert target in ['mid','low']
    p = dict(np.load(OUT/'poses.npz'))
    inputs = meta(OUT/'inputs.json')
    assert digest(OUT/'poses.npz')==inputs['calibration']
    folder = OUT/(target+'_'+mode)
    grid,idx,dirs,factors,centers,select = rig(p,mode)
    to_cam = np.linalg.inv(p[target])
    vector = dirs @ to_cam[:3,:3].T
    origins = centers @ to_cam[:3,:3].T+to_cam[:3,3]
    learned = mode.startswith(('visual','single'))
    if learned:
        dep = OUT/('pi'+mode[-1]+('x1' if mode.startswith('single') else 'x3'))
        identity = meta(dep/'info.json')
        assert identity['input_manifest']==digest(OUT/'inputs.json')
        assert digest(dep/'calibration.npz')==identity['calibration']
        np.testing.assert_array_equal(select,np.load(dep/'calibration.npz')['valid'])
    (folder/'frames_pc').mkdir(parents=True)
    (folder/'records').mkdir()
    vehicle,mesh = model_setup(p,target,folder)
    masks,dynamic,rows = [],[],[]
    for t in range(N):
        src = OUT/f'lenses/{t:03d}.npy'
        assert digest(src)==inputs['frames'][t]
        colors = np.load(src).reshape(-1,3)
        if learned:
            path = dep/f'{t:03d}.npz'
            assert identity['frames'][t]==digest(path)
            with np.load(path) as d:
                z = np.where(d['confidence']>.1,d['z'],0)[select].astype('f')
        else:
            path = OUT/f'source_truth/{t:03d}.npz'
            # Source distance only. Never read a target image or an instance identifier.
            with np.load(path) as d:
                z = d['d'].ravel()[idx]*factors
        depth = np.full((480,832),np.inf,'f')
        owner = np.full(depth.shape,-1,np.int32)
        raster(grid,vector,origins,z,idx,p[target+'_k'],depth,owner)
        ok = owner>=0
        bgr = colors[owner]
        bgr[~ok] = 0
        rgb,alpha,mov = composite((bgr[:,:,::-1],depth,ok,np.zeros_like(ok)),vehicle)
        dest = folder/f'frames_pc/{t:04d}.png'
        assert cv2.imwrite(str(dest),rgb[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2])
        geo = folder/f'records/{t:03d}.npz'
        np.savez(geo,z=depth,owner=owner)
        masks.append(alpha)
        dynamic.append(mov)
        rows.append(dict(t=t,rgb=digest(dest),geometry=digest(geo),coverage=float(ok[~mov].mean())))
    archive(folder,masks,dynamic,rows,mesh)
    print(target,mode,'mean projected support',np.mean([r['coverage'] for r in rows]))


if __name__=='__main__':
    project(*sys.argv[1:])
