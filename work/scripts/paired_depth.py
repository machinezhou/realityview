"""Calibrated tangent views from native spherical rays. No target, depth or segmentation labels."""
import functools
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from paired_common import ROOT, OUT, N, SIZE, HALF, save, digest, meta, pixels, k_matrix


def geometry(poses, count):
    # Angles in the optical frame. Positive Y-axis rotation looks to the right.
    K = k_matrix(504,294,115.)
    y,x = np.mgrid[:294,:504]
    dirs = np.stack([x,y,np.ones_like(x)],-1).astype('f') @ np.linalg.inv(K).T
    dirs /= np.linalg.norm(dirs,axis=-1,keepdims=True)
    maps,mounts = [],[]
    for c,mount in enumerate(poses['mounts']):
        for angle in ((0,) if count==1 else (-32.,32.)):
            R = Rotation.from_euler('YX',[angle,-14.],degrees=True).as_matrix().astype('f')
            rays = dirs @ R.T
            uv = pixels(rays)
            valid = np.linalg.norm(uv-(SIZE-1)/2,axis=-1)<SIZE/2-1
            m = mount.copy()
            m[:3,:3] = m[:3,:3] @ R
            mounts.append(m)
            maps.append(dict(c=c,uv=uv,valid=valid,k=K))
    return maps,np.stack(mounts)


@functools.lru_cache(maxsize=4)
def lens(t):
    return np.load(OUT/f'lenses/{t:03d}.npy')


def tangent(t,m):
    rgb = cv2.remap(lens(t)[m['c']],m['uv'],None,cv2.INTER_LINEAR)
    rgb[~m['valid']] = 0
    return rgb[:,:,::-1].copy()


def estimate(count,size):
    import torch
    from safetensors.torch import load_file
    from pi3.models.pi3x import Pi3X
    from realityview.preprocessing import depth
    start = time.monotonic()
    assert count in (1,2) and size in (1,2,3)
    assert torch.cuda.mem_get_info()[0]>12500000000
    inputs = meta(OUT/'inputs.json')
    assert inputs['frame_count']==N and inputs['half_angle']==HALF
    assert digest(OUT/'poses.npz')==inputs['calibration']
    for t,h in enumerate(inputs['frames']):
        assert digest(OUT/f'lenses/{t:03d}.npy')==h
    dest = OUT/f'pi{count}x{size}'
    dest.mkdir()
    random.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    config = ROOT/'data/models/pi3x'
    weights = meta(config/'verified.json')
    for w in weights:
        assert digest(config/w['file'])==w['sha256']
    model=Pi3X(**meta(config/'config.json'))
    model.load_state_dict(load_file(config/'model.safetensors'),strict=True)
    model=model.eval().requires_grad_(False).cuda()
    poses = dict(np.load(OUT/'poses.npz'))
    maps,mounts = geometry(poses,count)
    cameras = poses['ego'][:,None] @ mounts[None]
    overlap = size//2
    plan = [(i,j,j if j==N else j-overlap) for i,j in depth.windows(N,size,overlap)]
    valid = np.stack([m['valid'] for m in maps])
    np.savez(dest/'calibration.npz',mounts=mounts,k=maps[0]['k'],valid=valid)
    files = []
    def read(scene,t,c,m):
        return tangent(t,m)
    for t,result in depth.predict_windows(model,None,maps,cameras,plan,read_rgb=read):
        assert t==len(files)
        z,confidence = result['depth'],result['confidence'].astype('f2')
        assert z.shape==(4*count,294,504) and np.isfinite(z).all() and np.isfinite(confidence).all()
        for k in result['intrinsics']:
            np.testing.assert_allclose(k,maps[0]['k'],rtol=1e-5,atol=1e-4)
        path = dest/f'{t:03d}.npz'
        np.savez(path,z=z,confidence=confidence)
        files.append(digest(path))
    torch.cuda.synchronize()
    assert len(files)==N
    save(dest/'info.json',dict(input_manifest=digest(OUT/'inputs.json'),seed=0,weights=weights,frames=files,
            script=digest(Path(__file__)),calibration=digest(dest/'calibration.npz'),plan=plan,count=count,size=size,
            valid_ratio=float(valid.mean()),elapsed=time.monotonic()-start,allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(),torch=torch.__version__))


if __name__=='__main__':
    estimate(int(sys.argv[1]),int(sys.argv[2]))
