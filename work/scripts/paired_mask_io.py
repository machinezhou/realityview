"""Source-only motion masks in physical lens coordinates, or at eight tangent views."""
from functools import lru_cache
from PIL import Image
import numpy as np
import cv2

from paired_common import ROOT, OUT, N, SIZE, rays, meta, digest
from paired_depth import geometry


@lru_cache(maxsize=2)
def info(kind):
    dest = ROOT/'runs'/('paired_masks_'+kind)
    d = meta(dest/'mask_manifest.json')
    assert d['inputs']==digest(OUT/('motion_'+kind)/'inputs.json')
    assert d['seed']==0 and d['stride']==1 and d['window']==5
    return dest,d['cameras']


def get(kind,t):
    root,streams = info(kind)
    masks = []
    for stream in streams:
        p = root/f"frame/{stream['name']}/{t:05d}.png"
        assert digest(p)==stream['masks'][t]['sha256']
        with Image.open(p) as image:
            assert image.mode=='P'
            masks.append(np.array(image))
    return np.stack(masks)>0


@lru_cache(maxsize=1)
def lens_lookup():
    p = dict(np.load(OUT/'poses.npz'))
    dirs,valid = rays()
    maps,mounts = geometry(p,2)
    # Relative orientations are identical for each lens. Prefer the closer optical axis.
    coords = []
    for j in range(2):
        uv = dirs @ (p['mounts'][0,:3,:3].T @ mounts[j,:3,:3])
        grid = uv @ maps[j]['k'].T
        xy = np.rint(grid[:,:,:2]/np.maximum(grid[:,:,2:],1e-6)).astype('int32')
        keep = valid & (uv[:,:,2]>0) & np.all(xy>=0,2) & np.all(xy<[504,294],2)
        coords.append((keep,xy,uv[:,:,2]))
    selected = np.argmax([np.where(ok,z,-1) for ok,_,z in coords],axis=0)
    warp = np.full((SIZE,SIZE),-1,'int32')
    for j,(ok,xy,_) in enumerate(coords):
        s = ok & (selected==j)
        x,y = xy[s].T
        warp[s] = j*294*504+y*504+x
    return warp


def projected(kind,t):
    seg = get(kind,t)
    if kind=='lens':
        return seg
    warp = lens_lookup()
    return seg.reshape(4,-1)[:,warp] & (warp[None]>=0)
