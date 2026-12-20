"""Require source evidence for free space along each new target sightline."""
import math
import sys
from numba import njit
from common import (np, BASE, N, camera, isolate, file_at, digest, verify, freeze)
from roadview import DEST, VIEWS, setup_view
from paired_common import FC

SIGHT = BASE/'study/road_sight'
ROOF = BASE/'study/road_roof'
VIEWSHED = BASE/'study/road_valid'


@njit(cache=True)
def clear_point(x,y,z,mounts,ranges,focal,disk=False):
    n = ranges.shape[1]
    in_view = False
    # Individual sources can be blocked. Require one source to see through
    # this point with all four adjacent depth samples, including at cube seams.
    for j in range(4):
        m = mounts[j]
        dx,dy,dz = x-m[0,3],y-m[1,3],z-m[2,3]
        a = dx*m[0,0]+dy*m[1,0]+dz*m[2,0]
        b = dx*m[0,1]+dy*m[1,1]+dz*m[2,1]
        c = dx*m[0,2]+dy*m[1,2]+dz*m[2,2]
        h = math.sqrt(a*a+b*b)
        if c<-.09*h:
            continue
        radius = math.atan2(h,c)*focal
        if radius>=n/2:
            continue
        if not disk:
            in_view = True
        s = radius/max(h,1.e-9)
        u,v = math.floor((n-1)/2+a*s),math.floor((n-1)/2+b*s)
        if disk:
            # Outside the circular sensor there is no depth observation. A
            # zero INSIDE the disk, or a nearer real sample, is still a veto.
            limit = 120.
            count = 0
            for k in range(4):
                ix,iy = u+k%2,v+k//2
                if (ix-(n-1)/2)**2+(iy-(n-1)/2)**2 < (n/2)**2:
                    count += 1
                    limit = min(limit,ranges[j,iy,ix])
            if count==0:
                continue
            in_view = True
        else:
            if not (0<=u<n-1 and 0<=v<n-1):
                continue
            limit = min(ranges[j,v,u],ranges[j,v,u+1],ranges[j,v+1,u],ranges[j,v+1,u+1])
        d = math.sqrt(h*h+c*c)
        if min(120.,limit)>d*1.003+.03:
            return 1
    return 0 if in_view else -1


@njit(cache=True)
def test_sight(flat,depth,rays,origin,mounts,ranges,focal,roof,disk):
    # Unknown if no camera can certify any one step. No virtual surface is
    # turned into an obstacle or reused as a real observation.
    result = np.ones(len(flat),np.bool_)
    for i in range(len(flat)):
        px,py,pz = rays[flat[i]]
        length = math.sqrt(px*px+py*py+pz*pz)*depth[i]
        nz = abs(pz)*depth[i]
        if nz<.25:
            result[i] = False
            continue
        # Start 22 cm above the hit to avoid testing ground against itself.
        end = depth[i]*(1-.22/nz)
        count = max(1,math.ceil(length/.22))
        for n in range(count,0,-1):
            a = end*n/count
            x,y,z = origin[0]+a*px,origin[1]+a*py,origin[2]+a*pz
            over_ego = -2.6<x<2.65 and abs(y)<1.25
            visibility = clear_point(x,y,z,mounts,ranges,focal,disk and over_ego and z>=1.85)
            # Mark the blind column above the roof as an explicit hypothesis.
            # No exception when any in-FOV camera reports a nearer surface.
            if roof and over_ego and z>=1.85 and visibility<0:
                continue
            if (over_ego and z<1.85) or visibility!=1:
                result[i] = False
                break
    return result


def run():
    isolate()
    rig = camera()
    ref = verify(DEST)
    y,x = np.mgrid[:480,:832].astype('f')
    grid = np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(rig['mid_k']).T@rig['mid'][:3,:3].T
    assert sys.argv[1:] in ([],['roof'],['valid'])
    disk = sys.argv[1:]==['valid']
    roof = len(sys.argv)>1
    dest = VIEWSHED if disk else ROOF if roof else SIGHT
    parent = ROOF if disk else SIGHT
    if roof:
        assert verify(parent)['projection']==digest(DEST/'frozen.json')
    dest.mkdir()
    for t in range(N):
        f = BASE/f'distance/{t:03d}.npy'
        assert digest(f)==ref['source_range'][t]
        dist = np.load(f)
        out = {}
        with np.load(file_at(DEST,t)) as a:
            for b in VIEWS:
                origin = setup_view(rig,b)[:3,3]
                keep = np.zeros(len(a[f'i{b}']),bool)
                if roof:
                    with np.load(file_at(parent,t)) as original:
                        keep = original[str(b)]
                retry = ~keep
                keep[retry] = test_sight(a[f'i{b}'][retry],a[f'z{b}'][retry],grid.reshape(-1,3),
                                         origin,rig['mounts'],dist,FC,roof,disk)
                out[str(b)] = keep
        np.savez(file_at(dest,t),**out)
    freeze(dest,parent=digest(parent/'frozen.json') if roof else None,
           projection=digest(DEST/'frozen.json'),views=VIEWS,disk=disk,roof=roof)
    print('Visibility frozen',N)


if __name__=='__main__':
    run()
