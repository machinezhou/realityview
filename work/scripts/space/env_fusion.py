"""Resolve the 8 m proposals against the current frustum and past free space."""
import math
from numba import njit, prange
from common import np,BASE,N,camera,isolate,verify,digest,file_at,freeze,frame
from environment import (STUDY,CAND,setup_view,grid_for,check_sources,previous)
from env_visibility import VIS,inspect
from env_history import HIST
from paired_common import FC

FUSED = STUDY/'env_fused8'
CHECKS = (5,10,15,20,30)


@njit(cache=True)
def clear(ray,s,org,poses,ranges,focal):
    px,py,pz = ray
    length = s*math.sqrt(px*px+py*py+pz*pz)
    end = 1-(.12+.009*length)/length
    count = max(1,math.ceil(min(length,32.)/.21+max(0.,length-32.)/.55))
    strength = 2
    for n in range(count,0,-1):
        t = n/count*s*end
        x,y,z = org[0]+px*t,org[1]+py*t,org[2]+pz*t
        ego = -2.6<x<2.65 and abs(y)<1.25
        if ego and z<1.85:
            return -1
        mask = inspect(x,y,z,poses[0],ranges[0],focal,False)
        if mask<0 and ego and z>=1.85:
            continue
        if mask<0 or not (mask&1):
            # An old free space observation never overrides possible traffic.
            if z<4.0:
                return -2
            passed = 0
            for j in range(1,len(poses)):
                seen = inspect(x,y,z,poses[j],ranges[j],focal,False)
                if seen>0 and seen&2:
                    passed += 1
                    if passed==2:
                        break
            if passed<2:
                return -3
            strength = 3
        elif not (mask&2) and strength==2:
            strength = 1
    return strength


@njit(cache=True,parallel=True)
def accept(f,z,mode,hz,age,proof,hits,sky,first,grid,org,poses,dist,focal):
    # Flags store the proposal kind, acceptance or reason for rejection,
    # current source evidence at the endpoint and any static agreement.
    result = np.zeros((len(f),4),np.int16)
    for i in prange(len(f)):
        ray = grid[f[i]]
        use = int(mode[i])
        s = z[i]
        match = hz[i]>0 and abs(s-hz[i])<.08+.012*s
        result[i,3] = int(match)
        if not use and hz[i]>0:
            use,s = 5,hz[i]
        elif not use and sky[i]>=0:
            use = 6
            s = 98/math.sqrt(ray[0]**2+ray[1]**2+ray[2]**2)
        if not use:
            continue
        result[i,0] = use
        x,y,h = org[0]+s*ray[0],org[1]+s*ray[1],org[2]+s*ray[2]
        if -2.6<x<2.65 and abs(y)<1.25 and h<1.85:
            result[i,1] = -1
            continue
        if use!=6:
            obs = inspect(x,y,h,poses[0],dist[0],focal,True)
            result[i,2] = obs
            if use==5:
                if obs<0 or obs&2:
                    result[i,1] = -4
                    continue
                # Unknown moving actors cannot use past colours. For locations
                # at vehicle height require repeated stationary support.
                if .2<h<4:
                    span = proof[i]-age[i]
                    if hits[i]<3 or span<8 or (not (obs&4) and (hits[i]<4 or span<15)):
                        result[i,1] = -5
                        continue
                if h<=.2 and not obs&4 and hits[i]<3:
                    result[i,1] = -5
                    continue
            if use<5 and obs>=0 and obs&2 and not match:
                result[i,1] = -4
                continue
        if first[i,0]==use and use!=5 and first[i,1]>0:
            result[i,1] = first[i,1]
        else:
            result[i,1] = clear(ray,s,org,poses,dist,focal)
    return result


def run():
    isolate()
    rig = camera()
    trajectory = check_sources()
    verify(CAND)
    for folder in (HIST,VIS):
        assert verify(folder)['candidates']==digest(CAND/'frozen.json')
    origin = setup_view(rig,8)[:3,3]
    rays = grid_for(rig).reshape(-1,3)
    FUSED.mkdir()
    for t in range(N):
        lags = [0]+[lag for lag in CHECKS if t>=lag]
        mounts = np.stack([np.linalg.inv(trajectory[t])@trajectory[t-lag]@rig['mounts'] for lag in lags])
        mounts[0] = rig['mounts']
        dist = np.stack([np.load(BASE/f'distance/{t-lag:03d}.npy',mmap_mode='r') for lag in lags])
        with np.load(file_at(CAND,t)) as a,np.load(file_at(VIS,t)) as v,np.load(file_at(HIST,t)) as hist:
            f,z,ids,mode,sky = [a[k+'8'] for k in ('f','z','id','mode','sky')]
            first = v['decision']
            age,proof,hits,sky_age = [np.zeros_like(mode) for _ in range(4)]
            hz,hi = np.zeros_like(z),np.full_like(ids,-1)
            i = hist['i']
            hz[i],hi[i],age[i],proof[i],hits[i] = [hist[k] for k in ('z','ids','age','proof','hits')]
            j = hist['sky']
            sky[j],sky_age[j] = hist['sid'],hist['sage']
        decisions = accept(f,z,mode,hz,age,proof,hits,sky,first,rays,origin,mounts,dist,FC).astype('int8')
        use,score = decisions[:,0],decisions[:,1]
        sel = score>0
        owner = np.where(use==6,sky,np.where(use==5,hi,ids))[sel]
        dt = np.where(use==6,sky_age,np.where(use==5,age,0))[sel].astype('uint8')
        depth = np.where(use==5,hz,z)[sel]
        assert (owner>=0).all() and (dt<=t).all()
        assert not previous(t,8)[0].flat[f[sel]].any()
        assert np.all((depth>0)|(use[sel]==6))
        np.savez(file_at(FUSED,t),decision=decisions,flat=f[sel],owner=owner,age=dt,z=depth,
                 proof=proof[sel],hits=hits[sel])
    freeze(FUSED,back=8,future=0,check_lags=CHECKS,dependencies={d.name:digest(d/'frozen.json') for d in (HIST,VIS,CAND)})
    print('8 m source-only fusion frozen',N)


if __name__=='__main__':
    run()
