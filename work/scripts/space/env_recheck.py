"""Recover stationary surfaces visible from previous positions, guard potential actors."""
import math
from numba import njit, prange
from common import np,BASE,N,camera,isolate,verify,digest,file_at,freeze
from environment import STUDY,CAND,setup_view,grid_for,check_sources,previous
from env_visibility import inspect
from env_history import HIST
from env_fusion import FUSED
from env_motion import MOTION,column,OFFSET
from paired_common import FC

FINAL = STUDY/'env_static8'
LAGS = (3,6,9,12,15,18,21,25,30,36,43,50)


@njit(cache=True)
def change(mask,x,y):
    i,j = column(x,y)
    return 0<=i<2*OFFSET and 0<=j<2*OFFSET and mask[i,j]>0


@njit(cache=True,parallel=True)
def attempt(f,z,mode,status,obs,agree,age,hits,rays,origin,mounts,dist,motion,transforms,fc):
    why = np.zeros(len(f),np.int8)
    for i in prange(len(f)):
        if not mode[i] or status[i] in (-4,-5,-1):
            continue
        ray = rays[f[i]]
        norm = math.sqrt(ray[0]**2+ray[1]**2+ray[2]**2)
        s = z[i] if mode[i]!=6 else 98/norm
        length = s*norm
        x,y,h = origin[0]+s*ray[0],origin[1]+s*ray[1],origin[2]+s*ray[2]
        if mode[i]==5 and h<4.2:
            # Test historical texel in the coordinate frame of its own capture.
            tr = transforms[age[i]]
            a = tr[0,0]*x+tr[0,1]*y+tr[0,2]*h+tr[0,3]
            b = tr[1,0]*x+tr[1,1]*y+tr[1,2]*h+tr[1,3]
            if change(motion[age[i]],a,b) or change(motion[0],x,y):
                why[i] = -6
                continue
        if status[i]>0:
            why[i] = 1
            continue
        if mode[i]==5 and hits[i]<3:
            continue
        # Only recover from a failed sightline, never a free-space contradiction.
        if mode[i]<5 and not (agree[i] or obs[i]&4):
            continue
        steps = max(1,math.ceil(min(length,32.)/.21+max(0.,length-32.)/.55))
        end = 1-(.12+.009*length)/length
        reason = 2
        for n in range(steps,0,-1):
            a = s*n/steps*end
            x,y,h = origin[0]+a*ray[0],origin[1]+a*ray[1],origin[2]+a*ray[2]
            ego = -2.6<x<2.65 and abs(y)<1.25
            if (ego and h<1.85) or (h<4.2 and change(motion[0],x,y)):
                reason = -6
                break
            v = inspect(x,y,h,mounts[0],dist[0],fc,False)
            if (v>0 and v&1) or (v<0 and ego):
                continue
            count = 0
            for j in range(1,len(mounts)):
                old = inspect(x,y,h,mounts[j],dist[j],fc,False)
                if old>0 and old&2:
                    count += 1
                    if count==2:
                        break
            if count<2:
                reason = -7
                break
        why[i] = reason
    return why


def run(*, motion=MOTION, final=FINAL):
    isolate()
    rig = camera()
    trajectory = check_sources()
    ref = verify(FUSED)
    for folder in (CAND,HIST):
        assert ref['dependencies'][folder.name]==digest(folder/'frozen.json')
        verify(folder)
    verify(motion)
    origin = setup_view(rig,8)[:3,3]
    rays = grid_for(rig).reshape(-1,3)
    changes = np.stack([np.load(file_at(motion,t))['dynamic'] for t in range(N)])
    final.mkdir(exist_ok=True)
    assert not any(final.iterdir())
    for t in range(N):
        lags = [0]+[lag for lag in LAGS if t>=lag]
        transforms = np.linalg.inv(trajectory[t::-1])@trajectory[t]
        poses = np.linalg.inv(transforms[lags])[:,None]@rig['mounts']
        poses[0] = rig['mounts']
        dist = np.stack([np.load(BASE/f'distance/{t-lag:03d}.npy',mmap_mode='r') for lag in lags])
        with np.load(file_at(FUSED,t)) as p,np.load(file_at(CAND,t)) as c,np.load(file_at(HIST,t)) as hist:
            mode,status,obs,match = p['decision'].T
            f,z,owner = c['f8'],c['z8'],c['id8']
            age,proof,hits = [np.zeros(len(f),'uint8') for _ in range(3)]
            sx = mode==6
            owner[sx] = c['sky8'][sx]
            sky = hist['sky']
            take = sx[sky]
            owner[sky[take]] = hist['sid'][take]
            age[sky[take]] = hist['sage'][take]
            i = hist['i']
            take = mode[i]==5
            j = i[take]
            owner[j],z[j],age[j],proof[j],hits[j] = [hist[k][take] for k in ('ids','z','age','proof','hits')]
            np.testing.assert_array_equal(owner[status>0],p['owner'])
            np.testing.assert_array_equal(age[status>0],p['age'])
        why = attempt(f,z,mode,status,obs,match,age,hits,rays,origin,poses,dist,
                      changes[t::-1],transforms,FC)
        use = why>0
        assert (owner[use]>=0).all() and (age[use]<=t).all()
        assert np.all((z[use]>0)|(mode[use]==6)) and not previous(t,8)[0].flat[f[use]].any()
        np.savez(file_at(final,t),flat=f[use],owner=owner[use],age=age[use],z=z[use],kind=mode[use],
                 proof=proof[use],hits=hits[use],why=why)
    freeze(final,back=8,future=0,checks=LAGS,dependencies={p.name:digest(p/'frozen.json') for p in (motion,FUSED)})
    print('Frozen 8 m stationary recheck',N)


if __name__=='__main__':
    run()
