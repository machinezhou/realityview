"""Read-only replay of exactly those sight tests that rejected a verified raw pixel."""
import math
from pathlib import Path
from numba import njit
from common import BASE,N,np,camera,digest,meta,save
from environment import grid_for,setup_view,check_sources
from env_visibility import inspect
from env_recheck import LAGS
from paired_common import FC
from truth_match import REVIEW


@njit(cache=True)
def explain(f,z,grid,origin,mounts,dist,fc):
    # Mirror env_recheck.attempt after its prior tests. Every input row
    # here has a frozen -7, so no earlier motion veto could have fired.
    rows = np.zeros((len(f),5),np.float64)
    for i in range(len(f)):
        ray = grid[f[i]]
        s = z[i]
        length = s*math.sqrt(ray[0]**2+ray[1]**2+ray[2]**2)
        steps = max(1,math.ceil(min(length,32.)/.21+max(0.,length-32.)/.55))
        end = 1-(.12+.009*length)/length
        for n in range(steps,0,-1):
            a = s*n/steps*end
            x,y,h = origin[0]+a*ray[0],origin[1]+a*ray[1],origin[2]+a*ray[2]
            ego = -2.6<x<2.65 and abs(y)<1.25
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
                rows[i,0] = v
                rows[i,1] = count
                rows[i,2] = a
                rows[i,3] = length*(1-a/s)
                rows[i,4] = n==steps
                break
    return rows


def run():
    p = dict(np.load(REVIEW/'points.npz'))
    assert digest(REVIEW/'visibility.npz')==meta(REVIEW/'verification.json')['file']
    direct = np.load(REVIEW/'visibility.npz')['direct'][:,5]
    matched = direct&(p['cause']==6)
    assert int(matched.sum())==51783
    rig = camera()
    trajectory = check_sources()
    rays = grid_for(rig).reshape(-1,3)
    origin = setup_view(rig,8)[:3,3]
    result = np.zeros((len(direct),5),'d')
    for t in range(N):
        lags = [0]+[lag for lag in LAGS if t>=lag]
        transforms = np.linalg.inv(trajectory[t::-1])@trajectory[t]
        poses = np.linalg.inv(transforms[lags])[:,None]@rig['mounts']
        poses[0] = rig['mounts']
        dist = np.stack([np.load(BASE/f'distance/{t-lag:03d}.npy',mmap_mode='r') for lag in lags])
        ix = matched&(p['t']==t)
        result[ix] = explain(p['f'][ix],p['proposal'][ix],rays,origin,poses,dist,FC)
    assert (result[matched,2]>0).all()
    # A replayed high-camera depth is an independent first-surface test.
    # Use a positive margin to exclude tiny differences at the endpoint.
    clear = matched&(result[:,2]+.025+.002*p['z']<p['z'])
    first = result[:,4]==1
    stats = dict(rows=int(matched.sum()),before_first_surface=int(clear.sum()),
                 first_step=int(first.sum()),before_and_first=int((clear&first).sum()),
                 prior_clear_count=np.bincount(result[matched,1].astype('i')).tolist(),
                 flags={str(int(v)):int((matched&(result[:,0]==v)).sum()) for v in np.unique(result[matched,0])},
                 code=digest(Path(__file__)),verification=digest(REVIEW/'verification.json'))
    assert not (REVIEW/'veto.npz').exists()
    np.savez_compressed(REVIEW/'veto.npz',result=result,clear=clear)
    stats['file'] = digest(REVIEW/'veto.npz')
    save(REVIEW/'veto.json',stats)
    print(stats)


if __name__=='__main__':
    run()
