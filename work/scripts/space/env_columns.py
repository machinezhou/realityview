"""Check short low blind intervals using repeated ground returns and obstacle columns."""
import math
from yaw import relative,rotate
from numba import njit,prange
from common import np,BASE,N,camera,isolate,verify,digest,file_at,freeze
from environment import STUDY,CAND,setup_view,grid_for,check_sources,rig_table
from env_visibility import inspect
from env_history import HIST
from env_fusion import FUSED
from env_motion import MOTION
from env_recheck import FINAL,change,LAGS
from env_texture import SAFE,risks,choose
from env_history import LAGS as TEX_TIMES
from paired_common import FC

COLS = STUDY/'env_columns8'


@njit(cache=True)
def observe(t,dist,vec,mounts,low,last,prev,obstacle,world):
    for j in range(4):
        for y in range(0,dist.shape[1],2):
            for x in range(0,dist.shape[2],2):
                s = dist[j,y,x]
                if not .25<s<65:
                    continue
                h = vec[j,y,x,2]*s+mounts[j,2,3]
                if not -.16<h<2.4:
                    continue
                a,b = rotate(world,vec[j,y,x,0],vec[j,y,x,1])
                i = round((a*s+mounts[j,0,3]-low[0])*10)
                k = round((b*s+mounts[j,1,3]-low[1])*10)
                if not (0<=i<last.shape[0] and 0<=k<last.shape[1]):
                    continue
                if h>.20:
                    obstacle[i,k] = t
                elif last[i,k]!=t:
                    prev[i,k] = last[i,k]
                    last[i,k] = t


@njit(cache=True)
def supported(t,x,y,low,prev,obstacle):
    u,v = round((x-low[0])*10),round((y-low[1])*10)
    if u<3 or v<3 or u+3>=prev.shape[0] or v+3>=prev.shape[1]:
        return False
    cells = 0
    for i in range(u-3,u+4):
        for j in range(v-3,v+4):
            if obstacle[i,j]>=t-50:
                return False
            if abs(i-u)<=2 and abs(j-v)<=2 and prev[i,j]>=t-50:
                cells += 1
    return cells>=9


@njit(cache=True,parallel=True)
def gaps(t,f,z,grid,origin,poses,fields,change_mask,low,prev,obstacle,focal,world):
    result = np.zeros(len(f),np.uint8)
    for i in prange(len(f)):
        ray = grid[f[i]]
        length = z[i]*math.sqrt(ray[0]**2+ray[1]**2+ray[2]**2)
        # Bound the exception to a short section above independently observed ground.
        nmax = max(1,math.ceil(length/.15))
        end = 1-(.12+.009*length)/length
        ok = True
        blind = 0
        for n in range(nmax,0,-1):
            s = z[i]*n/nmax*end
            x,y,h = origin[0]+s*ray[0],origin[1]+s*ray[1],origin[2]+s*ray[2]
            ego = -2.6<x<2.65 and abs(y)<1.25
            if (ego and h<1.85) or (h<4.2 and change(change_mask,x,y)):
                ok = False
                break
            here = inspect(x,y,h,poses[0],fields[0],focal,False)
            if (here>0 and here&1) or (here<0 and ego):
                continue
            count = 0
            for j in range(1,len(poses)):
                seen = inspect(x,y,h,poses[j],fields[j],focal,False)
                if seen>0 and seen&2:
                    count += 1
                    if count==2:
                        break
            if count>=2:
                continue
            blind += 1
            a,b = rotate(world,x,y)
            if not (.08<h<1.25 and blind<=6 and supported(t,a+world[0,3],b+world[1,3],low,prev,obstacle)):
                ok = False
                break
        if ok:
            result[i] = blind+1
    return result


def run(*, motion=MOTION, final=FINAL, safe=SAFE, cols=COLS):
    isolate()
    rig = camera()
    poses = check_sources()
    from yaw import level_path
    level_path(poses)
    for p in (FUSED,HIST,CAND,motion,safe,final):
        verify(p)
    target = setup_view(rig,8)
    grid = grid_for(rig).reshape(-1,3)
    fields = np.stack([np.load(BASE/f'distance/{t:03d}.npy',mmap_mode='r') for t in range(N)])
    vec,factor = rig_table(rig)
    risk = risks(rig,vec,factor,fields,motion)
    low = poses[:,:2,3].min(0)-70
    shape = tuple(np.ceil((poses[:,:2,3].max(0)+70-low)*10).astype(int))
    last,prev,obstacle = [np.full(shape,-200,'int16') for _ in range(3)]
    cols.mkdir()
    for t in range(N):
        observe(t,fields[t],vec,poses[t]@rig['mounts'],low,last,prev,obstacle,poses[t])
        with np.load(file_at(CAND,t)) as a,np.load(file_at(FUSED,t)) as b, np.load(file_at(HIST,t)) as h:
            f,z,ids = a['f8'],a['z8'],a['id8']
            mode = b['decision'][:,0]
            hits = np.zeros(len(f),'uint8')
            hits[h['i']] = h['hits']
            age = np.zeros_like(hits)
            k = mode[h['i']]==5
            ii = h['i'][k]
            ids[ii],z[ii],age[ii] = h['ids'][k],h['z'][k],h['age'][k]
        with np.load(file_at(final,t)) as p,np.load(file_at(motion,t)) as m:
            why = p['why']
            dynamic = m['dynamic']
        height = target[2,3]+grid[f,2]*z
        select = (why==-7)&(hits>=4)&(abs(height)<.18)&(z>0)&(mode<6)
        lags = [0]+[l for l in LAGS if l<=t]
        cams = (np.linalg.inv(poses[t])@poses[t-np.asarray(lags)])[:,None]@rig['mounts']
        answer = gaps(t,f[select],z[select],grid,target[:3,3],cams,fields[t-np.asarray(lags)],
                      dynamic,low,prev,obstacle,FC,poses[t])
        idx = np.flatnonzero(select)[answer>0]
        times = np.asarray([0]+[l for l in TEX_TIMES if l<=t],'i')
        transforms = relative(poses,t,times)
        cams = transforms[:,None]@rig['mounts']
        color,dt,flags = choose(t,f[idx],ids[idx],age[idx],z[idx],mode[idx],grid,target[:3,3],
                                cams,vec,target[:3,:3]@rig['mid_k'].T,fields,risk,times,FC,transforms)
        take = color>=0
        j = idx[take]
        with np.load(file_at(safe,t)) as a:
            assert not np.intersect1d(f[j],a['flat']).size
        np.savez(file_at(cols,t),flat=f[j],owner=color[take],age=dt[take],z=z[j],kind=mode[j],
                 steps=answer[answer>0][take]-1,support=hits[j])
    freeze(cols,prior=digest(safe/'frozen.json'),motion=digest(motion/'frozen.json'),back=8,future=0,lag=50)
    print('8 m low visibility exceptions verified',N)


if __name__=='__main__':
    run()
