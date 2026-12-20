"""Retry sparse low faces without using the first exposure as the only colour reference."""
from yaw import relative,source_xy
from numba import njit,prange
from common import N,np,cv,file_at,verify,freeze,digest
from environment import STUDY,grid_for
from paired_common import FC
from env_recheck import change
from env_visibility import inspect
from recover_samples import SAMPLES,H,W,HORIZON,isolated,load_rig,inputs
from recover_sight import SIGHT,known_depth,corridor
from recover_faces import FACES,footprint
from recover_volume import blocked
from recover_finish import PATHS,FINAL,KEYS,proposals

RESULT = STUDY/'recovery_result8'


@njit(cache=True,parallel=True)
def check(t,f,z,ref,org,grid,cams,vec,dist,k,raw,guards,limit,priority,transforms):
    out = np.zeros((len(f),9),np.float32)
    for i in prange(len(f)):
        ray,s = grid[f[i]],z[i]
        if blocked(ray,org,s,limit):
            continue
        x,y,h = org+ray*s
        u,v = f[i]%W,f[i]//W
        close = 0
        obstacle = False
        for dy in range(-2,3):
            for dx in range(-2,3):
                if not (0<=u+dx<W and 0<=v+dy<H):
                    continue
                a = f[i]+dy*W+dx
                if ref[a]<=0:
                    continue
                dh = org[2]+ref[a]*grid[a,2]-h
                if dh>.10:
                    obstacle = True
                if abs(dh)<.035:
                    close += 1
        if obstacle or close<6:
            continue
        obs = inspect(x,y,h,cams[0],dist[t],FC,True)
        if obs<0 or (obs&2 and not obs&4):
            continue
        gap,total,extra = corridor(t,ray,org,s,cams,dist,priority)
        if gap<0 or gap>2.05 or total>2.65:
            continue
        candidates = np.empty((len(cams),5),np.float64)
        n = 0
        for lag in range(len(cams)):
            a,b = source_xy(transforms[lag],x,y)
            if change(guards[t-lag],a,b):
                continue
            best = 4.
            for j in range(4):
                idx,depth,cost,kind = footprint(u,v,s,x,y,h,cams[lag],vec,dist[t-lag],k,org,j,transforms[lag])
                if idx>=0 and cost<best:
                    candidates[n,0] = idx
                    candidates[n,1] = depth
                    candidates[n,2] = cost
                    candidates[n,3] = kind
                    candidates[n,4] = lag
                    best = cost
            if best<4.:
                n += 1
        best = 1.e5
        for j in range(n):
            idx,dep,cost,kind,lag = candidates[j]
            votes,first,last = 0,51,0
            for m in range(n):
                key,age = int(candidates[m,0]),int(candidates[m,4])
                err = 0.
                for c in range(3):
                    err += abs(float(raw[t-int(lag),int(idx),c])-float(raw[t-age,key,c]))
                if err<=66 and abs(dep-candidates[m,1])<.02+.004*s:
                    votes += 1
                    first = min(first,age)
                    last = max(last,age)
            if votes<3 or last-first<4 or 2*votes<n:
                continue
            rank = cost+.008*lag-.12*votes
            if rank<best and not blocked(ray,org,dep,limit):
                best = rank
                out[i,0] = idx
                out[i,1] = lag
                out[i,2] = dep
                out[i,3] = kind+6
                out[i,4] = votes
                out[i,5] = n
                out[i,6] = gap
                out[i,7] = close
                out[i,8] = cost
    return out


def run():
    isolated()
    rig,poses,view,k,vec,_ = load_rig()
    dist,raw,guard = inputs()
    cfg = verify(FINAL)
    for path in PATHS:
        assert cfg['dependencies'][path.name]==digest(path/'frozen.json')
        verify(path)
    grid = grid_for(rig).reshape(-1,3)
    RESULT.mkdir()
    counts = np.zeros(11,'int64')
    for t in range(N):
        with np.load(file_at(FINAL,t)) as a,np.load(file_at(SAMPLES,t)) as b, \
             np.load(file_at(SIGHT,t)) as s,np.load(file_at(FACES,t)) as l:
            used = {key:a[key] for key in (*KEYS,'original','first')}
            f,r,mesh,cause = b['f'],b['rows'],b['mesh'],b['why']
            limit,first = l['limit'],s['decision']
        field = known_depth(t,rig,view,vec,dist[t])[1]
        ref,z,query = proposals(t,field,grid,view[:3,3],f,r,mesh)
        take = ~np.isin(f,used['flat'])&(abs(view[2,3]+z*grid[f,2])<.23)
        steps = np.arange(min(t,HORIZON)+1)
        transforms = relative(poses,t,steps)
        cams = transforms[:,None]@rig['mounts']
        cams[0] = rig['mounts']
        pref = [v for v in (3,8,14,21,30,40,50) if v<=t]
        priority = np.asarray(pref+[v for v in steps[1:] if v not in pref],'i')
        answer = check(t,f[take],z[take],ref,view[:3,3],grid,cams,vec,dist,k,raw,guard,limit,priority,transforms)
        yes = answer[:,3]>0
        at = np.flatnonzero(take)[yes]
        values = answer[yes]
        extra = dict(flat=f[at],owner=values[:,0].astype('i'),age=values[:,1].astype('B'),
                     z=values[:,2],kind=values[:,3].astype('B'),original=cause[at],first=first[at])
        result = {key:np.concatenate((used[key],extra[key])) for key in used}
        assert np.unique(result['flat']).size==len(result['flat'])
        counts += np.bincount(result['kind'],minlength=11)
        np.savez_compressed(file_at(RESULT,t),**result,proof=values[:,4:])
    freeze(RESULT,back=8,horizon=HORIZON,future=0,seed=None,prior=digest(FINAL/'frozen.json'),
           fields=['votes','views','gap','close','cost'])
    print('Merged observations',counts)


if __name__=='__main__':
    run()
