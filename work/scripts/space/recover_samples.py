"""Collect measured texels over the complete causal 8 m window, without target access."""

from yaw import relative,level_path
from numba import njit, prange

from common import BASE, N, SIZE, np, camera, frame, freeze, verify, isolate, file_at, digest
from environment import CAND, STUDY
from environment import rig_table, setup_view, check_sources, GEOM
from env_shift_project import GUARD, STATIC, TEXTURE, COLUMNS, ADD
from env_fusion import FUSED
from env_history import LAGS, HIST
from env_recheck import change

SAMPLES = STUDY/'recovery_samples8'
H, W = 480, 832
HORIZON = 50
FAR = 120.
DEPS = (CAND,HIST,FUSED,STATIC,GUARD,TEXTURE,COLUMNS,ADD)


def isolated():
    isolate()
    for name in ('truth_8m','review','rock_check','product'):
        assert not (BASE/name).exists(),name


def load_rig():
    rig = camera()
    poses = check_sources()
    level_path(poses)
    view = setup_view(rig,8)
    basis = view[:3,:3].astype('d')@rig['mid_k'].T
    vec,factor = rig_table(rig)
    return rig,poses,view,basis,vec,factor


def inputs():
    d = np.stack([np.load(BASE/f'distance/{s:03d}.npy',mmap_mode='r') for s in range(N)])
    raw = np.stack([frame(s).reshape(-1,3) for s in range(N)])
    guards = np.stack([np.load(file_at(GUARD,s))['dynamic'] for s in range(N)])
    return d,raw,guards


def unfilled(t):
    with np.load(file_at(CAND,t)) as a,np.load(file_at(FUSED,t)) as b,np.load(file_at(STATIC,t)) as c:
        f = a['f8']
        empty = np.zeros(H*W,bool)
        empty[f] = True
        for path in (TEXTURE,COLUMNS):
            with np.load(file_at(path,t)) as r:
                empty[r['flat']] = False
        with np.load(file_at(ADD,t)) as s:
            assert len(s['blocked'])==0
        keep = empty[f]
        assert np.array_equal(np.flatnonzero(empty),f[keep])
        mode,status = b['decision'][keep,:2].T
        why = c['why'][keep]
        cause = np.stack([mode==0,status==-1,status==-4,status==-5,
                         (why==0)&np.isin(status,[-2,-3]),why==-6,why==-7,why>0])
        assert (cause.sum(0)==1).all()
        return f[keep],a['z8'][keep],a['id8'][keep],a['mode8'][keep],cause.argmax(0).astype('B')


@njit(cache=True,parallel=True)
def project(t,dist,vectors,off,lookup,n,bases):
    # Independently keep the front layer at each instant. Compare physical
    # sample centres, not nominal fisheye rays or rounded-back search coordinates.
    steps = off.shape[0]
    depth = np.full((steps,n),1.e4,np.float32)
    owner = np.full((steps,n),-1,np.int32)
    cost = np.full((steps,n),1.,np.float32)
    for lag in prange(steps):
        src = dist[t-lag]
        b0 = bases[lag]
        for j in range(4):
            ox,oy,oz = off[lag,j]
            for y in range(SIZE):
                for x in range(SIZE):
                    r = src[j,y,x]
                    if not .25<r<=FAR:
                        continue
                    vx,vy,vz = vectors[j,y,x]
                    c = vx*b0[0,2]+vy*b0[1,2]+vz*b0[2,2]
                    b = vx*b0[0,1]+vy*b0[1,1]+vz*b0[2,1]
                    a = vx*b0[0,0]+vy*b0[1,0]+vz*b0[2,0]
                    z = c*r+oz
                    if z<.25:
                        continue
                    v = (b*r+oy)/z
                    if v<-.5 or v>=H-.5:
                        continue
                    u = (a*r+ox)/z
                    if u<-.5 or u>=W-.5:
                        continue
                    ix,iy = int(u+.5),int(v+.5)
                    i = lookup[iy,ix]
                    if i<0:
                        continue
                    e = (u-ix)**2+(v-iy)**2
                    prev = depth[lag,i]
                    eps = .005+.0005*z
                    if z<prev-eps or (z<prev+eps and e<cost[lag,i]):
                        depth[lag,i] = z
                        owner[lag,i] = (j*SIZE+y)*SIZE+x
                        cost[lag,i] = e
    return depth.T.copy(),owner.T.copy(),cost.T.copy()


@njit(cache=True)
def support(t,key,dist,vec,mounts,guard,raw):
    # One-sided depth and colour support. A sample near a silhouette is
    # allowed to have background neighbours but must have its own surface.
    j,y,x = key//SIZE**2,key//SIZE%SIZE,key%SIZE
    d = dist[t,j]
    r = d[y,x]
    a,b,c = vec[j,y,x]
    px,py,h = a*r+mounts[j,0,3],b*r+mounts[j,1,3],c*r+mounts[j,2,3]
    if -2.6<px<2.65 and abs(py)<1.25 and h<1.85:
        return -2
    if h<4.2 and change(guard[t],px,py):
        return -1
    if y<1 or y>=SIZE-1 or x<1 or x>=SIZE-1:
        return 0
    count = 0
    for dy in range(-1,2):
        for dx in range(-1,2):
            if (not dx and not dy) or abs(d[y+dy,x+dx]-r)>.045+.035*r:
                continue
            diff = 0.
            for k in range(3):
                diff += abs(float(raw[t,key,k])-float(raw[t,key+dy*SIZE+dx,k]))
            if diff<=120:
                count += 1
    return count


@njit(cache=True,parallel=True)
def layers(t,depth,ids,err,dist,vec,mounts,guards,raw,scheduled):
    # Measure stationary support from independent times. Do not let a bad
    # near or far proposal suppress a supported layer without a depth test.
    out = np.zeros((len(ids),13),np.float32)
    for i in prange(len(ids)):
        z = depth[i]
        owners = ids[i]
        valid = np.empty(len(z),np.int8)
        for lag,key in enumerate(owners):
            valid[lag] = -3 if key<0 else support(t-lag,key,dist,vec,mounts,guards,raw)
        best = 1.e4
        cost = 1.e5
        for lag,key in enumerate(owners):
            s = z[lag]
            if valid[lag]<0 or s>best+.025+.003*best:
                continue
            hits,first,last,similar,old,near,nclose = 0,51,0,0,0,0,0
            eps = .025+.003*s
            for q,idx in enumerate(owners):
                if valid[q]<0:
                    continue
                if z[q]<s-.08-.01*s:
                    near += 1
                if abs(z[q]-s)>eps:
                    continue
                hits += 1
                first = min(first,q)
                last = max(last,q)
                if scheduled[q]:
                    old += 1
                diff = 0.
                for c in range(3):
                    diff += abs(float(raw[t-q,idx,c])-float(raw[t-lag,key,c]))
                if diff<=78:
                    similar += 1
                    if q!=lag and abs(z[q]-s)<.5*eps:
                        nclose += 1
            # A single historical sample is not enough to establish stasis.
            if lag>0 and (similar<2 or last-first<2):
                continue
            rank = err[i,lag]+.0015*lag+.026*(8-valid[lag])-.015*min(similar,7)
            if lag==0:
                rank -= .045
            if s<best-eps or rank<cost:
                best,cost = s,rank
                out[i,0] = key
                out[i,1] = lag
                out[i,2] = s
                out[i,3] = hits
                out[i,4] = last-first
                out[i,5] = similar
                out[i,6] = valid[lag]
                out[i,7] = old
                out[i,8] = near
                out[i,9] = nclose
                out[i,10] = err[i,lag]
        out[i,11] = z[0] if owners[0]>=0 else 0
        out[i,12] = valid[0]
    return out


def run():
    isolated()
    rig,poses,view,k,vec,_ = load_rig()
    for p in DEPS:
        verify(p)
    SAMPLES.mkdir()
    dist,raw,guards = inputs()
    mounts = rig['mounts']
    counts = np.zeros(4,'int64')
    scheduled = np.isin(np.arange(HORIZON+1),(0,*LAGS))
    for t in range(N):
        f,mesh,mid,mode,why = unfilled(t)
        lookup = np.full((H,W),-1,'i')
        lookup.flat[f] = np.arange(len(f))
        steps = np.arange(min(t,HORIZON)+1)
        transforms = relative(poses.astype('d'),t,steps)
        bases = transforms[:,:3,:3].transpose(0,2,1)@k
        off = ((transforms[:,None]@mounts)[:,:,:3,3]-view[:3,3])@k
        z,owner,error = project(t,dist,vec,off,lookup,len(f),bases)
        rows = layers(t,z,owner,error,dist,vec,mounts,guards,raw,scheduled)
        hit = rows[:,2]>0
        assert np.all(rows[hit,1]<=min(t,HORIZON))
        np.savez(file_at(SAMPLES,t),f=f,mesh=mesh,mid=mid,mode=mode,why=why,rows=rows)
        counts += [len(f),int(hit.sum()),int((hit&(rows[:,7]==0)).sum()),int((hit&(mesh>0)).sum())]
    freeze(SAMPLES,back=8,horizon=HORIZON,future=0,seed=None,projection=digest(GEOM/'index.json'),
           pose=digest(STUDY/'native5/pose.npy'),dependencies={d.name:digest(d/'frozen.json') for d in DEPS})
    print('empty, layers, skipped-only, coexisting with current',counts)


if __name__=='__main__':
    run()
