"""Second-stage research candidates for all surfaces, current and strictly past."""
import math
import sys
from pathlib import Path

from numba import njit
from common import (np, cv, N, SIZE, BASE, camera, frame, isolate, digest, file_at,
                    verify, freeze, save, meta, rays)
from paired_common import FC, RIG, FACES, k_matrix, pose, pixels
from paired_lenses import EXPOSURE, make_grid
from surface import points, target_vectors
from roadview import DEST, setup_view
from road_rays import CHECKED

STUDY = BASE/'study'
GEOM = STUDY/'env_cal'
CAND = STUDY/'env_candidates'
VIEWS = (8,)
AGES = (5,10,15,20,30,50)


def pack():
    """Only static intrinsics and relative face rotations of the source cameras."""
    rig = camera()
    all_specs = meta(EXPOSURE/'rgb/sensors.json')
    specs = {n+'_'+f:all_specs[n+'_'+f] for n in RIG for f in FACES}
    vec = np.zeros((4,SIZE,SIZE,3),'f')
    factor = np.zeros(vec.shape[:-1],'f')
    for j,groups in enumerate(make_grid(specs)):
        np.testing.assert_allclose(pose(specs[RIG[j]+'_forward']),rig['mounts'][j])
        for name,y,x,uv,inv in groups:
            s = specs[name]
            k = k_matrix(*s['wh'],s['fov'])
            vec[j,y,x] = (np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(k).T
                          @pose(s)[:3,:3].T)/inv[:,None]
            factor[j,y,x] = 1/inv
    GEOM.mkdir()
    np.savez(GEOM/'lut.npz',vec=vec,factor=factor)
    save(GEOM/'index.json',dict(table=digest(GEOM/'lut.npz'),script=digest(Path(__file__)),
                                  inputs=sorted(specs),rig=rig['mounts'].tolist()))


def rig_table(rig):
    proof = meta(GEOM/'index.json')
    np.testing.assert_array_equal(rig['mounts'],proof['rig'])
    assert digest(GEOM/'lut.npz')==proof['table']
    with np.load(GEOM/'lut.npz') as f:
        return f['vec'],f['factor']


def grid_for(rig):
    y,x = np.mgrid[:480,:832].astype('f')
    return np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(rig['mid_k']).T@rig['mid'][:3,:3].T


def previous(t,back):
    with np.load(file_at(DEST,t)) as a,np.load(file_at(CHECKED,t)) as mask:
        assert back==8
        ids = a['base8']
        use = mask[str(back)]
        idx,owner,w,z = [a[k+str(back)][use] for k in 'ipwz']
    good = ids>=0
    assert not good.flat[idx].any()
    good.flat[idx] = True
    return good,ids,idx,owner,w,z


def check_sources():
    ref = verify(DEST)
    assert verify(CHECKED)['projection']==digest(DEST/'frozen.json')
    assert digest(STUDY/'native5/pose.npy')==meta(STUDY/'native5/frozen.json')['pose']
    for i,h in enumerate(ref['source_range']):
        assert digest(BASE/f'distance/{i:03d}.npy')==h
    return np.load(STUDY/'native5/pose.npy')


@njit(cache=True)
def raster(uvz,d,axis,alt,holes,n):
    """Z test against all current lenses. Use one native texel, even on a face."""
    h,w = holes.shape
    z = np.zeros((h,w),'f')
    ids = np.full((h,w),-1,np.int32)
    mode = np.zeros((h,w),np.uint8)
    cost = np.zeros((h,w),'f')
    for a in range(len(d)):
        x,y,s = uvz[a]
        if s<=0:
            continue
        i,j = round(x),round(y)
        if 0<=i<w and 0<=j<h and holes[j,i]:
            rank = (x-i)**2+(y-j)**2+.001*d[a]
            old = z[j,i]
            eps = .018+.003*s
            if old==0 or s<old-eps or (s<old+eps and rank<cost[j,i]):
                z[j,i],ids[j,i],mode[j,i],cost[j,i] = s,a,1,rank
    for a in range(len(d)-n-1):
        if uvz[a,2]<=0 or a%n==n-1 or a//n%n==n-1:
            continue
        b,c,e = a+1,a+n,a+n+1
        if min(uvz[b,2],uvz[c,2],uvz[e,2])<=0:
            continue
        lo,hi = min(d[a],d[b],d[c],d[e]),max(d[a],d[b],d[c],d[e])
        # Test continuity in 3D. Across grazing surfaces allow large changes
        # only on a horizontal layer or with independent gradient support.
        family = 2
        if hi-lo>.045+.035*lo:
            if max(alt[a],alt[b],alt[c],alt[e])-min(alt[a],alt[b],alt[c],alt[e])<.025:
                family = 3
            else:
                if hi>1.55*lo or a%n==0 or a//n%n==0 or a%n>=n-2 or a//n%n>=n-2:
                    continue
                cont = True
                for j,step in ((a,1),(a,n),(c,1),(b,n)):
                    if abs(d[j+step]-d[j])<.02*lo:
                        continue
                    l,r = d[j-step],d[j+step*2]
                    if min(l,r)<.25 or max(l,r)>120:
                        cont = False
                        break
                    # Inverse range is locally affine on a planar surface.
                    g = 1/d[j+step]-1/d[j]
                    if max(abs(1/d[j]-1/l-g),abs(1/r-1/d[j+step]-g))>.024/lo:
                        cont = False
                        break
                if not cont:
                    continue
                family = 4
        ax,ay,az = uvz[a]
        ex,ey,ez = uvz[e]
        for p in (b,c):
            px,py,pz = uvz[p]
            x0,x1 = max(0,math.ceil(min(ax,px,ex))),min(w-1,math.floor(max(ax,px,ex)))
            y0,y1 = max(0,math.ceil(min(ay,py,ey))),min(h-1,math.floor(max(ay,py,ey)))
            if x1<x0 or y1<y0 or x1-x0>18 or y1-y0>18:
                continue
            det = (py-ey)*(ax-ex)+(ex-px)*(ay-ey)
            if abs(det)<1.e-6:
                continue
            for j in range(y0,y1+1):
                for i in range(x0,x1+1):
                    if not holes[j,i]:
                        continue
                    wa = ((py-ey)*(i-ex)+(ex-px)*(j-ey))/det
                    wp = ((ey-ay)*(i-ex)+(ax-ex)*(j-ey))/det
                    we = 1-wa-wp
                    if min(wa,wp,we)<-1.e-6:
                        continue
                    wa,wp,we = wa/az,wp/pz,we/ez
                    s = 1/(wa+wp+we)
                    old = z[j,i]
                    eps = .018+.003*s
                    if old>0 and s>=old+eps:
                        continue
                    wa,wp,we = wa*axis[a],wp*axis[p],we*axis[e]
                    top = max(wa,wp,we)
                    rank = 2-top/(wa+wp+we)+.012*abs(det)
                    if old==0 or s<old-eps or rank<cost[j,i]:
                        source = a if top==wa else p if top==wp else e
                        z[j,i],ids[j,i],mode[j,i],cost[j,i] = s,source,family,rank
    return z,ids,mode


@njit(cache=True)
def past_points(d,vec,offset,k,holes):
    """Past hits must land on this pixel with no enlargement."""
    h,w = holes.shape
    z = np.zeros((h,w),'f')
    ids = np.full((h,w),-1,np.int32)
    n = len(d)//4
    for a in range(len(d)):
        r = d[a]
        if not .25<r<=120:
            continue
        s = vec[a,2]*r+offset[a//n,2]
        if s<.1:
            continue
        i = round(k[0,2]+k[0,0]*(vec[a,0]*r+offset[a//n,0])/s)
        if not 0<=i<w:
            continue
        j = round(k[1,2]+k[1,1]*(vec[a,1]*r+offset[a//n,1])/s)
        if 0<=j<h and holes[j,i] and (z[j,i]==0 or s<z[j,i]):
            z[j,i],ids[j,i] = s,a
    return z,ids


@njit(cache=True)
def consensus(zs,indices,colors,ages):
    # Distinct capture times, close optical depths and similar physical RGBs.
    # The nearest confirmed cluster wins. Its newest member supplies the colour.
    n,h,w = zs.shape
    best = np.zeros((h,w),'f')
    index = np.full((h,w),-1,np.int32)
    time = np.zeros((h,w),np.uint8)
    proof = np.zeros((h,w),np.uint8)
    for y in range(h):
        for x in range(w):
            for j in range(n-1):
                s = zs[j,y,x]
                if s<=0 or (best[y,x]>0 and best[y,x]<s+.04+.01*s):
                    continue
                for k in range(j+1,n):
                    ss = zs[k,y,x]
                    if ss<=0 or abs(s-ss)>.055+.009*s:
                        continue
                    e = 0.
                    for c in range(3):
                        e += abs(float(colors[j,y,x,c])-float(colors[k,y,x,c]))
                    if e>80:
                        continue
                    best[y,x],index[y,x] = s,indices[j,y,x]
                    time[y,x],proof[y,x] = ages[j],ages[k]
                    break
    return best,index,time,proof


def sky_table(grid,mounts):
    # Only the actual angular sample in this lens can supply its far-field colour.
    choices = []
    for j,m in enumerate(mounts):
        v = grid@m[:3,:3]
        uv = np.rint(pixels(v)).astype('i')
        x,y = uv[...,0],uv[...,1]
        ok = ((x-383.5)**2+(y-383.5)**2<384**2)&(grid[...,2]>.01)
        choices.append(np.where(ok,(j*SIZE+y)*SIZE+x,-1))
    return np.stack(choices)


def generate():
    isolate()
    rig = camera()
    poses = check_sources()
    vec,factor = rig_table(rig)
    origins = rig['mounts'][:,:3,3]
    cams = {b:setup_view(rig,b) for b in VIEWS}
    now = {b:target_vectors(vec,origins,cams[b]) for b in VIEWS}
    k = rig['mid_k']
    grid = grid_for(rig)
    sky = sky_table(grid,rig['mounts'])
    CAND.mkdir()
    for t in range(N):
        dist = np.load(BASE/f'distance/{t:03d}.npy')
        alt = (origins[:,2,None,None]+vec[...,2]*dist).ravel()
        axis = (factor*dist).ravel()
        sky_id = np.full(grid.shape[:2],-1,'i')
        sky_count = np.zeros_like(sky_id,'uint8')
        for i in sky:
            usable = (i>=0)&(axis[i]>999)
            sky_id[usable&(sky_id<0)] = i[usable&(sky_id<0)]
            sky_count += usable
        record = {}
        for b in VIEWS:
            holes = ~previous(t,b)[0]
            uvz = points(dist.ravel(),*now[b],k,832,480,np.empty(0,'f'))
            z,idx,kind = raster(uvz,dist.ravel(),axis,alt,holes,SIZE)
            history = []
            for age in AGES:
                if age>t:
                    break
                data = np.load(BASE/f'distance/{t-age:03d}.npy',mmap_mode='r')
                m = np.linalg.inv(poses[t-age])@poses[t]@cams[b]
                # Pure translation over this straight road. Always verify before reusing vectors.
                if np.max(abs(m[:3,:3]-cams[b][:3,:3]))<1.e-7:
                    vectors = now[b][0]
                    offsets = (origins-m[:3,3])@m[:3,:3]
                else:
                    vectors,offsets = target_vectors(vec,origins,m)
                hz,hi = past_points(data.ravel(),vectors,offsets,k,holes)
                history.append((hz,hi,frame(t-age).reshape(-1,3)[hi]))
            if len(history)>=2:
                hz,hi,age,proof = consensus(*[np.stack(q) for q in zip(*history)],np.asarray(AGES,'i'))
            else:
                hz,hi = np.zeros_like(z),np.full_like(idx,-1)
                age,proof = np.zeros_like(kind),np.zeros_like(kind)
            # Freeze proposals separately from acceptance and independent evaluation.
            f = np.flatnonzero(holes).astype('i')
            for name,array in dict(z=z,id=idx,mode=kind,hz=hz,hid=hi,age=age,proof=proof,
                                   sky=sky_id,sky_count=sky_count).items():
                record[f'{name}{b}'] = array.ravel()[f]
            record[f'f{b}'] = f
        np.savez(file_at(CAND,t),**record)
    freeze(CAND,baseline=digest(CHECKED/'frozen.json'),geometry=digest(GEOM/'index.json'),
           poses=digest(STUDY/'native5/pose.npy'),views=VIEWS,ages=AGES,future=0,seed=None)
    print('Frozen per-pixel source proposals',N)


if __name__=='__main__':
    assert sys.argv[1:] in (['pack'],['generate'])
    pack() if sys.argv[1]=='pack' else generate()
