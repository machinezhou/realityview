"""2.1 follow-up. Reopen native candidates, then sample supported ground faces.
Only the source camera streams, static rig, source ranges and frozen projections are visible.
"""
import math

from numba import njit
from common import (BASE, N, SIZE, np, cv, camera, isolate, rays, frame, file_at, verify, freeze, digest)
from surface import points, target_vectors, texture_score, render
from memory import crosscheck
from paired_common import FC

DEST = BASE/'study/roadview'
VIEWS = (10,8,6)


def setup_view(rig,back):
    target = rig['mid'].copy()
    target[0,3] += 10-back
    return target


def samples(rig):
    # paired_capture.setup + paired_lenses.make_grid: each cube face is a signed
    # permutation of camera axes. Recover the integer ray at which RGB was read.
    # d is the cube Z divided by the major component of the nominal unit ray.
    ray,valid = rays()
    q = np.max(abs(ray),axis=2,keepdims=True)
    focal = 240/np.tan(np.deg2rad(93/2))
    scaled = (np.rint(ray/q*focal+239.5)-239.5)*q/focal
    actual = np.where(abs(ray)==q,ray,scaled)
    actual[~valid] = 0
    def rotate(v):
        return np.stack([v @ m[:3,:3].T for m in rig['mounts']]).astype('f')
    return rotate(ray),rotate(actual),np.maximum(ray[...,2],0)


@njit(cache=True)
def local_faces(uvz,height,width,open_pixels,az):
    # One proposal per pixel after cross-lens comparisons. Dense samples take
    # precedence over interpolation. Never grow a patch from an earlier repair.
    h,w = open_pixels.shape
    index = np.full((h,w,3),-1,np.int32)
    weights = np.zeros((h,w,3),np.float32)
    score = np.full((h,w),1.e8,np.float32)
    z = np.zeros((h,w),np.float32)
    for a in range(len(height)-width-1):
        if uvz[a,2]<=0 or abs(height[a])>.18 or a%width==width-1 or a//width%width==width-1:
            continue
        b,c,d = a+1,a+width,a+width+1
        if min(uvz[b,2],uvz[c,2],uvz[d,2])<=0:
            continue
        # Four samples must belong to one near-horizontal layer. A curb,
        # vehicle side or missing source range breaks connectivity here.
        lo = min(height[a],height[b],height[c],height[d])
        hi = max(height[a],height[b],height[c],height[d])
        if hi-lo>.035 or max(abs(lo),abs(hi))>.18:
            continue
        u0 = min(uvz[a,0],uvz[b,0],uvz[c,0],uvz[d,0])
        u1 = max(uvz[a,0],uvz[b,0],uvz[c,0],uvz[d,0])
        v0 = min(uvz[a,1],uvz[b,1],uvz[c,1],uvz[d,1])
        v1 = max(uvz[a,1],uvz[b,1],uvz[c,1],uvz[d,1])
        if u1-u0>18 or v1-v0>18:
            continue
        spacing = (u1-u0)**2+(v1-v0)**2
        for p in (a,b,c,d):
            u,v,s = uvz[p]
            x,y = round(u),round(v)
            if not (0<=x<w and 0<=y<h and open_pixels[y,x]):
                continue
            rank = (x-u)**2+(y-v)**2+.0001*spacing
            if rank<score[y,x]:
                score[y,x],z[y,x] = rank,s
                index[y,x,0],index[y,x,1],index[y,x,2] = p,-1,-1
                weights[y,x,0],weights[y,x,1],weights[y,x,2] = 1,0,0
        x0,x1 = max(0,math.ceil(u0)),min(w-1,math.floor(u1))
        y0,y1 = max(0,math.ceil(v0)),min(h-1,math.floor(v1))
        if x1<x0 or y1<y0:
            continue
        ax,ay,sa = uvz[a]
        dx,dy,sd = uvz[d]
        for p in (b,c):
            px,py,sp = uvz[p]
            det = (py-dy)*(ax-dx)+(dx-px)*(ay-dy)
            if abs(det)<1.e-6:
                continue
            for y in range(y0,y1+1):
                for x in range(x0,x1+1):
                    if not open_pixels[y,x] or score[y,x]<1:
                        continue
                    wa = ((py-dy)*(x-dx)+(dx-px)*(y-dy))/det
                    wp = ((dy-ay)*(x-dx)+(ax-dx)*(y-dy))/det
                    wd = 1-wa-wp
                    if min(wa,wp,wd)<-1.e-5:
                        continue
                    # Intersect the target ray with this triangle in 3-D.
                    wa,wp,wd = max(0.,wa)/sa,max(0.,wp)/sp,max(0.,wd)/sd
                    s = 1/(wa+wp+wd)
                    # Reproject the hit onto the local source camera plane.
                    # Weight measured colours only within this one cell.
                    wa,wp,wd = wa*az[a],wp*az[p],wd*az[d]
                    inv = 1/(wa+wp+wd)
                    wa,wp,wd = wa*inv,wp*inv,wd*inv
                    # Prefer smaller projected footprints, then a nearby texel.
                    rank = 2+spacing*.1+(1-max(wa,wp,wd))
                    if rank<score[y,x]:
                        score[y,x],z[y,x] = rank,s
                        index[y,x,0],index[y,x,1],index[y,x,2] = a,p,d
                        weights[y,x,0],weights[y,x,1],weights[y,x,2] = wa,wp,wd
    return index,weights,z


def restore(img,indices,weights):
    # Invalid extra slots for a one-point hit have exactly zero weight.
    colors = img.reshape(-1,3)[np.maximum(indices,0)]
    return np.rint((colors*weights[...,None]).sum(axis=1)).clip(0,255).astype('uint8')


def run():
    isolate()
    rig = camera()
    if 10 in VIEWS:
        verify(BASE/'study/native')
        manifest = verify(BASE/'study/native5')
        assert manifest['projection']==digest(BASE/'study/native/frozen.json')
    else:
        assert VIEWS==(8,)
    DEST.mkdir()
    nominal,physical,cosine = samples(rig)
    origins = rig['mounts'][:,:3,3]
    hw = (480,832)
    k = rig['mid_k']
    y,x = np.mgrid[:480,:832].astype('f')
    grid = np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(k).T@rig['mid'][:3,:3].T
    cams = [setup_view(rig,b) for b in VIEWS]
    geometry = [(target_vectors(nominal,origins,m),target_vectors(physical,origins,m)) for m in cams]
    ground = rig['mid'][2,3]-6
    h0 = origins[:,2,None,None]-ground
    dependencies = []
    for t in range(N):
        source = BASE/f'distance/{t:03d}.npy'
        dependencies.append(digest(source))
        r = np.load(source)
        r[(r<=.25)|(r>120)] = 0
        alt = (h0+physical[...,2]*r).ravel()
        az = (np.max(abs(physical),axis=-1)*r).ravel()
        img = frame(t)
        valid = (r>0).astype('f')
        score = texture_score(img,r,valid,cosine)
        out = {}
        for back,target,(old,new) in zip(VIEWS,cams,geometry):
            if back==10:
                with np.load(file_at(BASE/'study/native',t)) as a:
                    oid,z = a['owner'],a['z']
                with np.load(file_at(BASE/'study/native5',t)) as a:
                    v = a['votes']
            else:
                rec = render(r,valid,score,*old,k,hw)
                oid,z = rec['owner'],rec['z']
                v = crosscheck(z,oid,grid,target,rig['mounts'],r,FC,score)
            good = (oid>=0)&((v&1)>0)&((v&4)==0)
            if back!=10:
                out[f'base{back}'] = np.where(good,oid,-1)
            # Protect any nearer off-ground surface, even if the baseline vetoed it.
            high = (oid>=0)&(target[2,3]+grid[...,2]*z-ground>.21)
            edge = cv.dilate(high.astype('uint8'),np.ones((3,3),'uint8'))>0
            allowed = ~good&~edge
            uvz = points(r.ravel(),*new,k,832,480,np.empty(0,'f'))
            ids,weights,depth = local_faces(uvz,alt,SIZE,allowed,az)
            xyz = grid*depth[...,None]+target[:3,3]
            ego = ((xyz[...,0]>origins[:,0].min()-.1)&(xyz[...,0]<origins[:,0].max()+.1)
                   &(abs(xyz[...,1])<np.max(abs(origins[:,1]))+.1))
            keep = (depth>0)&~ego
            assert not (keep&~allowed).any()
            np.testing.assert_allclose(weights[keep].sum(axis=1),1,atol=2e-6)
            out[f'i{back}'] = np.flatnonzero(keep).astype('i')
            out[f'p{back}'] = ids[keep]
            out[f'w{back}'] = weights[keep]
            out[f'z{back}'] = depth[keep]
        np.savez(file_at(DEST,t),**out)
    freeze(DEST,views=VIEWS,targets=[m.tolist() for m in cams],original=digest(BASE/'study/native5/frozen.json'),
           source_range=dependencies,history=0,seed=None,projection='equidistant from nearest 480^2 93-degree cube faces')
    print('Frozen',N,'frames',VIEWS)


if __name__=='__main__':
    run()
