"""Current occupied columns contradicted by earlier free space. No detector or classes."""
import math
from numba import njit
from common import np,cv,BASE,N,camera,isolate,file_at,freeze,digest,verify
from environment import STUDY,GEOM,check_sources,rig_table
from env_visibility import inspect
from paired_common import FC

MOTION = STUDY/'env_change8'
RES = 5
OFFSET = 320


@njit(cache=True)
def column(x,y):
    return round(x*RES)+OFFSET,round(y*RES)+OFFSET


@njit(cache=True)
def moving(rays,ranges,mounts,past,old,focal):
    shape = (2*OFFSET,2*OFFSET)
    low = np.full(shape,100.,np.float32)
    high = np.zeros(shape,np.float32)
    seen = np.zeros(shape,np.int32)
    count = np.zeros(shape,np.int32)
    for c in range(4):
        for y in range(0,ranges.shape[1],2):
            for x in range(0,ranges.shape[2],2):
                s = ranges[c,y,x]
                if not .25<s<61:
                    continue
                h = mounts[c,2,3]+s*rays[c,y,x,2]
                if not .16<h<4.2:
                    continue
                a = mounts[c,0,3]+s*rays[c,y,x,0]
                b = mounts[c,1,3]+s*rays[c,y,x,1]
                u,v = column(a,b)
                if not (0<=u<shape[0] and 0<=v<shape[1]):
                    continue
                seen[u,v] += 1
                changed = 0
                for j in range(len(past)):
                    check = inspect(a,b,h,past[j],old[j],focal,True)
                    if check>0 and check&2 and not check&4:
                        changed += 1
                if changed>=2:
                    count[u,v] += 1
                    high[u,v] = max(high[u,v],h)
                    low[u,v] = min(low[u,v],h)
    return seen,count,low,high


@njit(cache=True)
def body_samples(rays,ranges,mounts,past,old,seed,seen):
    """Only suppress a seed if ALL its observations belong to the rigid vehicle.

    A side lens can see the host at its inward edge. Require returns inside
    the rig, on the same side, at fixed range from two earlier positions.
    The real body still participates in depth tests and the Follow exclusion.
    """
    support = np.zeros_like(seen)
    pixels = []
    width = ranges.shape[2]
    for c in (2,3):
        m = mounts[c]
        for y in range(0,ranges.shape[1],2):
            for x in range(0,width,2):
                s = ranges[c,y,x]
                if not .25<s<61:
                    continue
                h = m[2,3]+s*rays[c,y,x,2]
                if not .16<h<1.55:
                    continue
                b = m[1,3]+s*rays[c,y,x,1]
                if b*m[1,3]<=0 or abs(b)>=abs(m[1,3])-.10:
                    continue
                a = m[0,3]+s*rays[c,y,x,0]
                if not mounts[1,0,3]+.20<a<mounts[0,0,3]-.20:
                    continue
                u,v = column(a,b)
                if not seed[u,v]:
                    continue
                matches = 0
                for k in range(len(past)):
                    dx = m[0,3]-past[k,c,0,3]
                    dy = m[1,3]-past[k,c,1,3]
                    if dx*dx+dy*dy>=1. and abs(old[k,c,y,x]-s)<.01:
                        matches += 1
                if matches>=2:
                    support[u,v] += 1
                    pixels.append((u,v,(c*ranges.shape[1]+y)*width+x))
    # Never subtract a disk from an already dilated mask. Mixed cells and
    # other objects' overlapping protection must survive unchanged.
    remove = seed & (support==seen) & (seen>0)
    ids = np.empty(len(pixels),np.int32)
    size = 0
    for u,v,idx in pixels:
        if remove[u,v]:
            ids[size] = idx
            size += 1
    return remove,ids[:size]


def expand(seed):
    return cv.dilate(seed.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(15,31)))


def run(*, corrected=None):
    isolate()
    rig = camera()
    poses = check_sources()
    vec,_ = rig_table(rig)
    output = MOTION if corrected is None else corrected
    if corrected is not None:
        verify(MOTION)
    output.mkdir()
    for t in range(N):
        prev = [t-l for l in (1,3,6,10,16) if l<=t]
        seed = np.zeros((2*OFFSET,2*OFFSET),bool)
        if len(prev)>1:
            cams = np.stack([np.linalg.inv(poses[t])@poses[u]@rig['mounts'] for u in prev])
            fields = np.stack([np.load(BASE/f'distance/{u:03d}.npy',mmap_mode='r') for u in prev])
            d = np.load(BASE/f'distance/{t:03d}.npy')
            seen,n,lo,hi = moving(vec,d,rig['mounts'],cams,fields,FC)
            tall = (hi-lo>.12)&(hi>.42)
            seed = (n>=3)&(n>.28*seen)&tall
            # Connected change at multiple heights, reject isolated foliage.
            nearby = cv.boxFilter(seed.astype('f'),-1,(9,9),normalize=False)
            seed &= nearby>=3
        original = expand(seed)
        if corrected is None:
            np.savez_compressed(file_at(output,t),dynamic=original)
            continue
        with np.load(file_at(MOTION,t)) as baseline:
            np.testing.assert_array_equal(original,baseline['dynamic'])
        removed,ids = np.zeros_like(seed),np.empty(0,'i')
        if seed.any():
            removed,ids = body_samples(vec,d,rig['mounts'],cams,fields,seed,seen)
        dynamic = expand(seed & ~removed)
        assert not (dynamic>original).any()
        np.savez_compressed(file_at(output,t),dynamic=dynamic,body=ids,
                            seeds=np.flatnonzero(seed),removed=np.flatnonzero(removed))
    freeze(output,back=8,table=digest(GEOM/'index.json'),future=0,scale=RES,origin=OFFSET,
           baseline=digest(MOTION/'frozen.json') if corrected is not None else None)
    print('Frozen changed columns',N)


if __name__=='__main__':
    run()
