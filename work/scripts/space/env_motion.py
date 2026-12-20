"""Current occupied columns contradicted by earlier free space. No detector or classes."""
import math
from numba import njit
from common import np,cv,BASE,N,camera,isolate,file_at,freeze,digest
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


def run():
    isolate()
    rig = camera()
    poses = check_sources()
    vec,_ = rig_table(rig)
    MOTION.mkdir()
    for t in range(N):
        prev = [t-l for l in (1,3,6,10,16) if l<=t]
        dyn = np.zeros((2*OFFSET,2*OFFSET),'uint8')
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
            dyn = cv.dilate(seed.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(15,31)))
        np.savez_compressed(file_at(MOTION,t),dynamic=dyn)
    freeze(MOTION,back=8,table=digest(GEOM/'index.json'),future=0,scale=RES,origin=OFFSET)
    print('Frozen changed columns',N)


if __name__=='__main__':
    run()
