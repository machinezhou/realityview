"""Conservative height and footprint bounds for the changed columns on a level trajectory."""
from yaw import bounds_in_current
import math
from numba import njit
from common import N, np, cv, file_at
from env_motion import RES, OFFSET, expand
from env_shift import SHIFT, ANCHORED, TRANSLATING, UNKNOWN
from env_shift_project import GUARD

SPAN = 2*OFFSET


def level(t,d,vec,mounts,poses,history):
    # Use full resolution measured maxima. Only reduce the former 4.2 m
    # ceiling for an extended translating component seen over several frames.
    with np.load(file_at(GUARD,t)) as a,np.load(file_at(SHIFT,t)) as b:
        keys,states = a['keys'],a['state']
        np.testing.assert_array_equal(keys,b['keys'])
        metrics = b['metrics']
    def seeds(take):
        m = np.zeros((SPAN,SPAN),'B')
        m.flat[keys[take]] = 1
        return m
    rigid = seeds(states==TRANSLATING)
    hard = expand(seeds(states==UNKNOWN)) | cv.dilate(seeds(states==ANCHORED),np.ones((3,3),'B'))
    limit = hard.astype('f')*4.2
    n,labels = cv.connectedComponents(cv.dilate(rigid,np.ones((9,9),'B')))
    current = []
    if n>1:
        h = d*vec[...,2]+mounts[:,None,None,2,3]
        use = (d>.25)&(d<60)&(h>.16)&(h<4.2)
        xyz = vec[use]*d[use][:,None]+mounts[np.nonzero(use)[0],:3,3]
        a,b = np.rint(xyz[:,:2]*RES).astype('i').T+OFFSET
        for j in range(1,n):
            indices = (labels.flat[keys]==j)&(states==TRANSLATING)
            mask = seeds(indices)
            xy = (np.column_stack(np.where(mask))-OFFSET)/RES
            m = np.median(metrics[indices],axis=0)
            # env_shift measures displacement over three 10 Hz samples.
            vel = m[5:7]/3
            measured = xyz[(labels[a,b]==j)&(mask[a,b]>0)]
            top = float(measured[:,2].max()) if len(measured) else float(m[8])
            low,high = xy.min(0),xy.max(0)
            current.append((low,high,top,vel))
            bounds = [(low,high,top)]
            for lag in range(1,min(10,t)+1):
                for left,right,height,speed in history[-lag]:
                    if np.linalg.norm(speed-vel)>.10:
                        continue
                    a0,a1 = bounds_in_current(poses,t,lag,left,right,vel)
                    if (a0<=high+.6).all() and (a1>=low-.6).all():
                        bounds.append((a0,a1,height))
            lo = np.min([a[0] for a in bounds],0)
            hi = np.max([a[1] for a in bounds],0)
            peak = max(a[2] for a in bounds)
            span = hi-lo
            strong = (len(bounds)>=4 and m[2]>.5 and abs(vel@poses[t,:2,1])<.05 and
                      3.9<=span[0]<=7.5 and 1.45<=span[1]<=3.8 and 1.2<=peak<3.8)
            # Partial side views and ambiguous motion retain the old margin.
            if not strong:
                limit[expand(mask)>0] = 4.2
                continue
            pad = np.array([.55,.55])
            # Include the full far side even if only the near side is now seen.
            lo = np.minimum(lo,hi-np.array([4.9,2.25]))
            hi = np.maximum(hi,lo+np.array([4.9,2.25]))
            x0,y0 = np.maximum(0,np.floor((lo-pad)*RES).astype(int)+OFFSET)
            x1,y1 = np.minimum(SPAN,np.ceil((hi+pad)*RES).astype(int)+OFFSET+1)
            region = limit[x0:x1,y0:y1]
            np.maximum(region,min(4.2,peak+.38),out=region)
    history.append(current)
    return limit


@njit(cache=True)
def blocked(ray,org,s,limit):
    if org[2]+s*ray[2]>=4.2:
        return False
    low = (4.2-org[2])/ray[2]
    steps = max(1,math.ceil((s-low)*math.sqrt(ray[0]**2+ray[1]**2+ray[2]**2)/.06))
    for step in range(steps+1):
        a = low+(s-low)*step/steps
        x,y,z = org[0]+a*ray[0],org[1]+a*ray[1],org[2]+a*ray[2]
        if -2.6<x<2.65 and abs(y)<1.25 and z<1.85:
            return True
        u,v = round(x*RES)+OFFSET,round(y*RES)+OFFSET
        if 0<=u<SPAN and 0<=v<SPAN and limit[u,v]>0 and z<=limit[u,v]:
            return True
    return False
