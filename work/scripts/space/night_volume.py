"""Local 20 cm occupancy. No world coordinates, labels, or datastream IDs.

Measure empty space only before a physical range return. Repeated views
of the same voxel each get one vote. The transient envelope of an object
can block texture but can never become a texture source.
"""
import math
import cv2 as cv
import numpy as np
from numba import njit,prange

RATE = 5
START = (-22.,-44.,-10.)
DIMS = (440,440,140)
# sparse temporal samples in addition to the previous dense history pass
LAGS = (0,1,3,5,8,12,16,20,24,28,32,36,40,45,50)


@njit(cache=True)
def trace_sources(occ, hits, free, top, vec, offsets, ranges, trans, rank):
    stride = 2 if rank==0 else 4
    for c in range(4):
        ox,oy,oz = offsets[c]
        for y in range(0,ranges.shape[1],stride):
            for x in range(0,ranges.shape[2],stride):
                d = ranges[c,y,x]
                if not .25<d<=120:
                    continue
                a,b,h = vec[c,y,x]
                dx,dy = a*trans[0,0]+b*trans[0,1],a*trans[1,0]+b*trans[1,1]
                if y%8==0 and x%8==0:
                    # A sparse free-space certificate. Unvisited voxels remain unknown.
                    for j in range(1,int(min(48.,d-.25)*RATE)):
                        i0 = math.floor((ox-START[0])*RATE+j*dx)
                        i1 = math.floor((oy-START[1])*RATE+j*dy)
                        i2 = math.floor((oz-START[2])*RATE+j*h)
                        if 0<=i0<DIMS[0] and 0<=i1<DIMS[1] and 0<=i2<DIMS[2]:
                            free[i0,i1,i2] |= 1 if rank==0 else 2
                px,py,pz = ox+d*dx,oy+d*dy,oz+d*h
                u = math.floor((px-START[0])*RATE)
                v = math.floor((py-START[1])*RATE)
                w = math.floor((pz-START[2])*RATE)
                if 0<=u<DIMS[0] and 0<=v<DIMS[1] and 0<=w<DIMS[2]:
                    occ[u,v,w] |= 1<<rank
                    if rank==0:
                        hits[u,v,w] = min(255,hits[u,v,w]+1)
                        if .22<pz<4.4:
                            top[u,v] = max(top[u,v],pz)


def envelopes(top,keys,state):
    # Fit only compact moving or newly occupied components with vertical support.
    # The hidden extent behind each facade is an explicit hypothesis.
    mask = np.zeros(top.shape,'B')
    x,y = np.divmod(keys[state!=2],640)
    x,y = x-320-int(START[0]*RATE),y-320-int(START[1]*RATE)
    good = (x>=0)&(y>=0)&(x<len(top))&(y<top.shape[1])
    mask[x[good],y[good]] = 1
    roof = np.zeros_like(top)
    kernel = np.ones((5,5),'B')
    n,lab,stats,_ = cv.connectedComponentsWithStats(cv.dilate(mask,kernel))
    for label in range(1,n):
        x,y = np.where((lab==label)&(mask==1))
        if len(x)<4:
            continue
        height = top[lab==label]
        height = height[height>.3]
        if len(height)<5:
            continue
        h = float(np.percentile(height,96))
        if h<.75:
            continue
        # Opposite faces have no colours unless independently observed.
        points = np.column_stack([y,x]).astype('i')
        canvas = np.zeros_like(mask)
        cv.fillConvexPoly(canvas,cv.convexHull(points),1)
        x0,y0 = (np.median(x)+.5)/RATE+START[0],(np.median(y)+.5)/RATE+START[1]
        size = np.ptp(points,axis=0)/RATE
        if max(size)>8 or min(size)>3.6:
            continue
        # Limit the extrusion to compact patches. A car seen end-on has
        # more unobserved length than one viewed from the side.
        length = min(3.6,1.9*h) if abs(x0)>2*abs(y0) else min(1.65,h)
        length = max(.2,length-np.dot(size,np.abs([y0,x0]))/max(.1,math.hypot(x0,y0)))
        shift = np.array([y0,x0])*RATE*length/max(.1,math.hypot(x0,y0))
        poly = cv.convexHull(np.concatenate([points,points+np.rint(shift).astype('i')]))
        cv.fillConvexPoly(canvas,poly,1)
        area = cv.dilate(canvas,np.ones((3,3),'B'))>0
        roof[area] = np.maximum(roof[area],h+.1)
    return roof


@njit(cache=True,parallel=True)
def cast(grid,eye,occ,hits,free,roof):
    # 3D DDA. Parameter is optical axis Z (grid is deliberately not normalized).
    out = np.zeros((len(grid),5),np.float32)
    for q in prange(len(grid)):
        d = grid[q]
        a,b,c = (eye[0]-START[0])*RATE,(eye[1]-START[1])*RATE,(eye[2]-START[2])*RATE
        i,j,k = math.floor(a),math.floor(b),math.floor(c)
        si,sj,sk = (1 if d[0]>0 else -1),(1 if d[1]>0 else -1),(1 if d[2]>0 else -1)
        di,dj,dk = 1/(RATE*max(abs(d[0]),1e-9)),1/(RATE*max(abs(d[1]),1e-9)),1/(RATE*max(abs(d[2]),1e-9))
        ti = (i+1-a if si>0 else a-i)*di
        tj = (j+1-b if sj>0 else b-j)*dj
        tk = (k+1-c if sk>0 else c-k)*dk
        # A ray parallel to a boundary stays in the half-open starting cell.
        # With a zero component and an integral start, 0 * large is still zero.
        if d[0]==0:
            ti = math.inf
        if d[1]==0:
            tj = math.inf
        if d[2]==0:
            tk = math.inf
        s = 0.
        while 0<=i<DIMS[0] and 0<=j<DIMS[1] and 0<=k<DIMS[2]:
            h = START[2]+(k+.5)/RATE
            x = START[0]+(i+.5)/RATE
            y = START[1]+(j+.5)/RATE
            if -2.6<x<2.65 and abs(y)<1.2 and 0<h<1.76:
                out[q,2] = s
                break
            if roof[i,j]>0 and .0<=h<=roof[i,j] and out[q,1]==0:
                out[q,1] = s
            # Sub-voxel first hits are refined later against projected samples.
            hist = int(occ[i,j,k])>>1
            if out[q,0]==0 and (hits[i,j,k]>=4 or
                    (hits[i,j,k]>0 and hist!=0) or
                    (hist&(hist-1)!=0 and free[i,j,k]&1==0)):
                out[q,0] = s
            if out[q,0]==0 and free[i,j,k]!=0:
                out[q,3] += 1
            if out[q,0]==0:
                out[q,4] += 1
            if ti<=tj and ti<=tk:
                i += si
                s,ti = ti,ti+di
            elif tj<=tk:
                j += sj
                s,tj = tj,tj+dj
            else:
                k += sk
                s,tk = tk,tk+dk
    return out


def volume(t,vec,mounts,dist,rel,lags,grid,eye,keys,states):
    occ = np.zeros(DIMS,'uint16')
    hits = np.zeros(DIMS,'B')
    free = np.zeros_like(hits)
    top = np.zeros(DIMS[:2],'f')
    for rank,lag in enumerate(lags):
        m = rel[rank]
        origins = mounts[:,:3,3]@m[:3,:3].T+m[:3,3]
        trace_sources(occ,hits,free,top,vec,origins,dist[t-lag],m,rank)
    roof = envelopes(top,keys,states)
    depths = cast(grid,eye,occ,hits,free,roof)
    return depths,roof,occ
