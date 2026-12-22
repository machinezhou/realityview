"""A raw match is useful only if its direction changes measurably with range."""
from numba import njit, prange
import numpy as np


@njit(cache=True)
def dynamic(x, m):
    i,j=round(5*x[0])+320,round(5*x[1])+320
    return .18<x[2]<4.2 and 0<=i<640 and 0<=j<640 and m[i,j]>0


@njit(cache=True)
def decide(old, raw, count, centers):
    # Divide the candidates by observation, not by number of crops or pixels.
    # Each side estimates range independently. Held-out matches do not fit it.
    best=1.e9
    pair=(-1,-1)
    for i in range(count):
        a,u=raw[i,:2]
        if not a or u>.075*a:
            continue
        for j in range(count,len(raw)):
            b,v=raw[j,:2]
            if not b or v>.10*b:
                continue
            x=centers[i,int(raw[i,4])]
            y=centers[j,int(raw[j,4])]
            if np.sum((x-y)**2)<.5**2:
                continue
            delta=abs(a-b)/np.sqrt(u*u+v*v)
            if delta>1.6:
                continue
            quality=(u/a+v/b)*4+raw[i,2]+raw[j,2]+.16*delta+.05*(raw[i,7]+raw[j,7])
            if quality<best:
                best=quality
                pair=(i,j)
    i,j=pair
    if i<0:
        return 0,i,j
    a,u=raw[i,:2]
    b,v=raw[j,:2]
    for k in range(len(raw)):
        c,w=raw[k,:2]
        # A crisp alternative on the very same source ray is a conflict.
        if c>0 and w<.08*c and raw[k,2]<.22 and abs(c-a)>2.5*np.sqrt(w*w+u*u):
            return 1,i,j
    # Current estimate and alternative must be distinguishable in BOTH cameras.
    if abs(old-a)<2.5*u or abs(old-b)<2.5*v or (a-old)*(b-old)<=0:
        if abs(old-a)<=1.5*u and abs(old-b)<=1.5*v:
            return 2,i,j
        return 3,i,j
    # A differential decision should survive dropping either one of the pair.
    if abs(a-b)>1.6*v or abs(old-b)-abs(a-b)<1.5*v:
        return 3,i,j
    return 4,i,j


@njit(cache=True,parallel=True)
def classify(ids, matches, count, cams, directions, motion, d):
    state=np.zeros(len(ids),np.uint8)
    pair=np.full((len(ids),2),-1,np.int32)
    centers=cams[:,:,:3,3].copy()
    for l in prange(len(ids)):
        k=ids[l]
        old=d[k]
        code,i,j=decide(old,matches[l],count,centers)
        if code>=2:
            origin=centers[0,k//(768*768)]
            u=directions[k]
            alt=matches[l,i,0]
            if dynamic(origin+u*alt,motion) or dynamic(origin+u*old,motion):
                code=5
        state[l]=code
        pair[l,0]=i
        pair[l,1]=j
    return state,pair
