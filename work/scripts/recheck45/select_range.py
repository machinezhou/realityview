"""A raw match is useful only if its direction changes measurably with range."""
from numba import njit, prange
import numpy as np


@njit(cache=True)
def dynamic(x, m):
    i,j=round(5*x[0])+320,round(5*x[1])+320
    return .18<x[2]<4.2 and 0<=i<640 and 0<=j<640 and m[i,j]>0


@njit(cache=True)
def decide(old, raw, count, centers):
    # Freeze the search choice BEFORE inspecting the held-out matches.
    i=-1
    best=1.e9
    for k in range(count):
        a,u=raw[k,:2]
        if a>0 and u<=.075*a:
            rank=4*u/a+raw[k,2]+.05*raw[k,7]
            if rank<best:
                i,best=k,rank
    if i<0:
        return 0,-1,-1
    # The validator is also selected by its own precision and appearance.
    # Never shop for a different pair when these measurements disagree.
    j=-1
    best=1.e9
    for k in range(count,len(raw)):
        b,v=raw[k,:2]
        if b>0 and v<=.10*b:
            rank=4*v/b+raw[k,2]+.05*raw[k,7]
            if rank<best:
                j,best=k,rank
    if j<0:
        return 0,i,j
    x=centers[i,int(raw[i,4])]
    y=centers[j,int(raw[j,4])]
    if np.sum((x-y)**2)<.5**2:
        return 0,i,j
    a,u=raw[i,:2]
    b,v=raw[j,:2]
    if abs(a-b)>1.6*np.sqrt(u*u+v*v):
        return 0,i,j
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
