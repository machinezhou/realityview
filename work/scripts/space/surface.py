"""Local surface hypotheses over a native range image. No interpolation of RGB."""
import math
import numpy as np
import cv2 as cv
from numba import njit


@njit(cache=True)
def points(r, vector, offsets, k, width, height, lens):
    # lens: empty for pinhole, [theta_limit, k1, k2, k3, k4] for angle polynomial.
    uvz = np.zeros((r.size,3),np.float32)
    n = vector.shape[0]//len(offsets)
    for i in range(r.size):
        d = r[i]
        if not (.25 < d <= 120):
            continue
        x = vector[i,0]*d + offsets[i//n,0]
        y = vector[i,1]*d + offsets[i//n,1]
        z = vector[i,2]*d + offsets[i//n,2]
        if len(lens):
            h = math.sqrt(x*x+y*y)
            a = math.atan2(h,z)
            if a >= lens[0]:
                continue
            w = a*a
            factor = a*(1+w*(lens[1]+w*(lens[2]+w*(lens[3]+w*lens[4]))))/max(h,1e-8)
            z = math.sqrt(x*x+y*y+z*z)
        else:
            if z < .1:
                continue
            factor = 1/z
        u = x*k[0,0]*factor + k[0,2]
        v = y*k[1,1]*factor + k[1,2]
        if -20 < u < width+20 and -20 < v < height+20:
            uvz[i,0],uvz[i,1],uvz[i,2] = u,v,z
    return uvz


@njit(cache=True,inline='always')
def submit(x,y,d,i,score,z,owner,quality,flags):
    old = z[y,x]
    delta = 0.015 + .002*d
    if old>0 and abs(d-old) > .20+.02*min(old,d):
        flags[y,x] |= 1
    if old==0 or d < old-delta or (abs(d-old)<=delta and score>quality[y,x]):
        z[y,x],owner[y,x],quality[y,x] = d,i,score


@njit(cache=True)
def splat(uvz,score,z,owner,quality,flags):
    for i in range(len(uvz)):
        u,v,d = uvz[i]
        if d<=0:
            continue
        x,y = round(u),round(v)
        if 0<=x<z.shape[1] and 0<=y<z.shape[0]:
            submit(x,y,d,i,score[i]*(1-.65*((u-x)**2+(v-y)**2)),z,owner,quality,flags)


@njit(cache=True)
def triangles(uvz,r,score,h,w,z,owner,quality,flags):
    # At most two faces per cell. Reject large silhouettes and range discontinuities.
    for i in range(len(uvz)-w-1):
        if uvz[i,2]==0 or uvz[i+w+1,2]==0 or i%w==w-1 or i//w%h==h-1:
            continue
        a,b = i,i+w+1
        for c in (i+1,i+w):
            if uvz[c,2]==0:
                continue
            near = min(r[a],r[b],r[c])
            if max(r[a],r[b],r[c])-near > .025+.045*near:
                continue
            ax,ay,az = uvz[a]
            bx,by,bz = uvz[b]
            cx,cy,cz = uvz[c]
            left = max(0,math.ceil(min(ax,bx,cx)))
            right = min(z.shape[1]-1,math.floor(max(ax,bx,cx)))
            if right<left or right-left>18:
                continue
            top = max(0,math.ceil(min(ay,by,cy)))
            bottom = min(z.shape[0]-1,math.floor(max(ay,by,cy)))
            if bottom<top or bottom-top>18:
                continue
            det = (by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
            if abs(det)<1e-6:
                continue
            for y in range(top,bottom+1):
                for x in range(left,right+1):
                    wa = ((by-cy)*(x-cx)+(cx-bx)*(y-cy))/det
                    wb = ((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/det
                    wc = 1-wa-wb
                    if min(wa,wb,wc)<-1e-5:
                        continue
                    # Perspective-correct native UV, snap to one of this triangle's vertices.
                    wa,wb,wc = wa/az,wb/bz,wc/cz
                    d = 1/(wa+wb+wc)
                    j = a if wa*d>=.5 else b if wb*d>=.5 else c
                    submit(x,y,d,j,score[j],z,owner,quality,flags)


def target_vectors(unit,origins,target):
    mat = np.linalg.inv(target)
    vec = unit.reshape(-1,3) @ mat[:3,:3].T
    offsets = origins @ mat[:3,:3].T+mat[:3,3]
    return vec.astype('f'),offsets.astype('f')


def texture_score(img,r,confidence,cosine):
    # Prefer detail and front-facing rays at small range, downweight clipped observations.
    gray = cv.cvtColor(img.reshape(-1,img.shape[-2],3),cv.COLOR_BGR2GRAY)
    detail = cv.convertScaleAbs(cv.Laplacian(gray,cv.CV_16S))
    photo = (.82+.18*np.minimum(detail.astype('f')/40,1))*np.where((gray<16)|(gray>245),.65,1).astype('f')
    return (confidence*photo.reshape(r.shape)*(.65+.35*cosine)/(1+.04*r)).astype('f')


def render(r,confidence,score,vec,offsets,k,hw,lens=(),keep_point=False):
    assert r.shape==confidence.shape==score.shape
    uvz = points(r.ravel(),vec,offsets,k,hw[1],hw[0],np.asarray(lens,'f'))
    z = np.zeros(hw,'f')
    owner = np.full(hw,-1,'i')
    quality = np.zeros(hw,'f')
    flags = np.zeros(hw,'uint8')
    splat(uvz,score.ravel(),z,owner,quality,flags)
    rec = {}
    if keep_point:
        rec.update(point_id=owner.copy(),point_z=z.copy())
    triangles(uvz,r.ravel(),score.ravel(),*r.shape[1:],z,owner,quality,flags)
    ok = owner>=0
    assert np.all(z[ok]>0) and np.all(r.ravel()[owner[ok]]>0)
    return dict(rec,z=z,owner=owner,flags=flags,quality=quality.astype('f2'),
                distance=np.where(ok,r.ravel()[owner],0),conf=np.where(ok,confidence.ravel()[owner],0).astype('f2'))


def map_to_native(unit,rotations,k,allowed,shape):
    """Pick the most frontal valid tangent for each native ray, without averaging edges."""
    w,h = shape
    best = np.zeros(allowed.shape,'f')
    idx = np.full(allowed.shape,-1,'i')
    for j,(c,rot) in enumerate(rotations):
        rays = unit[c] @ rot
        z = rays[...,2]
        uv = (rays @ k.T)[...,:2]/np.maximum(z[...,None],1e-6)
        x,y = np.rint(uv).astype('i').transpose(2,0,1)
        use = allowed[c] & (z>best[c]) & (x>=0)&(y>=0)&(x<w)&(y<h)
        idx[c,use] = (j*h+y[use])*w+x[use]
        best[c,use] = z[use]
    return idx,best


def native_depth(z,conf,index,factor):
    q = conf.ravel()[index].astype('f')
    d = z.ravel()[index].astype('f')/np.maximum(factor,1e-6)
    valid = (index>=0)&(q>.1)&(d>.25)&(d<=120)
    return np.where(valid,d,0),np.where(valid,q,0)
