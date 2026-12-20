"""Calibrated multi-camera visual odometry for a locally planar road. No external trajectory."""
from pathlib import Path
import cv2
import numpy as np
from paired_common import OUT, ROOT, N, RIG, pixels, digest, save, meta

BASE=ROOT/'runs/camera'
SCALE=80.  # matching resolution, px/m
# Rectangles on the road in front-left-up coordinates. Keep clear of the vehicle itself.
PATCHES=[(2.8,6.8,-1.60,1.60),(-6.8,-2.8,-1.60,1.60),
         (-2.4,2.4,1.25,2.85),(-2.4,2.4,-2.85,-1.25)]


def grid(m,box,ground):
    lo,hi,bot,top=box
    y,x=np.mgrid[:round((top-bot)*SCALE),:round((hi-lo)*SCALE)].astype('f')
    xy=np.stack((x/SCALE+lo,y/SCALE+bot,np.full_like(x,ground)),axis=-1)
    return pixels((xy-m[:3,3]) @ m[:3,:3])


def strips(t,maps,ref):
    path=BASE/f'lenses/{t:03d}.npy'
    assert digest(path)==ref['frames'][t]
    views=np.load(path,allow_pickle=False)
    assert views.shape==(4,768,768,3) and views.dtype==np.uint8
    out=[]
    for view,m in zip(views,maps):
        gray=cv2.cvtColor(view,cv2.COLOR_BGR2GRAY)
        a=cv2.remap(gray,m,None,cv2.INTER_LINEAR).astype('f')
        out.append(a-cv2.GaussianBlur(a,(0,0),3.0))
    return out


def subpixel(a,b,c):
    return float(np.clip(.5*(a-c)/min(-1e-6,a+c-2*b),-.5,.5))


def pairs(before,after):
    rows=[]
    for c,(a,b,region) in enumerate(zip(before,after,PATCHES)):
        h,w=a.shape
        for y in range(30,h-28,52):
            for x in range(30,w-28,56):
                patch=a[y-24:y+24,x-24:x+24]
                if patch.std()<.45:
                    continue
                ix,iy=max(x-154,0),max(y-74,0)
                area=b[iy:y+74,ix:x+154]
                r=cv2.matchTemplate(area,patch,cv2.TM_CCOEFF_NORMED)
                _,peak,_,(u,v)=cv2.minMaxLoc(r)
                if peak<.36 or not (0<u<r.shape[1]-1 and 0<v<r.shape[0]-1):
                    continue
                du=subpixel(*r[v,u-1:u+2])
                dv=subpixel(*r[v-1:v+2,u])
                p=np.array((x,y))/SCALE+[region[0],region[2]]
                q=np.array((ix+24+u+du,iy+24+v+dv))/SCALE+[region[0],region[2]]
                rows.append([*p,*q,peak,c])
    return np.array(rows,dtype=np.float64)


def motion(a):
    if len(a)<8:
        raise ValueError(f'Insufficient road texture: {len(a)} candidate matches')
    p,q=a[:,:2].copy(),a[:,2:4].copy()
    # Use a robust similarity only to find inliers. Final fit is rigid and metric.
    M,keep=cv2.estimateAffinePartial2D(q,p,method=cv2.RANSAC,ransacReprojThreshold=.055,
                                     maxIters=1200,confidence=.999,refineIters=0)
    if M is None:
        raise ValueError('No consensus')
    weight=a[:,4]**2*keep.ravel()
    for _ in range(5):
        w=weight/weight.sum()
        x,y=w@p,w@q
        u,s,vt=np.linalg.svd(((q-y)*w[:,None]).T@(p-x))
        rot=vt.T@np.diag([1.,np.linalg.det(vt.T@u.T)])@u.T
        tr=x-rot@y
        residual=np.linalg.norm(q@rot.T+tr-p,axis=1)
        weight=(np.maximum(0,1-(residual/.045)**2)*a[:,4])**2
    inlier=weight>0
    counts=np.bincount(a[inlier,5].astype(int),minlength=4)
    if inlier.sum()<7 or np.count_nonzero(counts)<2:
        raise ValueError(f'Unreliable motion, support by camera: {counts}')
    step=np.eye(4)
    step[:2,:2],step[:2,3]=rot,tr
    return step,dict(matches=len(a),support=counts.tolist(),dx=tr[0],dy=tr[1],
                     yaw_deg=np.rad2deg(np.arctan2(rot[1,0],rot[0,0])),
                     median_residual_m=float(np.median(residual[inlier])))


def run():
    cv2.setRNGSeed(0)
    ref=meta(BASE/'streams.json')
    assert list(RIG)==ref['order'] and digest(BASE/'rig.npz')==ref['rig']
    with np.load(BASE/'rig.npz') as rig:
        assert set(rig.files)=={'mounts','mid','mid_k'}
        mounts=rig['mounts']
        ground=mounts[:,2,3]-ref['heights_m']
        assert np.ptp(ground)<1e-5
        maps=[grid(m,b,g) for m,b,g in zip(mounts,PATCHES,ground)]
    poses=[np.eye(4)]
    rows=[]
    prev=strips(0,maps,ref)
    for t in range(1,N):
        now=strips(t,maps,ref)
        step,row=motion(pairs(prev,now))
        poses.append(poses[-1]@step)
        rows.append(dict(t=t,**row))
        prev=now
    conf=np.array([sum(s['support']) for s in rows])
    print('pairs, min/median support, last estimate',len(rows),conf.min(),np.median(conf),poses[-1],flush=True)
    OUT.mkdir()
    (OUT/'lenses').symlink_to(BASE/'lenses')
    with np.load(BASE/'rig.npz') as rig:
        np.savez(OUT/'poses.npz',**dict(rig),ego=np.asarray(poses,'f'))
    save(OUT/'inputs.json',dict(**ref,calibration=digest(OUT/'poses.npz')))
    save(OUT/'odometry.json',dict(algorithm='multi-camera ground plane SE2',steps=rows,
                                script=digest(Path(__file__)),manifest=digest(BASE/'streams.json')))


if __name__=='__main__':
    run()
