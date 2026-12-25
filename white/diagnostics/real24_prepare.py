"""AVM-SLAM raw fisheye interface and causal planar odometry. No BEV image inputs."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from diagnostics.real24_camera import ORDER,avm_cameras,local,read,save,sha,synced


def index(root,ids):
    streams = {}
    stats = {}
    for name in ORDER:
        folder = root/('Camera'+str(ids[name]))/'Data'
        rows = list(csv.reader((folder/'data.csv').read_text().splitlines()))
        files = {int(ns):folder/'Image'/file for ns,file in rows}
        if len(rows)!=len(files) or list(files)!=sorted(files):
            raise ValueError('Duplicate or unsorted frame')
        for ns,path in files.items():
            if path.parent!=folder/'Image' or int(path.stem)!=ns or not path.is_file() or path.is_symlink():
                raise ValueError('Exposure or path')
        streams[name]=files
        dt=np.diff(list(files))*1e-6
        stats[name]=dict(n=len(files),median_ms=float(np.median(dt)),max_ms=float(dt.max()),
                         gaps=int((dt>150).sum()),csv=sha(folder/'data.csv'))
    common=list(synced(streams))
    all_ns=set.union(*(set(v) for v in streams.values()))
    stats['union']=len(all_ns)
    stats['synchronized']=len(common)
    stats['missing']={k:len(all_ns-set(v)) for k,v in streams.items()}
    return streams,common,stats


def floor_pixels(camera,points):
    ray = camera.unproject(points)
    depth = -camera.center[2]/np.minimum(-1e-6,ray[:,2])
    return camera.center[:2]+depth[:,None]*ray[:,:2]


def rigid(src,dst):
    """Procrustes fit in metres. Never scale to compensate drift."""
    a,b=src.mean(0),dst.mean(0)
    u,_,v=np.linalg.svd((src-a).T@(dst-b))
    R=v.T@np.diag([1,np.sign(np.linalg.det(v.T@u.T))])@u.T
    return R,b-R@a


def motion(matches):
    if sum(len(a) for a,b in matches)<12:
        return None,dict(reason='too_few_points')
    new=np.vstack([b for a,b in matches])
    old=np.vstack([a for a,b in matches])
    _,mask=cv2.estimateAffinePartial2D(new,old,method=cv2.RANSAC,ransacReprojThreshold=.037,
                                     maxIters=1000,confidence=.999)
    if mask is None:
        return None,dict(reason='no_consensus')
    good=mask.ravel().astype(bool)
    for _ in range(3):
        if good.sum()<12:
            return None,dict(reason='insufficient_consensus')
        R,t=rigid(new[good],old[good])
        error=np.linalg.norm(new@R.T+t-old,axis=1)
        good=error<.04
    n=np.cumsum([0]+[len(a) for a,b in matches])
    counts=[int(good[a:b].sum()) for a,b in zip(n,n[1:])]
    angle=np.arctan2(R[1,0],R[0,0])
    stats=dict(pairs=len(new),inliers=counts,yaw_rad=float(angle),shift_m=t.tolist(),
               residual_median_m=float(np.median(error[good])) if good.any() else None)
    if (sum(counts)<12 or sum(k>=3 for k in counts)<2 or abs(angle)>.15 or
        np.linalg.norm(t)>1. or abs(t[1])>.2):
        return None,dict(stats,reason='unreliable_planar_pose')
    T=np.eye(4)
    T[:2,:2]=R
    T[:2,3]=t
    return T,stats


def track(camera,prev,now,roi):
    p=cv2.goodFeaturesToTrack(prev,500,.006,8,mask=roi,blockSize=5)
    if p is None:
        return np.empty((0,2)),np.empty((0,2))
    q,ok,_=cv2.calcOpticalFlowPyrLK(prev,now,p,None,winSize=(19,19),maxLevel=3)
    r,back,_=cv2.calcOpticalFlowPyrLK(now,prev,q,None,winSize=(19,19),maxLevel=3)
    mask=(ok&back).ravel().astype(bool)&(np.linalg.norm(p-r,axis=2).ravel()<.65)
    good=np.where(mask)[0]
    a,b=floor_pixels(camera,p[good,0]),floor_pixels(camera,q[good,0])
    near=np.linalg.norm(b-camera.center[:2],axis=1)<4.5
    return a[near],b[near]


def floor_mask(camera,size):
    y,x=np.mgrid[:camera.height:4,:camera.width:4]
    uv=np.stack([x,y],-1).reshape(-1,2)
    pts=floor_pixels(camera,uv)
    delta=pts-camera.center[:2]
    uv2,ok=camera.project(np.c_[delta,np.full(len(delta),-camera.center[2])])
    outward=(delta@camera.center[:2])>0
    near=(np.linalg.norm(delta,axis=1)<4.)
    outside=(np.abs(pts)>np.array(size[:2])/2+.35).any(-1)
    mask=near&outside&outward&ok&(np.linalg.norm(uv-uv2,axis=1)<.1)
    return cv2.resize(mask.astype('u1').reshape(x.shape),(camera.width,camera.height),
                      interpolation=cv2.INTER_NEAREST)


def ground_grid(cameras,size):
    # A bounded current-frame plane for line proposals only. No RGB plane is fed to M.
    row,col=np.mgrid[:800,:800]
    points=np.stack([(400-row)*.02,(400-col)*.02,np.zeros_like(row)],-1)
    outside=(np.abs(points[:,:,:2])>np.array(size[:2])/2+.25).any(-1)
    table=[]
    for c in cameras:
        uv,ok=c.project(points-c.center)
        d=np.linalg.norm(points-c.center,axis=-1)
        # Only project outwards, never through the ego body.
        ok &= outside & (d<5.5) & (((points[:,:,:2]-c.center[:2])@c.center[:2])>0)
        table.append((uv,ok,d))
    best=np.argmin(np.stack([np.where(ok,d,np.inf) for _,ok,d in table]),axis=0)
    return [(uv,ok&(best==i)) for i,(uv,ok,_) in enumerate(table)]


def markings(images,grid):
    view=np.zeros((800,800,3),'u1')
    valid=np.zeros((800,800),'u1')
    for img,(uv,mask) in zip(images,grid):
        view[mask]=cv2.remap(img,uv,None,cv2.INTER_LINEAR)[mask]
        valid[mask]=1
    grey=cv2.cvtColor(view,cv2.COLOR_BGR2GRAY)
    # Require a narrow, brighter stripe with support on both sides.
    segments=[]
    edges=cv2.Canny(cv2.GaussianBlur(grey,(5,5),0),20,55)
    edges*=cv2.erode(valid,np.ones((11,11),'u1'))
    lines=cv2.HoughLinesP(edges,1,np.pi/360,40,minLineLength=48,maxLineGap=7)
    if lines is not None:
        for x,y,u,v in lines.reshape(-1,4):
            a,b=np.array([x,y]),np.array([u,v])
            normal=np.array([v-y,x-u])/np.linalg.norm(b-a)
            sample=np.linspace(a,b,30)[:,None,:]+np.arange(-10,11)[None,:,None]*normal
            i,j=np.rint(sample).astype(int).transpose(2,0,1)
            if min(i.min(),j.min())<0 or max(i.max(),j.max())>=800 or not valid[j,i].all():
                continue
            profile=grey[j,i].astype(float)
            high=profile[:,6:15].max(1)
            low=np.maximum(profile[:,:3].mean(1),profile[:,-3:].mean(1))
            if ((high-low)>18).mean()<.75:
                continue
            center=np.median(np.argmax(profile[:,6:15],axis=1))-4
            ends=(400-(np.stack([a,b])+center*normal)[:,::-1])*.02
            if not any(np.linalg.norm(ends.mean(0)-q.mean(0))<.15 for q in segments):
                segments.append(ends)
    return [a.tolist() for a in segments],view


def run(base,out,start,length,body=None):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(4127)
    calib=base/'access/stitch'
    spec=read(calib)
    cameras,ids=avm_cameras(spec)
    streams,common,stats=index(base/'raw/data1',ids)
    save(out/'inventory.json',stats)
    rows=common[start:start+length]
    if len(rows)!=length or any(reset for _,reset in rows[1:]):
        raise ValueError('Not a continuous synchronized sequence')
    car,=spec['carInfo']
    size=[car['carLength'],car['carWidth'],1.5]  # Height is a generic sedan hypothesis.
    assert 3<size[0]<6 and 1<size[1]<2.8
    maps=[c.lookup() for c in cameras]
    masks=[floor_mask(c,size) for c in cameras]
    grid=ground_grid(cameras,size)
    if body:
        config=read(body)
        if config['calibration']!=sha(calib):
            raise ValueError('Body mask calibration')
        for i,c in enumerate(cameras):
            item=config['masks'][c.name]
            if sha(streams[c.name][rows[0][0]])!=item['source']:
                raise ValueError('Body mask must be based on the first frame')
            poly=np.array(item['polygon'],dtype='i4')
            valid=np.ones((c.height,c.width),'u1')
            cv2.fillPoly(valid,[poly],0)
            uv,m,quality=maps[i]
            m &= cv2.remap(valid,uv,None,cv2.INTER_NEAREST).astype(bool)
            uv[~m]=-1
            masks[i]*=valid
            grid[i][1][:] &= cv2.remap(valid,grid[i][0],None,cv2.INTER_NEAREST).astype(bool)
            quality['usable_square']=float(m.mean())
    np.save(out/'domain.npy',np.stack([m for u,m,d in maps]))
    prev=None
    pose=np.eye(4)
    records=[]
    for t,(ns,_) in enumerate(rows):
        paths=[streams[c.name][ns] for c in cameras]
        raw=[cv2.imread(str(p)) for p in paths]
        if any(x is None or x.shape!=(c.height,c.width,3) or x.std()<1 for x,c in zip(raw,cameras)):
            raise ValueError(('Bad lens',t))
        gray=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in raw]
        fish=np.stack([cv2.remap(x,uv,None,cv2.INTER_LINEAR)[:,:,::-1] for x,(uv,_,_) in zip(raw,maps)])
        np.save(out/f'{t:03}_fish.npy',fish)
        step,fit=None,dict(reason='first')
        if prev is not None:
            # Reserve the right camera for independent pose checks. It still feeds M.
            step,fit=motion([track(*args) for args in zip(cameras[:3],prev,gray,masks)])
        if step is None:
            pose=np.eye(4)
        else:
            pose=pose@step
        lines,view=markings(raw,grid)
        if t%10==0 or t==length-1:
            cv2.imwrite(str(out/f'plane{t:03}.png'),view)
            cv2.imwrite(str(out/f'lenses{t:03}.png'),np.vstack([
                np.hstack([cv2.resize(img,(480,360)) for img in pair]) for pair in [raw[:2],raw[2:]]]))
        records.append(dict(ns=ns,files=[str(p.relative_to(base)) for p in paths],
                    hashes=[sha(p) for p in paths],reset=step is None,pose=pose.tolist(),
                    fit=fit,lines=lines,fish=sha(out/f'{t:03}_fish.npy')))
        prev=gray
    save(out/'observations.json',dict(records=records,rig=[c.rig for c in cameras],
         calibration=sha(calib),body=sha(body) if body else None,size=size,domain=sha(out/'domain.npy'),checks=[d for u,m,d in maps],
         seed=4127,assumptions=['ground plane','generic height','no inferred ego lights'],
         sources={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('real24_camera.py')]}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base')
    p.add_argument('out')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--length',type=int,default=100)
    p.add_argument('--body')
    args=p.parse_args()
    run(local(args.base),local(args.out),args.start,args.length,local(args.body) if args.body else None)
