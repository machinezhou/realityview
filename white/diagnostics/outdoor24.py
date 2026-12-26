"""Estimate SR motion from completed LiDAR sweeps. Do not read benchmark poses or labels."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from diagnostics.real24_camera import local,read,save,sha
from diagnostics.park24 import cameras,points


def planar(x,y,yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s,0.,x],[s,c,0.,y],[0.,0.,1.,0.],[0.,0.,0.,1.]])


def register(src,dst,guess):
    """Trimmed point-to-plane ICP with a constrained yaw and planar translation."""
    if min(len(src),len(dst))<400:
        raise ValueError('Insufficient geometric overlap')
    kd=cKDTree(dst)
    R=guess.copy()
    normals=None
    for iteration in range(18):
        xyz=src@R[:3,:3].T+R[:3,3]
        dist,idx=kd.query(xyz)
        if normals is None:
            neighbours=dst[kd.query(dst,k=10)[1]]
            centered=neighbours-neighbours.mean(1,keepdims=True)
            values,axes=np.linalg.eigh(centered.transpose(0,2,1)@centered)
            normals=axes[:,:,0]
            normals[values[:,0]>.25*values[:,1]]=0.
        n=normals[idx]
        residual=((dst[idx]-xyz)*n).sum(1)
        mask=(dist<max(.23,.85-.07*iteration))&(np.linalg.norm(n[:,:2],axis=1)>.6)
        if mask.sum()<150:
            raise ValueError('Insufficient inliers')
        A=np.stack([n[:,0],n[:,1],xyz[:,0]*n[:,1]-xyz[:,1]*n[:,0]],axis=1)[mask]
        b=residual[mask]
        scale=1./np.sqrt(1.+(b/max(.045,.18-.02*iteration))**2)
        delta,_,rank,_=np.linalg.lstsq(A*scale[:,None],b*scale,rcond=None)
        if rank!=3:
            raise ValueError('Degenerate scan')
        R=planar(*delta)@R
        if np.max(np.abs(delta))<.0001 and iteration>=9:
            break
    err=float(np.median(np.abs(b)))
    if err>.1 or abs(R[1,3])>.25 or abs(R[1,0])>.16 or abs(R[0,3])>1.:
        raise ValueError('Unreliable relative pose')
    return R,dict(inliers=int(mask.sum()),median_m=err,step=R.tolist())


def select(xyz):
    # Limit planar fit to elevated structures outside the host vehicle.
    r=np.linalg.norm(xyz[:,:2],axis=1)
    valid=xyz[(r>2.6)&(r<28.)&(xyz[:,2]>.25)&(xyz[:,2]<4.5)]
    _,idx=np.unique(np.floor(valid/.15).astype('i4'),axis=0,return_index=True)
    return valid[idx]


def predict(location,velocities,dt,previous,fit,scan_age=None):
    """Follow current image motion, with slow correction towards completed sweeps."""
    # Laser sweep boundaries can alternate between one and two revolutions per image.
    # A single scan increment must not be extrapolated as the next image velocity.
    speed=np.mean(velocities[-4:],axis=0)
    v=speed*dt
    anchor=location@planar(*(speed*(dt if scan_age is None else scan_age)))
    if previous is None:
        return anchor,'initial'
    step=v
    source='past scans'
    if 'reason' not in fit and 'shift_m' in fit:
        visual=np.r_[fit['shift_m'],fit['yaw_rad']]
        if np.linalg.norm(visual[:2]-v[:2])<.22 and abs(visual[2]-v[2])<.035:
            step=visual
            source='visual'
    estimate=previous@planar(*step)
    delta=np.linalg.inv(estimate)@anchor
    correction=np.r_[delta[:2,3],np.arctan2(delta[1,0],delta[0,0])]
    return estimate@planar(*(correction/5)),source


def prepare(base,input_dir,out):
    seq=read(base/'sequence.json')
    obs=read(input_dir/'observations.json')
    assert sha(base/'sequence.json')==obs['sequence']
    assert sha(base/'calibration.json')==obs['calibration']
    cal=read(base/'calibration.json')
    _,frame,_=cameras(base/'calibration.json')
    manual=read(base/'anchors.json')
    assert manual['calibration']==obs['calibration'] and manual['prior']==cal['prior_sha']
    assert manual['images']==seq['records'][0]['hashes']
    assert sha(input_dir/'domain.npy')==obs['domain']
    (out/'domain.npy').hardlink_to(input_dir/'domain.npy')
    def scan(r):
        return (points(base,r['scan'],r['scan_sha'])-frame[:3,3])@frame[:3,:3]
    prefix=read(base/'prefix.json')
    prior=dict(scan=cal['prior_scan'],scan_sha=cal['prior_sha'],ns=cal['prior_ns'])
    rows=[prefix,prior,*seq['records']]
    prev=select(scan(prefix))
    initial=np.eye(4)
    location=np.eye(4)
    fits=[]
    data=[]
    velocities=[]
    pose=None
    seen={prefix['scan_sha']}
    latest=prefix['ns']
    for t,r in enumerate(obs['records']):
        assert r['ns']==rows[t+2]['ns']
        a,b,c=[v['ns'] for v in rows[t:t+3]]
        if min(b-a,c-b)<=0 or max(b-a,c-b)>250000000:
            raise ValueError('Gap in SR stream')
        cloud=scan(rows[t+1])
        current=select(cloud)
        digest=rows[t+1]['scan_sha']
        if digest in seen:
            if not t or rows[t]['scan_sha']!=digest or c-latest>500000000:
                raise ValueError('Stale or non-consecutive scan')
            # No additional time or confidence from a repeated scan. The visual
            # step still spans one interval; the laser anchor is now older.
            quality=dict(step=np.eye(4).tolist(),duplicate=True)
        else:
            step,quality=register(current,prev,initial)
            if t:
                location=location@step
            velocity=np.r_[step[:2,3],np.arctan2(step[1,0],step[0,0])]/((b-latest)*1e-9)
            velocities.append(velocity)
            seen.add(digest)
            latest=b
            initial,prev=step,current
        quality['scan_age_ns']=c-latest
        pose,quality['motion']=predict(location,velocities,(c-b)*1e-9,pose,r['fit'],(c-latest)*1e-9)
        targets=[]
        for i,(x,y,yaw,length,width,height) in enumerate(manual['cars']):
            box=planar(x,y,np.deg2rad(yaw))
            prior_to_box=np.linalg.inv(box)@location
            inside=cloud@prior_to_box[:3,:3].T+prior_to_box[:3,3]
            hits=(np.abs(inside[:,:2])<[length/2+.18,width/2+.18]).all(1)
            hits &= (inside[:,2]>.3)&(inside[:,2]<height+.25)
            # No unsupported extrapolation after losing sight of the static proxy.
            if hits.sum()<10:
                continue
            targets.append(dict(track=i+2,size=[length,width,height],matrix=(np.linalg.inv(pose)@box).tolist(),
                                support=int(hits.sum())))
        path=input_dir/f'{t:03}_fish.npy'
        assert sha(path)==r['fish']
        (out/path.name).hardlink_to(path)
        data.append(dict(ns=c,files=r['files'],hashes=r['hashes'],reset=t==0,pose=pose.tolist(),
                    fish=r['fish'],lines=r['lines'],parked=targets,previous_scan=rows[t+1]['scan_sha']))
        fits.append(quality)
    obs.update(records=data,odometry=fits,anchors=sha(base/'anchors.json'),
               prior=sha(base/'prefix.json'),visual=sha(input_dir/'observations.json'))
    obs['sources'][Path(__file__).name]=sha(Path(__file__))
    save(out/'observations.json',obs)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('base','input','out'):
        parser.add_argument(name)
    args=parser.parse_args()
    prepare(local(args.base),local(args.input),local(args.out))
