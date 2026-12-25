"""CPU-only evaluation of planar motion using a withheld lens and external motion signals."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from diagnostics.real24_camera import local,read,sha,save,avm_cameras
from diagnostics.real24_prepare import floor_mask,floor_pixels,index,motion,track
from diagnostics.real24_eval import quantiles


def check_tracks(cam,gray,roi,transform):
    """Compare measured patch motion with projected static ground. Never fit the pose here."""
    xy=cv2.goodFeaturesToTrack(gray[0],500,.006,8,mask=roi,blockSize=5)
    if xy is None:
        return [],[]
    flow=xy
    good=np.ones(len(xy),bool)
    for previous,current in zip(gray,gray[1:]):
        x,f,_=cv2.calcOpticalFlowPyrLK(previous,current,flow,None,winSize=(19,19),maxLevel=3)
        back,b,_=cv2.calcOpticalFlowPyrLK(current,previous,x,None,winSize=(19,19),maxLevel=3)
        good &= (f&b).ravel().astype(bool)&(np.linalg.norm((back-flow)[:,0],axis=1)<.65)
        flow=x
    pts=floor_pixels(cam,xy[:,0])
    pos=np.column_stack([pts,np.zeros(len(pts))])@transform[:3,:3].T+transform[:3,3]
    uv,ok=cam.project(pos-cam.center)
    supported=cv2.remap(roi,flow,None,cv2.INTER_NEAREST).ravel().astype(bool)
    good &= ok & supported
    delta=flow[:,0]-uv
    return np.linalg.norm(delta[good],axis=-1).tolist(),np.linalg.norm((flow-xy)[good,0],axis=-1).tolist()


def integrate(table,start,end):
    # Trapezoids span gaps inside the interval. Report largest gap and actual coverage.
    rows=table[(table[:,0]>=start)&(table[:,0]<=end)]
    if len(rows)<2:
        return None
    dt=np.diff(rows[:,0])*1e-9
    if (dt<0).any():
        raise ValueError('Unsorted external signal')
    return dict(samples=len(rows),span_s=float(dt.sum()),max_gap_s=float(dt.max()),
                value=float(np.dot(dt,(rows[:-1,1]+rows[1:,1])/2)))


def audit(base,out,start,obs=None):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(4127)
    calibration=base/'access/stitch'
    spec=read(calibration)
    cams,ids=avm_cameras(spec)
    streams,sync,_=index(base/'raw/data1',ids)
    times=sync[start:start+100]
    if len(times)!=100 or any(r for t,r in times[1:]):
        raise ValueError('Discontinuous window')
    car,=spec['carInfo']
    masks=[floor_mask(c,[car['carLength'],car['carWidth']]) for c in cams]
    mask=read(base/'body.json')
    assert mask['calibration']==sha(calibration)
    for c,m in zip(cams,masks):
        src=mask['masks'][c.name]
        assert sha(streams[c.name][sync[0][0]])==src['source']
        cv2.fillPoly(m,[np.array(src['polygon'],'i4')],0)
    if obs:
        sealed=read(obs/'observations.json')
        assert [t for t,_ in times]==[r['ns'] for r in sealed['records']]
    poses=[]
    prev=None
    state=np.eye(4)
    resets=[]
    manifest=[]
    held=[]
    for i,(ns,_) in enumerate(times):
        paths=[streams[c.name][ns] for c in cams]
        manifest.append(dict(ns=ns,raw=[sha(p) for p in paths]))
        # BGR decoding followed by gray conversion matches preprocessing.
        images=[cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2GRAY) for p in paths]
        if obs:
            assert manifest[-1]['raw']==sealed['records'][i]['hashes']
            state=np.array(sealed['records'][i]['pose'])
            resets.append(sealed['records'][i]['reset'])
        else:
            step=None
            if prev is not None:
                step,_=motion([track(*v) for v in zip(cams[:3],prev[:3],images[:3],masks[:3])])
            resets.append(step is None)
            state=np.eye(4) if step is None else state@step
        poses.append(state)
        held.append(images[3])
        prev=images
    wheels,imu=[base/'raw/data1'/s/'Data/data.csv' for s in ['Wheel','IMU']]
    w=np.loadtxt(wheels,delimiter=',')
    g=np.loadtxt(imu,delimiter=',')
    sensors={'wheel_kmh':np.column_stack([w[:,0],w[:,1:5].mean(1)/3.6]),'gyro_z':g[:,[0,3]]}
    times=np.array([t for t,_ in times])
    motion_rows=[]
    for i in range(99):
        if resets[i+1]:
            continue
        M=np.linalg.inv(poses[i])@poses[i+1]
        motion_rows.append(dict(i=i,distance=float(np.linalg.norm(M[:2,3])),
                               yaw=float(np.arctan2(M[1,0],M[0,0]))))
    metrics={}
    for lag in [1,5]:
        errors,static=[],[]
        for i in range(len(held)-lag):
            j=i+lag
            T=np.linalg.inv(poses[j])@poses[i]
            if any(resets[i+1:j+1]) or np.linalg.norm(T[:2,3])<.05*lag:
                continue
            a,b=check_tracks(cams[3],held[i:j+1],masks[3],T)
            errors.extend(a)
            static.extend(b)
        metrics[str(lag)]=dict(projection=quantiles(errors),zero_motion=quantiles(static))
    stats=dict(reset_count=sum(resets),motion=metrics,external={k:integrate(v,times[0],times[-1])
           for k,v in sensors.items()},distance=sum(x['distance'] for x in motion_rows),
           yaw=sum(x['yaw'] for x in motion_rows))
    save(out/'poses.json',dict(first=start,seed=4127,files=manifest,poses=[m.tolist() for m in poses],
        resets=resets,steps=motion_rows,source={p.name:sha(p) for p in Path(__file__).parent.glob('real24_*.py')},
        input_seal=sha(obs/'observations.json') if obs else None,
        signals=[sha(wheels),sha(imu)],mask=sha(base/'body.json'),calibration=sha(calibration),stats=stats))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base')
    p.add_argument('out')
    p.add_argument('start',type=int)
    p.add_argument('--observations')
    args=p.parse_args()
    audit(local(args.base),local(args.out),args.start,local(args.observations) if args.observations else None)
