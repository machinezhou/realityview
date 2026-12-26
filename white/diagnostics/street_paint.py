"""Require a local paint profile and same-plane returns before temporal association."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from diagnostics.real24_camera import local,read,save,sha
from diagnostics.park24 import cameras,points


def stripe(profile):
    """At 2 cm spacing look for a light stripe between two darker shoulders."""
    b,g,r=profile.astype(float).transpose(2,0,1)
    luma=.114*b+.587*g+.299*r
    band=luma[:,8:15]
    left=luma[:,:5].mean(1)
    right=luma[:,-5:].mean(1)
    contrast=band.mean(1)-np.maximum(left,right)
    white=(np.ptp(profile,axis=2)<40)&(np.minimum(np.minimum(r,g),b)>133)
    yellow=(r>145)&(g>120)&(r>b+24)&(g>b+14)
    colored=(white|yellow)[:,8:15].sum(1)>=4
    return bool(np.mean((contrast>12)&colored)>.65)


def ground(cloud,xy,direction):
    u=(cloud[:,:2]-xy)@direction
    v=(cloud[:,:2]-xy)@np.array([-direction[1],direction[0]])
    mask=(abs(u)<1)&(abs(v)<.45)&(abs(cloud[:,2])<.35)
    sides=[cloud[mask&(v*sign>.1),2] for sign in [-1,1]]
    return min(map(len,sides))>=3 and abs(np.median(sides[0])-np.median(sides[1]))<.06


def filter_lines(base,obs,out):
    cv2.setNumThreads(1)
    data=read(obs/'observations.json')
    seq=read(base/'sequence.json')
    assert data['sequence']==sha(base/'sequence.json') and data['calibration']==sha(base/'calibration.json')
    cams,B,_=cameras(base/'calibration.json')
    pose=np.eye(4)
    rows=[]
    past=[]
    for t,r in enumerate(data['records']):
        ego=np.array(r['pose'])
        accepted=[]
        if t:
            pose=pose@data['odometry'][t]['step']
            previous=seq['records'][t-1]
            assert previous['ns']<r['ns'] and previous['scan_sha']==r['previous_scan']
            if not data['odometry'][t].get('duplicate'):
                p=(points(base,previous['scan'],previous['scan_sha'])-B[:3,3])@B[:3,:3]
                past.append(p[abs(p[:,2])<.35]@pose[:3,:3].T+pose[:3,3])
                past=past[-6:]
        if past and r['lines']:
            cloud=(np.vstack(past)-ego[:3,3])@ego[:3,:3]
            paths=[local(base/f) for f in r['files']]
            assert [sha(p) for p in paths]==r['hashes']
            images=[cv2.imread(str(p)) for p in paths]
            for a,b in np.array(r['lines']):
                tangent=(b-a)/np.linalg.norm(b-a)
                center=(a+b)*.5
                if not ground(cloud,center,tangent):
                    continue
                cross=tangent[::-1]*[1.,-1.]
                xy=np.linspace(a,b,30)[:,None]+np.arange(-11,12)[None,:,None]*.02*cross
                xyz=np.concatenate([xy,np.zeros((*xy.shape[:2],1))],axis=2)
                metric=[]
                for cam,img in zip(cams,images):
                    if (center-cam.center[:2])@cam.center[:2]<=0:
                        continue
                    uv,ok=cam.project(xyz-cam.center)
                    if ok.all():
                        metric.append((np.linalg.norm(center-cam.center[:2]),cv2.remap(img,uv,None,cv2.INTER_LINEAR)))
                if metric and stripe(min(metric,key=lambda x:x[0])[1]):
                    accepted.append([a.tolist(),b.tolist()])
        rows.append(dict(ns=r['ns'],lines=accepted))
    save(out/'paint.json',dict(observations=sha(obs/'observations.json'),source=sha(Path(__file__)),rows=rows))
    print('accepted',sum(len(r['lines']) for r in rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('base','obs','out'):
        parser.add_argument(key)
    filter_lines(*(local(x) for x in vars(parser.parse_args()).values()))
