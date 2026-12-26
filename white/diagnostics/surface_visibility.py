"""Measure possible same-frame support on visible parked-car proxies after SR sealing."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from diagnostics.park24 import cameras
from diagnostics.real24_camera import local,read,save,sha
from diagnostics.real24_eval import ground_points


def directions(normals,follow):
    # Optical axes (right, down, forward) to the rig's (forward, left, up).
    right,down,forward=normals.T
    return np.stack([forward,-right,-down],1)@follow[:3,:3].T


def possible(cams,xyz,normal):
    # Surface orientation and calibration only. Occlusion and invalid sensor pixels
    # could remove further points; this test does not establish texture visibility.
    inside=[]
    for cam in cams:
        d=xyz-cam.center
        _,support=cam.project(d)
        inside.append(support&((normal*d).sum(1)<0))
    return np.stack(inside,0)


def check(root,src,out,review):
    cv2.setNumThreads(2)
    meta=read(src/'sealed.json')
    assert sha(root/'calibration.json')==meta['calibration']
    cams,_,_=cameras(root/'calibration.json')
    follow=np.asarray(meta['follow'])
    a=np.deg2rad(21)
    c,s=np.cos(a),np.sin(a)
    np.testing.assert_allclose(follow,[[c,0,s,-8],[0,1,0,0],[-s,0,c,6],[0,0,0,1]],atol=1.e-6)
    rows=[]
    for t in range(len(meta['times'])):
        name=f'{t:03}.npz'
        assert sha(src/name)==meta['files'][name]
        with np.load(src/name) as data:
            y,x=np.where((data['instance']>1)&(data['semantic']==2))
            xyz=ground_points(data['z'][y,x],y,x)
            n=directions(data['normal'][y,x,:3].astype('f4'),follow)
        assert np.all(((follow[:3,3]-xyz)*n).sum(1)>-.01)
        support=possible(cams,xyz,n)
        valid=support.any(0)
        top=n[:,2]>.9
        rows.append(dict(t=t,pixels=len(n),possible=int(valid.sum()),upward=int(top.sum()),
                         upward_possible=int((top&valid).sum()),by_camera=support.sum(1).tolist()))
        if t in review:
            image=np.full((720,1280,3),20,'u1')
            image[y,x]=np.where(valid[:,None],[86,187,81],np.where(top[:,None],[23,136,218],[71,67,189]))
            assert cv2.imwrite(str(out/f'face{t}.png'),image)
    totals={k:sum(r[k] for r in rows) for k in ('pixels','possible','upward','upward_possible')}
    code={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('real24_eval.py'),
                                  Path(__file__).with_name('park24.py'),Path(__file__).with_name('real24_camera.py')]}
    save(out/'angles.json',dict(input=sha(src/'sealed.json'),source=code,frames=rows,totals=totals,
        note='Upper bound on directly observable proxy surfaces. Occlusion and image masks omitted.'))
    print(totals)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('root','input','out'):
        parser.add_argument(name)
    parser.add_argument('--review',type=int,nargs='*',default=[])
    args=parser.parse_args()
    check(local(args.root),local(args.input),local(args.out),args.review)
