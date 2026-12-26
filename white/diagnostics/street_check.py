"""Test surveyed SR against the current, excluded sweep from the sensor centre."""
import argparse
from pathlib import Path

import numpy as np
from numba import njit

from diagnostics.park24 import cameras,points
from diagnostics.real24_camera import local,read,save,sha
from diagnostics.road24_check import first_intersection
from diagnostics.street_scene import active,residual,structure


@njit
def hits(origin,directions,triangles):
    """Two-sided Moller-Trumbore intersections, restricted to each object's bounds."""
    result=np.full(len(directions),np.inf)
    low=np.array([triangles[:,:,i].min() for i in range(3)])-origin
    high=np.array([triangles[:,:,i].max() for i in range(3)])-origin
    a=triangles[:,0]
    edge=triangles[:,1]-a
    side=triangles[:,2]-a
    shift=origin-a
    cross=np.cross(shift,edge)
    numer=(cross*side).sum(1)
    for i in range(len(directions)):
        near,far=0.,41.
        for j in range(3):
            d=directions[i,j]
            if abs(d)<1e-10:
                if low[j]>0 or high[j]<0:
                    far=-1.
            else:
                near=max(near,min(low[j]/d,high[j]/d))
                far=min(far,max(low[j]/d,high[j]/d))
        if far<near:
            continue
        x,y,z=directions[i]
        for j in range(len(triangles)):
            p=y*side[j,2]-z*side[j,1]
            q=z*side[j,0]-x*side[j,2]
            r=x*side[j,1]-y*side[j,0]
            det=p*edge[j,0]+q*edge[j,1]+r*edge[j,2]
            if abs(det)<1e-10:
                continue
            u=(p*shift[j,0]+q*shift[j,1]+r*shift[j,2])/det
            if u<0. or u>1.:
                continue
            v=(x*cross[j,0]+y*cross[j,1]+z*cross[j,2])/det
            if v<0. or u+v>1.:
                continue
            depth=numer[j]/det
            if 2.<=depth<=41. and depth<result[i]:
                result[i]=depth
    return result


def audit(base,obs,scene,root,out):
    meta=read(root/'sealed.json')
    record=read(obs/'observations.json')
    layers=read(scene/'scene.json')
    seq=read(base/'sequence.json')
    assert sha(base/'sequence.json')==record['sequence']
    assert sha(obs/'observations.json')==meta['observations']==layers['observations']
    assert sha(base/'calibration.json')==meta['calibration']
    assert sha(scene/'scene.json')==meta['scene'] and sha(root/'static.json')==meta['static']
    layer=read(root/'static.json')
    elements=layer['elements']
    triangles=[structure(e).reshape(-1,3,3).astype('f8') for e in elements]
    _,B,_=cameras(base/'calibration.json')
    center=-B[:3,3]@B[:3,:3]
    seen={layers['prefix']['scan_sha']}
    excluded=[]
    rows=[]
    per_object=np.zeros((len(elements),3),int)
    for t,(r,l,p) in enumerate(zip(record['records'],layers['records'],seq['records'],strict=True)):
        assert r['ns']==p['ns']==meta['times'][t]>l['time'] and l['scan']==r['previous_scan']
        seen.add(l['scan'])
        if p['scan_sha'] in seen:
            excluded.append(t)
            continue
        path=scene/f'{t:03}.npz'
        assert sha(path)==l['file']
        sensor=points(base,p['scan'],p['scan_sha'])[t%5::5]
        norm=np.linalg.norm(sensor,axis=1)
        mask=(norm>=3)&(norm<=40)
        ego=np.array(r['pose'])
        xyz=(sensor[mask]-B[:3,3])@B[:3,:3]
        high=xyz[:,2]>2.6
        world=xyz@ego[:3,:3].T+ego[:3,3]
        source=center@ego[:3,:3].T+ego[:3,3]
        length=norm[mask]
        directions=(world-source)/length[:,None]
        subset=active(layer,t,r['ns'])
        assert subset==elements[:len(subset)] and subset
        with np.load(path) as data:
            delta=first_intersection(source,world,residual(data['boxes'],subset),float(data['cell']))
        measured=np.array([hits(source,directions,obj) for obj in triangles[:len(subset)]])-length
        best=measured.min(0)
        hit=best<delta
        ids=measured[:,hit].argmin(0)
        for j,test in enumerate([np.isfinite(best),best< -1.,abs(best)<=1.]):
            per_object[:,j]+=np.bincount(ids[test[hit]],minlength=len(elements))
        de=np.minimum(delta,best)
        rows.append(dict(frame=t,rays=len(de),elevated=int(high.sum()),premature=int((de< -1.).sum()),
            matched=int((abs(de[high])<=1.).sum()),surveyed=int(hit.sum())))
    totals={k:sum(r[k] for r in rows) for k in rows[0] if k!='frame'}
    save(out/'check.json',dict(totals=totals,rows=rows,excluded=excluded,
         objects={e['instance']:dict(code=e['semantic'],hits=int(n),early=int(a),within=int(b))
                  for e,(n,a,b) in zip(elements,per_object,strict=True)},
         source=sha(Path(__file__)),input_sha=sha(root/'sealed.json'),
         note='Exact intersections for surveyed triangles. Same 25 cm marcher as the baseline for residuals.'))
    print(totals)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('base','obs','scene','input','out'):
        parser.add_argument(key)
    args=parser.parse_args()
    audit(*(local(x) for x in vars(args).values()))
