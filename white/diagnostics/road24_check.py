"""Test outdoor SR against time-indexed scans excluded from the corresponding input."""
import argparse
from pathlib import Path

import numpy as np

from diagnostics.park24 import cameras,points
from diagnostics.real24_camera import local,read,save,sha


def first_intersection(origin,xyz,boxes,cell):
    """Sample beams in world space. No assumption of visibility from the chase camera."""
    # A 25 cm grid represents both 50 cm and 75 cm footprints exactly.
    scale=4
    n=int(round(cell*scale))
    assert n==cell*scale
    occupied=np.zeros((720,720,80),dtype=bool)
    if len(boxes):
        base=np.rint((boxes[:,:2]-cell/2)*scale).astype(int)+360
        assert base.min()>=0 and base.max()+n<=720
        start=np.rint(boxes[:,2]*scale).astype(int)
        end=np.rint(boxes[:,3]*scale).astype(int)
        assert start.min()>=0 and end.max()<=80
        for level in range(int(start.min()),int(end.max())):
            x,y=base[(level>=start)&(level<end)].T
            for i in range(n):
                for j in range(n):
                    occupied[x+i,y+j,level]=True
    diff=xyz-origin
    distance=np.linalg.norm(diff,axis=1)
    rays=diff/np.maximum(distance[:,None],1.e-8)
    hit=np.full(len(xyz),np.inf)
    start=origin*scale+[360,360,0]
    for step in range(8,4*41):
        remaining=np.flatnonzero((distance>=step/scale-1)&np.isinf(hit))
        if not len(remaining):
            break
        pos=np.floor(start+rays[remaining]*step).astype(int)
        inside=(pos>=0).all(1)&(pos<occupied.shape).all(1)
        found=occupied[tuple(pos[inside].T)]
        hit[remaining[inside][found]]=step/scale
    return hit-distance


def surface_error(xyz,cells,elevation,cell,half):
    """Evaluate the actual two-triangle terrain surface under each return."""
    uv=xyz[:,:2]/cell+half
    ij=np.floor(uv).astype(int)
    u,v=(uv-ij).T
    surface=np.zeros(elevation.shape,dtype=bool)
    surface[tuple(cells.T)]=True
    i,j=ij.T
    assert ij.min()>0 and ij.max()<len(elevation)-1
    corners=sum(elevation[di:len(elevation)-1+di,dj:len(elevation)-1+dj]
                for di in (0,1) for dj in (0,1))*.25
    a,b,c,d=corners[i-1,j-1],corners[i-1,j],corners[i,j-1],corners[i,j]
    h=np.where(u+v<=1,(1-u-v)*a+v*b+u*c,(u+v-1)*d+(1-u)*b+(1-v)*c)
    return np.where(surface[i,j],h-xyz[:,2],np.nan)


def check(base,obs,scene,out):
    seq=read(base/'sequence.json')
    data=read(obs/'observations.json')
    manifest=read(scene/'scene.json')
    assert sha(obs/'observations.json')==manifest['observations']
    assert sha(base/'sequence.json')==data['sequence']
    assert sha(base/'calibration.json')==data['calibration']
    _,frame,_=cameras(base/'calibration.json')
    origin=-frame[:3,3]@frame[:3,:3]
    used=set()
    if 'prefix' in manifest:
        used.add(manifest['prefix']['scan_sha'])
    rows=[]
    ground=[]
    excluded=[]
    for i,(r,s,p) in enumerate(zip(data['records'],manifest['records'],seq['records'],strict=True)):
        used.add(s['scan'])
        assert p['ns']==r['ns']>s['time']
        assert s['scan']==r['previous_scan']
        if p['scan_sha'] in used:
            excluded.append(i)
            continue
        path=scene/f'{i:03}.npz'
        assert sha(path)==s['file']
        sensor=points(base,p['scan'],p['scan_sha'])
        # Fixed sampling over the ordered sweep. Rotate the phase between frames.
        sensor=sensor[i%5::5]
        xyz=(sensor-frame[:3,3])@frame[:3,:3]
        distance=np.linalg.norm(sensor,axis=1)
        xyz=xyz[(distance>=3.)&(distance<=40.)]
        road=np.abs(xyz[:,2])<=.22
        high=xyz[:,2]>2.6
        ego=np.array(r['pose'])
        world=xyz@ego[:3,:3].T+ego[:3,3]
        source=origin@ego[:3,:3].T+ego[:3,3]
        with np.load(path) as layer:
            cell=float(layer['cell'])
            de=first_intersection(source,world,layer['boxes'],cell)
            dz=surface_error(world[road],layer['cells'],layer['z'],cell,int(layer['half']))
        ground.append(np.abs(dz[np.isfinite(dz)]))
        rows.append(dict(rays=len(de),premature=int((de < -1.).sum()),elevated=int(high.sum()),
                    matched=int((np.abs(de[high])<=1.).sum()),road=len(dz),covered=len(ground[-1])))
    stats={k:sum(r[k] for r in rows) for k in rows[0]}
    values=np.concatenate(ground)
    stats['abs_median_p90_m']=np.percentile(values,[50,90]).tolist() if len(values) else None
    save(out/'check.json',dict(rows=rows,totals=stats,excluded=excluded,scene=sha(scene/'scene.json'),source=sha(Path(__file__)),
        note='Earlier apparent hit includes pose error, moving clutter and partially permeable foliage.'))
    print(stats)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('base','obs','scene','out'):
        parser.add_argument(key)
    args=parser.parse_args()
    check(local(args.base),local(args.obs),local(args.scene),local(args.out))
