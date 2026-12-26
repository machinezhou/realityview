"""Causal coarse road and roadside geometry from already completed scans.

World coordinates are metres. No benchmark trajectory, semantic image, OCC or target.
The simulation of SR is a surface approximation, not an assertion of visibility.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_closing, label, gaussian_filter

from diagnostics.park24 import cameras,points
from diagnostics.real24_camera import local,read,save,sha


# World-aligned cells ensure stable surface identifiers. The array is storage only.
COUNT=360
CELL=.5
HALF=COUNT//2
GRID=(np.stack(np.mgrid[:COUNT,:COUNT],-1)-HALF+.5)*CELL
LAYERS=38


def indices(xy):
    return np.floor(xy/CELL).astype(int)+HALF


def body_mask(cloud,cars):
    keep=np.ones(len(cloud),bool)
    for car in cars:
        M=np.array(car['matrix'])
        relative=(cloud-M[:3,3])@M[:3,:3]
        size=np.array(car['size'])
        inside=(np.abs(relative[:,:2])<size[:2]/2+.28).all(1)
        keep &= ~(inside&(relative[:,2]<size[2]+.4))
    return keep


def green_evidence(cloud,cams,images):
    # A coarse vegetation cue only. Never store any colour in the SR.
    result=np.zeros(len(cloud),bool)
    for cam,img in zip(cams,images):
        d=cloud-cam.center
        uv,ok=cam.project(d)
        ok &= (d[:,:2]@cam.center[:2])>0
        ids=np.flatnonzero(ok)
        u,v=np.rint(uv[ids]).astype(int).T
        depth=np.linalg.norm(d[ids],axis=1)
        z=np.full((cam.height//8+1,cam.width//8+1),np.inf)
        np.minimum.at(z,(v//8,u//8),depth)
        b,g,r=img[v,u].astype(float).T
        result[ids]|=(g>b*1.08)&(g>r*1.03)&(g>35)&(depth<z[v//8,u//8]+.9)
    return result


class Scene:
    def __init__(self):
        def channel():
            return np.zeros((COUNT,COUNT),dtype='f4')
        self.low,self.height,self.cover=channel(),channel(),channel()
        self.green,self.above=channel(),channel()
        self.ids=np.zeros((COUNT,COUNT),dtype='i4')
        self.next_id=1024
        self.hits=np.zeros((COUNT,COUNT,LAYERS),dtype='i4')
        self.visits=np.zeros_like(self.hits)
        self.free=np.zeros_like(self.hits)

    def trace(self,origin,cloud):
        # Count observed free space along beams. Avoid the uncertain neighbourhood
        # of the return itself, and sample inside the cell rather than on a face.
        rays=cloud-origin
        length=np.linalg.norm(rays,axis=1)
        order=np.argsort(length)
        length=length[order]
        unit=(rays[order]/np.maximum(length[:,None],1e-6)).astype('f4')
        start=np.asarray(origin,dtype='f4')
        for r in np.arange(2.,min(52.,length.max()),CELL):
            sample=start+unit[length.searchsorted(r+1.):]*np.float32(r)
            coords=np.floor(sample/CELL).astype('i4')
            coords[:,:2]+=HALF
            i,j,k=coords.T
            valid=(i>=0)&(i<COUNT)&(j>=0)&(j<COUNT)&(k>=0)&(k<LAYERS)
            np.add.at(self.free,(i[valid],j[valid],k[valid]),1)

    def update(self,cloud,vegetation):
        cloud=np.asarray(cloud)
        p=indices(cloud[:,:2])
        inside=(p.min(1)>1)&(p.max(1)<COUNT-2)
        p=p[inside]
        z=cloud[inside,2]
        ground=(z>=-.22)&(z<=.22)
        g=tuple(p[ground].T)
        np.add.at(self.low,g,1.)
        np.add.at(self.height,g,z[ground])
        high=(z>.33)&(z<19.)
        q=tuple(p[high].T)
        np.add.at(self.cover,q,1.)
        np.add.at(self.green,q,vegetation[inside][high])
        np.add.at(self.above,q,z[high]>2.6)
        voxel=(*q,np.floor(z[high]/CELL).astype(int))
        np.add.at(self.hits,voxel,1)
        # A dense single sweep still counts as only one visit.
        self.visits[voxel]+=1

    def vertical(self,dist):
        # Never connect disconnected height bands, e.g. a hedge to a canopy.
        # Suppress moving clutter, returns in free space, and unsupported walls.
        green=(self.green>=3)&(self.green>.17*self.cover)
        tall=self.above>=3
        allowed=(self.cover>=6)&(tall|(green&(self.cover>=12)))&(dist>2.6)
        ids=np.argwhere(allowed)
        x,y=ids.T
        hits=self.hits[x,y]
        supported=((self.visits[x,y]>=2)&(hits>=3))|(hits>=14)
        supported &= (self.free[x,y]<=hits*2)
        groups,n=label(allowed,np.ones((3,3)))
        size=np.bincount(groups.ravel(),minlength=n+1)
        supported &= ((size[groups[x,y]]>=3)|(supported.sum(1)>=6))[:,None]
        # Shrubs below head height require their own local evidence. A high
        # branch in the same column does not support a wall reaching the road.
        split=np.diff(supported.astype('i1'),axis=1,prepend=0,append=0)
        row,bottom=np.where(split==1)
        end,top=np.where(split==-1)
        assert np.array_equal(row,end)
        keep=(bottom>=3)|green[x[row],y[row]]|((top-bottom>=4)&(top>=5))
        row,bottom,top=row[keep],bottom[keep],top[keep]
        a,b=x[row],y[row]
        new=allowed&(self.ids==0)
        last=self.next_id+int(new.sum())
        if last>65536:
            raise ValueError('Exhausted stable roadside instance IDs')
        self.ids[new]=np.arange(self.next_id,last)
        self.next_id=last
        tree=green[a,b]|(bottom>=3)
        boxes=np.column_stack([GRID[a,b],bottom*CELL,top*CELL,np.where(tree,7,8),self.ids[a,b]])
        return boxes,dict(vegetation=int(tree.sum()),vertical=int((~tree).sum()))

    def extract(self,ego):
        dist=np.linalg.norm(GRID-ego[:2,3],axis=2)
        # Ground anchors are actual near-ground returns plus the ego contact point.
        # Interpolation confined to the local unsampled area and short gaps.
        direct=self.low>=2
        if direct.sum()<40:
            raise ValueError('Insufficient measured ground')
        gap=distance_transform_edt(~direct)*CELL
        i,j=indices(ego[:2,3])
        footprint=np.zeros_like(direct)
        footprint[i,j]=True
        hull=np.zeros_like(direct,dtype='u1')
        around=np.argwhere(direct&(dist<12))
        if len(around)>=6:
            cv2.fillConvexPoly(hull,cv2.convexHull(around[:,::-1].copy().astype('i4')),1)
        local=(hull>0)&(dist<7.5)&(gap<=7.5)
        floor=local|footprint|direct|(gap<np.clip(dist*.105,1.15,3.2))
        floor=binary_closing(floor,iterations=1)
        groups,_=label(floor)
        if not groups[i,j]:
            raise ValueError('Ground not connected')
        floor &= groups==groups[i,j]
        # A continuous low-frequency elevation field, constrained by the measured
        # ground height and local calibration. No interpolation of supervision.
        den=gaussian_filter(direct.astype('f4'),1.6)
        avg=self.height/np.maximum(self.low,1.)
        smoothed=gaussian_filter(avg*direct,1.6)/np.maximum(den,1e-5)
        fraction=np.clip(den*3,0,1)*np.clip((dist-3)/4,0,1)
        elevation=smoothed*fraction
        boxes,stats=self.vertical(dist)
        return np.argwhere(floor),elevation,boxes,dict(
            supported=int((floor&direct).sum()),interpolated=int((floor&~direct).sum()),
            **stats)


def prepare(base,obs,out):
    cv2.setNumThreads(2)
    data=read(obs/'observations.json')
    seq=read(base/'sequence.json')
    cfg=read(base/'calibration.json')
    assert data['sequence']==sha(base/'sequence.json')
    assert data['calibration']==sha(base/'calibration.json')
    assert data['sources']['outdoor24.py']==sha(Path(__file__).with_name('outdoor24.py'))
    cams,B,_=cameras(base/'calibration.json')
    scene=Scene()
    location=np.eye(4)
    reports=[]
    previous=dict(ns=cfg['prior_ns'],scan=cfg['prior_scan'],scan_sha=cfg['prior_sha'])
    prefix=read(base/'prefix.json')
    assert sha(base/'prefix.json')==data['prior'] and prefix['ns']<previous['ns']
    sensor=-B[:3,3]@B[:3,:3]
    for i,(r,pose,row) in enumerate(zip(data['records'],data['odometry'],seq['records'],strict=True)):
        if i:
            location=location@pose['step']
        assert previous['ns']<r['ns']==row['ns'] and r['previous_scan']==previous['scan_sha']
        ego=np.array(r['pose'])
        paths=[local(base/f) for f in r['files']]
        assert [sha(f) for f in paths]==r['hashes']
        raw=[cv2.imread(str(f)) for f in paths]
        repeated=pose.get('duplicate',False)
        assert repeated==(i>0 and previous['scan_sha']==reports[-1]['scan'])
        sweeps=[] if repeated else [(previous,location)]
        if i==0:
            sweeps.insert(0,(prefix,np.linalg.inv(pose['step'])))
        for stamp,transform in sweeps:
            obs_xyz=points(base,stamp['scan'],stamp['scan_sha'])
            source=(obs_xyz-B[:3,3])@B[:3,:3]
            source=source[(np.linalg.norm(source[:,:2],axis=1)<52.)&(np.abs(source[:,2])<20)]
            world=source@transform[:3,:3].T+transform[:3,3]
            cloud=(world-ego[:3,3])@ego[:3,:3]
            valid=body_mask(cloud,r['parked'])
            scene.trace(transform[:3,:3]@sensor+transform[:3,3],world)
            scene.update(world[valid],green_evidence(cloud[valid],cams,raw))
        cells,z,boxes,stats=scene.extract(ego)
        path=out/f'{i:03}.npz'
        np.savez_compressed(path,cells=cells,z=z,boxes=boxes,cell=CELL,half=HALF)
        observed=r['ns']-pose['scan_age_ns']
        assert observed==(reports[-1]['time'] if repeated else previous['ns'])
        reports.append(dict(**stats,file=sha(path),scan=previous['scan_sha'],time=observed,reused=repeated))
        previous=row
    save(out/'scene.json',dict(observations=sha(obs/'observations.json'),records=reports,prefix=prefix,
         sources={str(p):sha(p) for p in [Path(__file__),Path('white/diagnostics/park24.py')]}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('base','observations','out'):
        parser.add_argument(key)
    args=parser.parse_args()
    prepare(local(args.base),local(args.observations),local(args.out))
