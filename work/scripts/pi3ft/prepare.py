"""Create independent 25-frame packs. LiDAR and renderer Z only travel in the supervision field."""
import sys, os, time
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv
import numpy as np
import pyarrow.feather as feather
from scipy.spatial.transform import Rotation, Slerp
from core import DATA,ROOT,RING,COUNTS,PAIRS,sha,read,pin,put,room
cv.setNumThreads(1)
W,H=504,294
def transform(a):
    out=np.eye(4)
    out[:3,:3]=Rotation.from_quat([a['q'+k] for k in 'xyzw']).as_matrix()
    out[:3,3]=[a['t'+k+'_m'] for k in 'xyz']
    return out
def table(p,key):
    return {a[key]:a for a in feather.read_table(p,use_threads=False).to_pylist()}
def make_pose(d):
    data=table(d/'city_SE3_egovehicle.feather','timestamp_ns')
    stamps=sorted(data)
    def at(t):
        if t in data:return transform(data[t])
        i=int(np.searchsorted(stamps,t))
        assert 0<i<len(stamps)
        l,r=stamps[i-1:i+1]
        assert l<t<r and r-l<50_000_000
        a,b=transform(data[l]),transform(data[r])
        w=(t-l)/(r-l)
        M=(1-w)*a+w*b
        M[:3,:3]=Slerp([0.,1.],Rotation.from_matrix([a[:3,:3],b[:3,:3]]))([w]).as_matrix()[0]
        return M
    return at

def av2(d):
    plan=read(d/'plan.json')
    assert plan['cameras']==RING and len(plan['ticks'])==25
    hashes=read(d/'files.json')
    assert set(hashes)==set(plan['objects']) and all(sha(d/p)==v for p,v in hashes.items())
    cal=d/'calibration'
    at=make_pose(d)
    intr=table(cal/'intrinsics.feather','sensor_name')
    extr=table(cal/'egovehicle_SE3_sensor.feather','sensor_name')
    polys=read(ROOT/'upstream/driverender_161/realityview/rear_mask.json')['argoverse2']['polygons']
    masked={'ring_rear_left':polys['5'],'ring_rear_right':polys['6']}
    origin=np.linalg.inv(at(plan['ticks'][0]))
    for l,group in zip(plan['ticks'],plan['images'],strict=True):
        a=feather.read_table(d/f'sensors/lidar/{l}.feather',columns=['x','y','z'],use_threads=False)
        xyz=np.column_stack([col.to_numpy() for col in a.columns]).astype('f')
        images=[];poses=[];ks=[];zs=[]
        for c,stamp in zip(RING,group,strict=True):
            r=intr[c]
            cam=at(stamp)@transform(extr[c])
            poses.append(origin@cam)
            im=cv.imread(str(d/f'sensors/cameras/{c}/{stamp}.jpg'))
            h,w=im.shape[:2]
            assert (h,w)==(r['height_px'],r['width_px'])
            # Center crop at the training aspect ratio, not anisotropic stretching.
            hh=min(h,round(w*H/W));ww=min(w,round(h*W/H))
            x,y=(w-ww)//2,(h-hh)//2
            rgb=cv.resize(im[y:y+hh,x:x+ww],(W,H),interpolation=cv.INTER_AREA)
            images.append(rgb[:,:,::-1])
            k=np.array([[r['fx_px']*W/ww,0,(r['cx_px']+.5-x)*W/ww-.5],
                        [0,r['fy_px']*H/hh,(r['cy_px']+.5-y)*H/hh-.5],[0,0,1]],'f')
            ks.append(k)
            # AV2 motion-compensated sweep at l, transformed to the actual camera exposure.
            rel=(np.linalg.inv(cam)@at(l)).astype('f')
            uvz=xyz@(k@rel[:3,:3]).T+k@rel[:3,3]
            uvz=uvz[(uvz[:,2]>.25)&(uvz[:,2]<=120)]
            u,v=np.rint(uvz[:,:2]/uvz[:,2:]).astype('i').T
            ok=(u>=0)&(u<W)&(v>=0)&(v<H)
            z=np.full((H,W),np.inf,'f')
            np.minimum.at(z,(v[ok],u[ok]),uvz[ok,2])
            if c in masked:
                polygon=(np.asarray(masked[c])+.5-[x,y])*[W/ww,H/hh]-.5
                cv.fillPoly(z,[np.rint(polygon).astype('i')],float('inf'))
            # Reject background returns near foreground discontinuities. Do not densify.
            near=np.minimum(cv.erode(z,np.ones((3,3),"B")),120.)
            z[(~np.isfinite(z))|(z>1.08*near+.3)]=0
            zs.append(z)
        yield np.stack(images),np.stack(poses),np.stack(ks),np.stack(zs)

def carla(d):
    frames=read(d/'frames.json')
    f=W/2/np.tan(np.deg2rad(115/2))
    k=np.array([[f,0,W/2-.5],[0,f,H/2-.5],[0,0,1]],'f')
    ue=np.diag([1.,-1.,1.,1.])
    cv2ue=np.array([[0.,0.,1.,0.],[1.,0.,0.,0.],[0.,-1.,0.,0.],[0.,0.,0.,1.]])
    assert len(frames)==25
    np.testing.assert_allclose(np.diff([r['t'] for r in frames]),.6)
    assert np.all(np.diff([r['frame'] for r in frames])>0)
    for i,row in enumerate(frames):
        path=d/row['file']
        assert sha(path)==row['sha']
        with np.load(path) as a:
            poses=ue@a['world']@cv2ue
            if i==0:origin=np.linalg.inv(poses[0])
            rgb=a['rgb']
            b,g,r=np.moveaxis(a['depth_bgr'].astype('f'),-1,0)
        z=((b*256+g)*256+r)*(1000./16777215)
        z[(z<=.25)|(z>120)]=0
        yield rgb,origin@poses,np.tile(k,(8,1,1)),z

def prepare(job):
    kind,name=job
    d=DATA/kind/name
    out=DATA/'packs'/name
    if (out/'ready.json').exists():
        info=read(out/'ready.json')
        assert info['prepare']==sha(__file__) and len(info['frames'])==25
        assert all(sha(out/p)==v for p,v in info['frames'].items())
        return name,sha(out/'ready.json')
    out.mkdir(parents=True,exist_ok=True)
    info=dict(kind=kind,source=sha(d/('frames.json' if kind=='carla' else 'files.json')),
              prepare=sha(__file__),frames={},stats=[])
    generator=(carla if kind=='carla' else av2)(d)
    for i,(rgb,poses,k,z) in enumerate(generator):
        count=8 if kind=='carla' else 7
        assert rgb.shape==(count,H,W,3) and rgb.dtype==np.uint8 and z.shape==rgb.shape[:3]
        assert np.isfinite(poses).all() and np.isfinite(z).all() and np.isfinite(k).all()
        np.testing.assert_allclose(np.linalg.det(poses[:,:3,:3]),1,atol=1e-4)
        n=int((z>0).sum())
        assert n>1000 and rgb.std()>2,(name,i,n,rgb.std())
        info['stats'].append([n,round(float(rgb.mean()),3),round(float(rgb.std()),3)])
        p=out/f'{i:02d}.npz'
        if p.exists():
            with np.load(p) as a:
                for key,v in dict(rgb=rgb,poses=poses,k=k,z=z.astype('f2')).items():
                    assert np.array_equal(a[key],v)
        else:
            with p.open('xb') as w:np.savez(w,rgb=rgb,poses=poses,k=k,z=z.astype('f2'))
        info['frames'][p.name]=sha(p)
    assert len(info['frames'])==25
    put(out/'ready.json',info)
    return name,sha(out/'ready.json')
def main():
    room(40*10**9)
    sources={k:read(DATA/k/'split.json') for k in ('av2','carla')}
    combined={};jobs=[]
    for split,counts in COUNTS.items():
        combined[split]=[]
        for kind,count in zip(sources,counts):
            names=sources[kind][split]
            assert len(names)==count
            for name in names:
                combined[split].append(name)
                jobs.append((kind,name))
    assert len({name for k,name in jobs})==220 and len(PAIRS)==40
    assert not {name for k,name in jobs}.intersection(p.name for p in (ROOT/'data/av2').iterdir())
    with ProcessPoolExecutor(4) as pool:
        byname=dict(pool.map(prepare,jobs))
    pin(DATA/'manifest.json',dict(splits=combined,pairs=[list(p) for p in PAIRS],packs=byname))
    print('PASS',len(byname),'packs',sha(DATA/'manifest.json'))
if __name__=='__main__':main()
