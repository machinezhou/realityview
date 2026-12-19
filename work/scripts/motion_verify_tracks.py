"""Post-hoc sensor-space evaluation. Neither annotations nor ranges enter the frozen predictor."""
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.feather as ft
from PIL import Image
from av2_control import LOG, transform, sha, sources, vision
from av2_verify import projected_box

BASE=Path('runs/av2_continuity')


def samples(f,pose,ann):
    # Use independently measured points inside each annotated cuboid as sparse probes.
    buf=ft.read_table(f,columns=['x','y','z'])
    xyz=np.stack([buf[k].to_numpy() for k in ('x','y','z')],1).astype('f')
    box=transform(ann)
    local=(xyz-box[:3,3]) @ box[:3,:3]
    half=np.array([ann[d+'_m'] for d in ('length','width','height')])/2
    inside=np.all(np.abs(local)<half,axis=1)&(local[:,2]>-half[2]+.12)
    return xyz[inside],(pose@box)[:3,3]


def index(xyz,k,w,h):
    uv=xyz[:,:2]/np.maximum(xyz[:,2:],1e-5)*k[[0,1],[0,1]]+k[:2,2]
    u,v=np.rint(uv).astype(np.int64).T
    good=(xyz[:,2]>0.1)&(u>=0)&(u<w)&(v>=0)&(v<h)
    return good,u[good],v[good]


def verify(masks,root,base=BASE):
    a=dict(np.load(base/'poses.npz'))
    labels=LOG/'annotations.feather'
    data=ft.read_table(labels).to_pylist()
    info=json.loads((masks/'mask_manifest.json').read_text())
    geometry=json.loads((base/'E/stats.json').read_text())['rows']
    names=['990258','486961']
    objects={n:{d['timestamp_ns']:d for d in data if d['track_uuid'].startswith(n)} for n in names}
    maps=sources(base)
    intr=[np.loadtxt(base/f'intrinsics/{c}.txt')[:4] for c in range(7)]
    rows={n:[] for n in names}
    raw=[]
    for t,stamp in enumerate(a['ts']):
        z,valid,k=vision(base,t,maps)
        z*=geometry[t]['height']['multiplier']
        points={}
        f=LOG/f'sensors/lidar/{stamp}.feather'
        raw.append(sha(f))
        for n in names:
            ann=objects[n].get(stamp)
            if ann is None:continue
            points[n],world=samples(f,a['ego'][t],ann)
            target=projected_box(ann,a['follow'],a['k'])
            rows[n].append(dict(t=t,world=world.tolist(),pts=len(points[n]),
                                projected_px=int(target.sum()),views=[]))
        for c,stream in enumerate(info['cameras']):
            with Image.open(masks/f"frame/{stream['name']}/{t:05d}.png") as im:
                seg=np.array(im)
            fx,fy,cx,cy=intr[c]
            native=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
            cam=np.linalg.inv(a['views'][t,c])@a['ego'][t]
            for n,xyz in points.items():
                q=xyz@cam[:3,:3].T+cam[:3,3]
                s,u,v=index(q,native,seg.shape[1],seg.shape[0])
                in_grid,x,y=index(q,k[c],z.shape[2],z.shape[1])
                keep=valid[c,y,x]
                ratio=(z[c,y,x]/q[in_grid,2])[keep]
                if len(u):
                    rows[n][-1]['views'].append(dict(c=c,count=len(u),moving=int(seg[v,u].sum()),
                        grid=len(ratio),absrel=float(abs(ratio-1).sum()),ratio_sum=float(ratio.sum())))
    result={}
    for n,track in rows.items():
        world=np.array([v['world'] for v in track])
        speeds=np.linalg.norm(world[10:]-world[:-10],axis=1)
        stats=dict(world_span_m=np.ptp(world,axis=0).tolist(),one_sec_displacement=np.percentile(speeds,[0,50,100]).tolist())
        for key,group in [('all',track),('in_frustum',[v for v in track if v['projected_px']>0])]:
            views=[x for v in group for x in v['views']]
            total=sum(v['count'] for v in views)
            depth_n=sum(v['grid'] for v in views)
            stats[key]=dict(count=total,marked=sum(v['moving'] for v in views)/max(1,total),grid=depth_n,
                    absrel=sum(v['absrel'] for v in views)/max(1,depth_n),
                    mean_ratio=sum(v['ratio_sum'] for v in views)/max(1,depth_n))
        result[n]=stats
    with (root/'tracks.json').open('x') as f:
        json.dump(dict(summary=result,rows=rows,lidar_sha256=raw,labels_sha256=sha(labels)),f,indent=2)
    print(result)


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
