"""Independent AV2 annotation audit. No values from this script can reach model inputs."""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import pyarrow.feather as ft

from paired_common import N, save, digest, meta, Video
from paired_av2 import BASE, MASK, CASE
from motion_verify_tracks import samples
from av2_control import LOG, transform
from av2_verify import projected_box


def samples_in_box(a,ann):
    mask=projected_box(ann,a['follow'],a['k'])
    y,x=np.where(mask)
    transform_box=np.linalg.inv(transform(ann)) @ a['follow']
    half=np.array([ann[d+'_m'] for d in ('length','width','height')])/2
    rays=np.stack([x,y,np.ones_like(x)],1) @ np.linalg.inv(a['k']).T @ transform_box[:3,:3].T
    o=transform_box[:3,3]
    with np.errstate(divide='ignore'):
        l0=(-half-o)/rays
        l1=(half-o)/rays
    start=np.maximum(.4,np.minimum(l0,l1).max(1))
    stop=np.minimum(40.,np.maximum(l0,l1).min(1))
    lo,hi=np.ceil(start*10).astype(int),np.floor(stop*10).astype(int)
    counts=np.maximum(hi-lo+1,0)
    ids=np.repeat(np.arange(len(y)),counts)
    depth=np.arange(counts.sum())+np.repeat(lo-np.cumsum(counts)+counts,counts)
    return mask,ids,(rays[ids]*depth[:,None]*.1+o).astype('f')


def transform_points(pts,mat):
    return pts @ mat[:3,:3].T + mat[:3,3]


def project_local(pts,mat,k,w,h):
    q=transform_points(pts,mat)
    pixel=q @ k.T
    use=q[:,2]>.05
    uv=np.rint(pixel[:,:2]/np.maximum(q[:,2:],.05)).astype('int32')
    use &= (uv>=0).all(1)&(uv<[w,h]).all(1)
    return use,uv[use]


def run():
    pose=dict(np.load(BASE/'poses.npz'))
    old=meta(BASE/'tracks.json')
    path=LOG/'annotations.feather'
    assert digest(path)==old['labels_sha256']
    labels={r['timestamp_ns']:r for r in ft.read_table(path).to_pylist() if r['track_uuid'].startswith('486961')}
    info=meta(MASK/'mask_manifest.json')
    clouds={}
    for t,ts in enumerate(pose['ts']):
        if ts not in labels:
            continue
        ann=labels[ts]
        f=LOG/f'sensors/lidar/{ts}.feather'
        assert digest(f)==old['lidar_sha256'][t]
        pts,_=samples(f,pose['ego'][t],ann)
        clouds[t]=transform_points(pts,np.linalg.inv(transform(ann)))
    # Non-overlapping sweeps for each evaluation frame, explicit rigid-object assumption.
    union=np.concatenate(list(clouds.values()))
    print('frames',len(clouds),'points',len(union))
    intr=[]
    for c in range(7):
        fx,fy,cx,cy=np.loadtxt(BASE/f'intrinsics/{c}.txt')[:4]
        intr.append(np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]],'f'))
    records=[]
    clip=Video(CASE/'box_review.mp4',1664,1048)
    generated,= (BASE/'D').glob('*/generated.mp4')
    v=cv2.VideoCapture(str(generated))
    for t,ts in enumerate(pose['ts']):
        ok,image=v.read()
        assert ok
        ann=labels.get(ts)
        intersect=ann is not None and projected_box(ann,pose['follow'],pose['k']).any()
        if intersect:
            box,idx,local=samples_in_box(pose,ann)
            mat=np.linalg.inv(pose['follow']) @ transform(ann)
            other=np.concatenate([s for j,s in clouds.items() if j!=t])
            same,_=project_local(clouds[t],mat,pose['k'],832,480)
            hits,uv=project_local(other,mat,pose['k'],832,480)
            sparse=np.zeros((480,832),np.uint8)
            sparse[uv[:,1],uv[:,0]]=1
            row=dict(t=t,area=int(box.sum()),sampled=int(np.unique(idx).size),points_now=int(same.sum()),
                     points_other=int(hits.sum()),unique_other=int(sparse.sum()),cameras=[])
            raw_visible=np.zeros(len(local),bool)
            raw_hit=raw_visible.copy()
            contours,_=cv2.findContours(box,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            audited=image.copy()
            cv2.drawContours(audited,contours,-1,(0,200,255),2)
            audited[cv2.dilate(sparse,np.ones((3,3),'uint8'))>0]=(80,255,60)
        views=[]
        for c,cam in enumerate(info['cameras']):
            if not intersect and c not in (5,6):
                continue
            src=BASE/f'images/{t:03d}_{c}.jpg'
            f=MASK/f"frame/{cam['name']}/{t:05d}.png"
            assert digest(f)==cam['masks'][t]['sha256']
            with Image.open(f) as im:
                fg=np.array(im)>0
            h,w=fg.shape
            if intersect:
                transform_camera=np.linalg.inv(pose['views'][t,c]) @ pose['ego'][t] @ transform(ann)
                good,px=project_local(local,transform_camera.astype('f'),intr[c],w,h)
                yes=fg[px[:,1],px[:,0]]
                raw_visible |= good
                raw_hit[good] |= yes
                row['cameras'].append([c,int(good.sum()),int(yes.sum())])
            if c in (5,6):
                bgr=cv2.imread(str(src))
                bgr[fg]=np.rint(bgr[fg]*.75+np.array([62,58,2])).astype('uint8')
                if intersect and len(px)>2:
                    cv2.polylines(bgr,[cv2.convexHull(px)],True,(0,200,255),5,cv2.LINE_AA)
                preview=cv2.resize(bgr,(640,480),interpolation=cv2.INTER_AREA)
                views.append(np.pad(preview,((0,0),(96,96),(0,0))))
        if intersect:
            row.update(visible=int(np.unique(idx[raw_visible]).size),foreground=int(np.unique(idx[raw_hit]).size))
            records.append(row)
        else:
            audited=image.copy()
        panel=np.full((1048,1664,3),(34,25,18),np.uint8)
        for j,(view,title) in enumerate(zip([*views,audited,image],['Rear left   /   box-ray volume in yellow',
                'Rear right   /   motion in cyan','Box + other-time surface samples in green','Unmodified visual result'])):
            x,y=j%2*832,j//2*524
            panel[y+44:y+524,x:x+832]=view
            cv2.putText(panel,title,(x+16,y+29),0,.70,(232,239,248),1,cv2.LINE_AA)
            cv2.putText(panel,f'{t:03d}',(x+762,y+29),0,.70,(232,239,248),1,cv2.LINE_AA)
        clip.write(panel)
    assert not v.read()[0]
    v.release()
    summary={k:sum(r[k] for r in records) for k in records[0] if k not in ['t','cameras']}
    print(summary)
    save(CASE/'box_review.json',dict(summary=summary,rows=records,sha256=clip.finish(),count=len(clouds),
                                     total_samples=len(union),source=digest(BASE/'tracks.json')))


if __name__=='__main__':
    run()
