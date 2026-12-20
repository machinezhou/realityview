"""Post-hoc label-ray checks. Annotation-box intersections are not pixel truth."""
from pathlib import Path
import json
import numpy as np
import cv2
from PIL import Image,ImageFont,ImageDraw
import pyarrow.feather as ft

from paired_common import N,meta,digest,save,Video,verify_video
from paired_av2 import BASE,MASK,CASE
from motion_project import read_masks
from av2_control import LOG,transform,sources,vision,cameras
from av2_verify import projected_box


def analyze(t,a,row,maps,source_mask,proposed):
    # Evaluate all 10 cm samples of the box interior nearest the target in ray coordinates.
    center=a['follow']
    box=np.linalg.inv(transform(row)) @ center
    half=np.array([row[d+'_m'] for d in ('length','width','height')])/2
    y,x=np.where(projected_box(row,center,a['k']))
    d=np.stack([x,y,np.ones_like(x)],1) @ np.linalg.inv(a['k']).T
    rays=d @ box[:3,:3].T
    with np.errstate(divide='ignore'):
        lo=(-half-box[:3,3])/rays
        hi=(half-box[:3,3])/rays
    start=np.maximum(.4,np.minimum(lo,hi).max(1))
    end=np.minimum(40.,np.maximum(lo,hi).min(1))
    imin,imax=np.ceil(start*10).astype(int),np.floor(end*10).astype(int)
    count=np.maximum(imax-imin+1,0)
    ix=np.repeat(np.arange(len(x)),count)
    steps=np.arange(count.sum())+np.repeat(imin-np.cumsum(count)+count,count)
    pos=(d[ix] @ center[:3,:3].T)*steps[:,None]*.1+center[:3,3]
    within=(pos[:,2]>=-.36+.05)&(pos[:,2]<=-.36+4.2)
    pos,ix=pos[within],ix[within]
    z,valid,k=vision(BASE,t,maps)
    hits=np.zeros((len(pos),4),bool)
    for c,cam in enumerate(source_mask['cameras']):
        f=MASK/f"frame/{cam['name']}/{t:05d}.png"
        assert digest(f)==cam['masks'][t]['sha256']
        with Image.open(f) as im:
            fg=cameras.remap_mask(np.array(im)*255,maps[c],z.shape[1:])
        mat=np.linalg.inv(a['views'][t,c]) @ a['ego'][t]
        q=pos @ mat[:3,:3].T+mat[:3,3]
        uv=np.rint((q @ k[c].T)[:,:2]/np.maximum(q[:,2:],1e-5)).astype('int32')
        use=(q[:,2]>.001)&(uv>=0).all(1)&(uv<[504,294]).all(1)
        s=np.flatnonzero(use)
        u,v=uv[s].T
        good=valid[c,v,u]&(z[c,v,u]>=.25)
        positive=fg[v,u]
        dist=z[c,v,u]
        camera_z=q[s,2]
        free=dist>camera_z+.20+.02*camera_z
        hits[s,0]|=good
        hits[s,1]|=good&positive
        hits[s,2]|=good&positive&~free&(camera_z<=dist+2.2)
        hits[s,3]|=good&~positive&free
    def total(accepted):
        return int(np.count_nonzero(np.bincount(ix[accepted],minlength=len(y))))
    return dict(area=len(x),sampled=int(np.unique(ix).size),in_view=total(hits[:,0]),
                foreground=total(hits[:,1]),depth_band=total(hits[:,2]),
                no_veto=total(hits[:,2]&~hits[:,3]),candidate=int(proposed[y,x].sum()))


def run():
    roots=[BASE/'D',*[CASE/('gen_'+k) for k in ['moving','guard','guess']]]
    caps=[]
    ref=None
    for root in roots:
        movie,=root.glob('*/generated.mp4')
        assert verify_video(movie)==meta(root/'video.json')['generated.mp4']['sha256']
        info=meta(root/'measurements.json')
        if ref is None:
            ref=info
        for key in ['seed','source','weights','prompt_sha256','result']:
            assert info[key]==ref[key]
        caps.append(cv2.VideoCapture(str(movie)))
    maps=sources(BASE)
    m=meta(MASK/'mask_manifest.json')
    annotations=LOG/'annotations.feather'
    data=ft.read_table(annotations).to_pylist()
    records={r['timestamp_ns']:r for r in data if r['track_uuid'].startswith('486961')}
    a=dict(np.load(BASE/'poses.npz'))
    alpha,ego=read_masks(BASE/'C')
    _,dynamic=read_masks(CASE/'moving')
    trace=meta(CASE/'trace.json')['records']
    video=Video(CASE/'comparison.mp4',1664,1080)
    bg=Image.new('RGB',(1664,1080),'#121b26')
    pen=ImageDraw.Draw(bg)
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc',24,index=2)
    for i,title in enumerate(['原尺度生成 D','加入运动标记','去掉疑似冲突背景','增加前景颜色提示']):
        x,y=i%2*832,i//2*540
        pen.text((x+20,y+10),title,'#e6f1fb',font)
        pen.text((x+300,y+10),'黄线为后验货车框','#ffdd75',font)
    template=cv2.cvtColor(np.asarray(bg),cv2.COLOR_RGB2BGR)
    rows=[]
    for t,ts in enumerate(a['ts']):
        file=CASE/f'candidates/{t:03d}.npz'
        assert digest(file)==trace[t]['sha256']
        with np.load(file) as h:
            candidate=h['idx']>=0
        outline=[]
        if ts in records:
            ann=records[ts]
            box=projected_box(ann,a['follow'],a['k'])
            if box.any():
                stats=analyze(t,a,ann,maps,m,candidate)
                stats.update(t=t,projected=int((alpha[t]&(box>0)).sum()),
                             moving=int((dynamic[t]&~ego[t]&(box>0)).sum()))
                rows.append(stats)
                outline,_=cv2.findContours(box,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        frame=template.copy()
        for j,cap in enumerate(caps):
            ok,bgr=cap.read()
            assert ok
            cv2.drawContours(bgr,outline,-1,(0,202,255),2,cv2.LINE_AA)
            x,y=j%2*832,j//2*540
            frame[y+60:y+540,x:x+832]=bgr
            cv2.putText(frame,f'{t:03d}   /   {t/10:04.1f} s',(x+621,y+38),0,.71,(231,222,209),1,cv2.LINE_AA)
        video.write(frame)
    for cap in caps:
        assert not cap.read()[0]
        cap.release()
    sums={k:sum(r[k] for r in rows) for k in rows[0] if k!='t'}
    assert [r['t'] for r in rows]==list(range(49,57)) and sums['area']==64113
    save(CASE/'audit.json',dict(summary=sums,rows=rows,labels=digest(annotations),sha256=video.finish()))
    print(sums)


if __name__=='__main__':
    run()
