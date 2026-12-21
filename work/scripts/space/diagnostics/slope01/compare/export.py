"""Read-only presentation of frozen frame pairs. Ranges are not recomputed."""
from paired_common import ROOT,N,Video,meta,save,digest
from PIL import Image,ImageDraw,ImageFont
import cv2 as cv,numpy as np
from pathlib import Path
out=Path(__file__).parent
r=ROOT/'runs'
source=r/'transfer01_turn'
pair=r/'night_pair_turn'
cam=source/'camera'
original=meta(r/'night01/videos.json')
for route in ['straight','turn']:
    key='runs/night01_'+route+'/review/depth.mp4'
    assert digest(ROOT/key)==original[key]
rh=meta(cam/'streams.json')['frames']
hashes=[meta(b/'study/roadview/frozen.json')['source_range'] for b in [pair,source]]
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
title=ImageFont.truetype(font,25,index=2)
body=ImageFont.truetype(font,21,index=2)
small=ImageFont.truetype(font,17,index=2)
w=576
x,y=353,402
def band(parts):
    a=Image.new('RGB',(w*3,56),'#0e1c2d')
    p=ImageDraw.Draw(a)
    for j,label in enumerate(parts):
        p.text((w*j+17,28),label,anchor='lm',font=title,fill=['#f3f7ff','#80eadb','#ffcf85'][j])
    return cv.cvtColor(np.asarray(a),cv.COLOR_RGB2BGR)
def color(z):
    norm=np.clip(np.log(np.maximum(.5,z)/.5)/np.log(120),0,1)
    im=cv.applyColorMap((255*norm).astype('B'),cv.COLORMAP_TURBO)
    im[(z<=.25)|(z>120)]=0
    return im
def legend():
    a=Image.new('RGB',(w*3,76),'#0e1c2d')
    p=ImageDraw.Draw(a)
    p.text((20,38),'固定像素 (353, 402)   ·   4.8 秒对应桥边草坡',anchor='lm',font=body,fill='#edf2fc')
    p.text((1340,38),'黑色表示无有效距离或超出 120 米',anchor='lm',font=body,fill='#edf2fc')
    for v in [.5,1,2,5,10,20,40,60]:
        q=600+int(np.log(v/.5)/np.log(120)*682)
        p.text((q,49),str(v)+' m',anchor='mm',font=small,fill='#d2dfea')
    img=cv.cvtColor(np.asarray(a),cv.COLOR_RGB2BGR)
    img[13:28,600:1283]=color(np.geomspace(.5,60,683)[None,:])
    return img
def number(v):
    return f'{v:.2f} 米' if .25<v<=120 else '无有效距离'
foot=legend()
path=out/'right_depth.mp4'
audit=[]
for t in range(N):
    fn=cam/f'lenses/{t:03}.npy'
    assert digest(fn)==rh[t]
    rgb=np.load(fn,mmap_mode='r')[3]
    d=[]
    for b,refs in zip([pair,source],hashes):
        f=b/f'distance/{t:03}.npy'
        assert digest(f)==refs[t]
        d.append(np.load(f,mmap_mode='r')[3])
    zs=[float(im[y,x]) for im in d]
    audit.append(zs)
    if t==48: assert np.allclose(zs,[10.661953,49.187225])
    top,detail=[],[]
    for im in [rgb,*map(color,d)]:
        full=cv.resize(im,(w,w),interpolation=cv.INTER_AREA)
        cv.rectangle(full,(round((x-96)*.75),round((y-38)*.75)),(round((x+96)*.75),round((y+38)*.75)),(245,245,245),1)
        a=cv.resize(im[y-38:y+38,x-96:x+96],(w,228),interpolation=cv.INTER_NEAREST)
        for width,col in [(4,(12,16,22)),(2,(255,255,255))]:
            cv.circle(a,(289,115),10,col,width,cv.LINE_AA)
        top.append(full)
        detail.append(a)
    total=np.vstack([band([f'右鱼眼原图     {t/10:.1f} 秒','当前视觉估深','CARLA 真实深度   /   仅评估']),
        np.hstack(top),band(['白框局部放大    ·    圆圈为取样点','估计距离    '+number(zs[0]),'真实距离    '+number(zs[1])]),np.hstack(detail),foot])
    if not t: writer=Video(path,*total.shape[1::-1])
    writer.write(total)
sha=writer.finish()
save(out/'values.json',dict(video=sha,code=digest(Path(__file__)),rgb=digest(cam/'streams.json'),depth=[digest(b/'study/roadview/frozen.json') for b in (pair,source)],xy=[x,y],columns=['visual_m','reference_m'],measurements=audit))
vid=cv.VideoCapture(str(path))
for t in range(N):
    ok,im=vid.read()
    assert ok and im.shape==total.shape
    if t==48: cv.imwrite(str(out/'frame48.jpg'),cv.resize(im,(1152,660),interpolation=cv.INTER_AREA))
    if t in (46,47,48,49,50):
        if t==46: frames=[]
        frames.append(cv.resize(im[632:916],(864,142),interpolation=cv.INTER_AREA))
assert not vid.read()[0]
cv.imwrite(str(out/'consecutive.jpg'),np.vstack(frames))
print('101 frames verified',path.stat().st_size,audit[48])
