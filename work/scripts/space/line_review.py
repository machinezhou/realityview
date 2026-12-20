"""Render a read-only explanation of road holes, plus pixel-level cross tabs."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from common import np, cv, N, Video, digest, save, meta, file_at
from paired_video import FONT
from paired_common import verify_video
from line_audit import RESULT, FILM, KINDS

# RGB palette. A shared colour for adjacent support with no same-pixel match.
COLORS = np.array([[0,0,0],[46,238,162],[255,192,47],[255,192,47],[255,65,77],
                   [167,144,252],[99,190,255]],'uint8')
ZOOM = (316,148,208,80)


@lru_cache(None)
def font(size):
    return ImageFont.truetype(FONT,size,index=2)


def compose(pic,category,t):
    display = Image.new('RGB',(1680,980),(16,25,35))
    context = ImageDraw.Draw(display)
    def label(x,y,s,size=24,color='#f7f8fc'):
        context.text((x,y),s,font=font(size),fill=color,anchor='lm')
    label(18,30,'原片  /  右下角的同期投影',26)
    label(862,30,'只标出路面缺口',26)
    label(1462,30,f'{t/10:04.1f} 秒    {t:03d} 帧',22,'#a6bbc9')
    # Use the decoded movie at left. The right view uses only masks, no target RGB.
    muted = cv.cvtColor(cv.cvtColor(pic,cv.COLOR_RGB2GRAY),cv.COLOR_GRAY2RGB)
    muted = (muted.astype('f')*.44).astype('uint8')
    mask = category>0
    muted[mask] = COLORS[category[mask]]
    x,y,w,h = ZOOM
    for u,img in [(0,pic),(848,muted)]:
        display.paste(Image.fromarray(img),(u,60))
        context.rectangle((u+x-2,60+y-2,u+x+w+1,60+y+h+1),outline='#ffffff',width=1)
        zoom = Image.fromarray(img[y:y+h,x:x+w]).resize((832,320),Image.Resampling.NEAREST)
        display.paste(zoom,(u,602))
    label(18,570,'白框放大  ×4',22,'#b7c4cf')
    for u,i,title in [(288,1,'同一像素有采样'),(606,2,'仅附近或两侧有采样'),(986,4,'前景遮挡'),
                      (1210,5,'无法确认'),(1436,6,'视场之外')]:
        context.rounded_rectangle((u,559,u+22,581),radius=4,fill=tuple(COLORS[i]))
        label(u+34,570,title,23)
    if 38<=t<=47 or 60<=t<=68:
        note = '看右上图左侧。车辆经过时，车旁出现了被挡住的路面。'
    else:
        note = '看右下放大图。绿色和黄色都能找到路面证据，只有绿色找到落在同一像素内的采样。'
    label(18,949,note,22,'#dee6ef')
    label(1358,949,'后验核查  /  未填补画面',22,'#a6bbc9')
    return cv.cvtColor(np.asarray(display),cv.COLOR_RGB2BGR)


def run():
    a = meta(RESULT/'index.json')
    path = FILM/'current.mp4'
    assert verify_video(path)==a['film']
    assert a['kinds']==KINDS
    src = cv.VideoCapture(str(path))
    assert src.isOpened()
    video = Video(RESULT/'road.mp4',1680,980)
    cross = {k:Counter() for k in KINDS}
    for t in range(N):
        ok,img = src.read()
        assert ok and img.shape==(480,832,3)
        file = file_at(RESULT,t)
        assert digest(file)==a['rows'][t]['sha256']
        with np.load(file) as data:
            kind,road,lines,gate,removed = [data[k] for k in ('kind','road','long','gate','filtered')]
        assert not np.any(gate&removed)
        for i,k in enumerate(KINDS):
            sel = (kind==i+1)&lines
            cross[k].update(n=int(sel.sum()),filtered=int((removed&sel).sum()),gate=int((gate&sel).sum()))
        frame = compose(cv.cvtColor(img,cv.COLOR_BGR2RGB),np.where(road,kind,0),t)
        video.write(frame)
    assert not src.read()[0]
    src.release()
    movie = video.finish()
    for k,counts in cross.items():
        assert counts['n']==a['stats']['road_long'][k]
    save(RESULT/'review.json',dict(film=movie,audit=digest(RESULT/'index.json'),script=digest(Path(__file__)),
                                   road_long=cross,zoom=ZOOM,colors=COLORS.tolist()))


if __name__=='__main__':
    run()
