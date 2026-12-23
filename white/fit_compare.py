"""RGB response against matched controls, and full-size and zoomed audit movies."""
import sys,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from fit_data import read,pair
from fit_review import write_video

def run(root):
    dst=root/'review'
    clips={c['event']:Path(c['source']) for c in read(root/'fit.json') if not c['variant']}
    scores={}
    events=['brake','left','right','hazard']
    boxes={e:read(Path('runs/light_eval01')/(e+'.json')) for e in events}
    movie=write_video(dst,'response','1280x832')
    for t in range(100):
        screen=Image.new('RGB',(1280,832))
        draw=ImageDraw.Draw(screen)
        for i,event in enumerate(['straight']+events):
            pred=np.load(dst/event/f'{t:03}.npy')
            gt=np.load(clips[event]/f'{t:03}_gt.npy')
            if not i:
                ref_pred=pred.astype(float)
                ref_gt=gt.astype(float)
                continue
            for a,(y,r) in enumerate([(526,64),(315,32)]):
                x0=(i-1)*320
                y0=a*416
                label=''
                for row in boxes[event][t*6+3*a:t*6+3*a+3]:
                    state=row['state']
                    ch=row['channel']
                    label+=('?' if state is None else ch if state else '-')
                    if state is None or i==4 or ch!='BLR'[i-1]:continue
                    key=f"{a}_{ch}_{int(state)}"
                    values=[]
                    for part in row['regions']['target'].values():
                        x,b,u,d=part['box']
                        sl=np.s_[int(b)-2:int(np.ceil(d))+2,int(x)-2:int(np.ceil(u))+2]
                        values.append([np.max(abs(pred[sl]-ref_pred[sl])),np.max(abs(gt[sl]-ref_gt[sl]))])
                    scores.setdefault(key,[]).append(np.max(values,0))
                draw.text((x0+4,y0+6),f'{t} {event} '+('lead' if a else 'ego')+' '+label)
                for j,im in enumerate([pred,gt]):
                    crop=im[y-r//2:y+r//2,640-r:640+r]
                    screen.paste(Image.fromarray(crop).resize((320,160),Image.Resampling.NEAREST),(x0,y0+44+j*182))
                    draw.text((x0+4,y0+26+j*182),'Prediction' if not j else 'CARLA')
        movie.stdin.write(screen.tobytes())
        if t in [20,41,54]:screen.save(dst/f'lamps{t}.png')
    movie.stdin.close()
    assert movie.wait()==0
    data={key:dict(n=len(v),median=np.median(v,0).tolist()) for key,v in scores.items()}
    (dst/'response.json').write_text(json.dumps(data,indent=2))
    with (dst/'index.html').open('a') as f:
        f.write('<p><a href="response.mp4">灯态放大对照 · 左至右依次为刹车、左转、右转、双闪。上半自车，下半前车。</a>')
if __name__=='__main__':run(Path(sys.argv[1]))
