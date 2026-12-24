"""Same-frame CARLA/S/M review from completed causal rollouts only."""
from pathlib import Path
import json,subprocess as sp
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from fit_review import write_video
from fit_data import read
from review23 import start

def compare(out,name,clips,tag):
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',23)
    video=write_video(out,name,'2304x864')
    for clip in clips:
        readers=[start(Path('runs',s+'23train',tag,clip+'.mp4')) for s in ('s','m')]
        meta=read(Path('runs/s23/pairs',clip,'manifest.json'))
        src=Path(meta['source'])
        seq=[]
        for t,row in enumerate(meta['frames']):
            im=[Image.fromarray(np.load(src/f'{t:03}_gt.npy'))]
            for r in readers:
                raw=np.frombuffer(r.stdout.read(720*2560*3),'u1').reshape(720,2560,3)
                im.append(Image.fromarray(raw[:,1280:]))
            canvas=Image.new('RGB',(2304,864),'#0e1826')
            draw=ImageDraw.Draw(canvas)
            x,y=np.clip(np.rint(row['anchors'][1] if len(row['anchors'])>1 else [640,340]).astype(int),[192,136],[1088,663])
            for j,a in enumerate(im):
                u=768*j
                draw.text((u+15,10),['CARLA','S  /  9.38 M','M  /  21.06 M'][j]+'      '+clip+f'    {t:02}',font=font)
                canvas.paste(a.resize((768,432)),(u,48))
                canvas.paste(a.crop((x-192,y-136,x+192,y+56)).resize((768,384)),(u,480))
            video.stdin.write(canvas.tobytes())
            if t==48:canvas.resize((1152,432)).save(out/(clip+'_'+tag+'.jpg'),quality=96)
            if 29<=t<35:
                seq.append(np.hstack([np.asarray(a.crop((x-125,y-92,x+125,y+18))) for a in im]))
        for r in readers:assert r.wait()==0
        Image.fromarray(np.vstack(seq)).save(out/(clip+'_'+tag+'.png'))
    video.stdin.close()
    assert video.wait()==0

if __name__=='__main__':
    out=Path('runs/m23train/review')
    out.mkdir()
    compare(out,'common',['validation','valcurve'],'best')
    compare(out,'new',['m5r02','m5r01_right','m5r04','m5r00_left'],'best')
    compare(out,'training',['occlusion','m1r05','m4r15','m2r04_missing'],'best')
    compare(out,'last',['validation','valcurve','m5r02'],'final')
