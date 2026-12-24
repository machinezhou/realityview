"""Offline side-by-side review. No training or inference."""
import subprocess as sp
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
root=Path('runs/s23train')
out=root/'review'
out.mkdir(exist_ok=True)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
def start(p):
    return sp.Popen(['ffmpeg','-loglevel','error','-threads','2','-i',str(p),'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=sp.PIPE)
def combine(name,clips):
    enc=sp.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','10','-i','-','-c:v','libx264','-crf','15','-preset','veryfast','-threads','5','-pix_fmt','yuv420p','-movflags','+faststart',str(out/(name+'.mp4'))],stdin=sp.PIPE)
    for clip in clips:
        prior=clip in ('validation','valcurve')
        paths=[root/'best'/(clip+'.mp4'),root/'final'/(clip+'.mp4')]
        if prior:paths.append(Path('runs/multi_train01/best')/(clip+'.mp4'))
        readers=[start(p) for p in paths]
        meta=json.loads((Path('runs/s23/pairs')/clip/'manifest.json').read_text())
        src=Path(meta['source'])
        strips=[]
        for i in range(100):
            images=[np.frombuffer(r.stdout.read(720*2560*3),'u1').reshape(720,2560,3)[:,1280:] for r in readers]
            gt=np.load(src/f'{i:03}_gt.npy')
            if prior:side=images[2]
            else:
                fish=np.load(src/f'{i:03}_fish.npy')
                side=np.vstack([np.hstack([np.asarray(Image.fromarray(x).resize((360,360))) for x in row]) for row in [fish[:2],fish[2:]]])
                side=np.pad(side,((0,0),(280,280),(0,0)))
            canvas=Image.new('RGB',(1920,1080))
            draw=ImageDraw.Draw(canvas)
            for j,(a,label) in enumerate(zip([gt,side,*images[:2]],['CARLA', '2.2  /  140' if prior else 'Front + rear  /  Left + right','2.3  /  15','2.3  /  55'])):
                x,y=j%2*960,j//2*540
                canvas.paste(Image.fromarray(a).resize((960,540)),(x,y))
                draw.rectangle([x,y,x+352,y+25],fill='#102032')
                draw.text((x+6,y+2),f'{label}   {clip}   {i:02}',font=font)
            enc.stdin.write(canvas.tobytes())
            if i==48:canvas.resize((960,540)).save(out/(clip+'.jpg'),quality=95)
            if 29<=i<=36:
                v=meta['frames'][i]['anchors']
                u,y=np.clip(np.rint(v[-1]).astype(int),[120,110],[1160,690])
                strips.append(np.hstack([a[y-105:y+25,u-120:u+120] for a in [gt,*images[:2]]]))
        for r in readers:assert r.wait()==0
        Image.fromarray(np.vstack(strips)).save(out/(clip+'_seq.png'))
    enc.stdin.close()
    assert enc.wait()==0
if __name__=='__main__':
    combine('matched',['validation','valcurve'])
    combine('heldout',['m5r02','m5r01_right','m5r04'])
    combine('train',['occlusion','m1r05','m4r15','m2r04_missing'])
