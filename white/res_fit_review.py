"""Render matched and plateau comparisons from saved original evaluations only."""
import numpy as np
from pathlib import Path
import subprocess,json,sys
from PIL import Image, ImageDraw, ImageFont
dest=Path(sys.argv[1])
arc=[Path('runs/memorize03/one'),Path('runs/memorize03/four'),Path('runs/memorize02/video')]
new=[dest/a.name for a in arc]
def get(p):return json.loads(p.read_text())
def make(w,h):
    return Image.new('RGB',(w,h),'#0e2030')
def caption(im,x,y,text,size=22):
    ImageDraw.Draw(im).text((x+6,y+4),text,font=ImageFont.truetype('/usr/share/fonts/truetype/arphic/uming.ttc',size),fill='white')
def writer(name,w,h):
    return subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','10','-i','-','-c:v','libx264','-crf','12','-threads','4','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/(name+'.mp4'))],stdin=subprocess.PIPE)
def reader(p):
    return subprocess.Popen(['ffmpeg','-v','error','-threads','2','-i',str(p),'-pix_fmt','rgb24','-f','rawvideo','-'],stdout=subprocess.PIPE)
def crop(im):
    return im.crop((690,62,1074,238))
def grad(y):
    return np.asarray(y,dtype=float).mean(2)
def stats():
    summary={}
    for a,b in zip(arc,new):
        summary[b.name]={}
        seq=summary[b.name]
        seq['run']=get(b/'result.json')
        for folder,name,tag in [(a,'final','640'),(b,'matched','1280'),(b,'final','extended')]:
            seq[tag]=get(folder/(name+'.json'))['mean']
            val=get(folder/'scores.json')
            seq[tag+'_end']=[(k,v['mean'][:3]) for k,v in list(val.items())[-4:]]
        print(b.name,seq['run']['steps'],seq['run']['plateau'])
        for k in ['640','1280','extended']:print(k,np.round(seq[k],5))
    (dest/'comparison.json').write_text(json.dumps(summary,indent=2))

def still():
    im=make(1152,4*214)
    gt=Image.fromarray(np.load('runs/white07/straight/041_gt.npy'))
    for col,(a,b,s) in enumerate(zip(arc,new,['单帧','连续四帧','整段100帧'])):
        for j,(frame,title) in enumerate([(gt,'CARLA 真值'),(Image.open(a/'final.png'),'640 历史基线'),(Image.open(b/'matched.png'),'1280 相同步数'),(Image.open(b/'final.png'),'1280 终点')]):
            caption(im,col*384,j*214,s+'  /  '+title)
            im.paste(crop(frame),(col*384,j*214+36))
    im.save(dest/'comparison.png')
def render():
    paths=[arc[-1]/'final.mp4',new[-1]/'matched.mp4',new[-1]/'final.mp4']
    streams=[reader(p) for p in paths]
    video=writer('review',1920,840)
    full=writer('matched',1920,402)
    diff=[]
    for t in range(100):
        a=[np.frombuffer(r.stdout.read(2560*720*3),np.uint8).reshape(720,2560,3) for r in streams]
        diff.append(float(abs(a[0][:,:1280].astype(float)-a[1][:,:1280]).mean()))
        images=[Image.fromarray(a[0][:,:1280])]+[Image.fromarray(d[:,1280:]) for d in a]
        im=make(1920,840)
        wide=make(1920,402)
        for j,(frame,title) in enumerate(zip(images,['CARLA 真值','640 基线','1280 相同步数','1280 终点'])):
            x=(j%2)*960;y=j//2*420
            caption(im,x,y,f'{title}  /  {t:03} 帧')
            im.paste(frame.resize((640,360),1),(x,y+42))
            im.paste(frame.crop((728,52,1048,232)),(x+640,y+42))
            im.paste(frame.crop((480,260,800,440)),(x+640,y+222))
            if j<3:
                caption(wide,j*640,0,f'{title}  /  {t:03} 帧')
                wide.paste(frame.resize((640,360),1),(j*640,42))
        video.stdin.write(im.tobytes())
        full.stdin.write(wide.tobytes())
    for r in streams:
        assert r.stdout.read()==b'' and r.wait()==0
    for v in (video,full):
        v.stdin.close()
        assert v.wait()==0
    print('GT decoded MAE',np.mean(diff))
if __name__=='__main__':
    stats()
    still()
    render()
