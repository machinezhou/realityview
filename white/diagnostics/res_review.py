"""Matched source and prediction review. Frame numbers are zero-based."""
from scale_check import *
import subprocess
pair=Path('runs/res_pair02')
dst=Path('runs/res_eval01')
font=ImageFont.truetype('/usr/share/fonts/truetype/arphic/uming.ttc',24)
def movie(name,w,h):
    return subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','10','-i','-','-c:v','libx264','-crf','12','-threads','4','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(dst/(name+'.mp4'))],stdin=subprocess.PIPE)
def cap(im,x,y,text):
    ImageDraw.Draw(im).text((x+10,y+4),text,font=font,fill='white')
def picture(a):return Image.fromarray(np.ascontiguousarray(a))
def contrast(b):return float(b[1]-b[[0,2]].mean())
video=movie('comparison',1920,800)
wide=movie('full',1920,400)
evidence=[]
windows=json.loads((out/'scales.json').read_text())['window']
for t in range(100):
    if t%4==0:
        arrays=[np.load(dst/f'{k}_{t:03}.npy') for k in ['native','large','down','up']]
    gt=np.load(p/f'{t:03}_gt.npy')
    preds=[gt]+[a[t%4] for a in arrays]
    fish=[np.load(pair/f'{t:03}_{n}.npy',mmap_mode='r') for n in (640,1280)]
    im=Image.new('RGB',(1920,800),'#132537')
    v=Image.new('RGB',(1920,400),'#132537')
    for j,n in enumerate((640,1280)):
        z=j+1
        for i,(cam,x,y) in enumerate([(0,50,225),(2,380,225)]):
            tile=fish[j][cam,z*y:z*(y+120),z*x:z*(x+240)]
            left=i*960+j*480
            im.paste(picture(tile).resize((480,240),0),(left,40))
            cap(im,left,0,('前视' if i==0 else '左视')+f'原图   {n} × {n}')
    labels=['CARLA 真值','640 原生输入','1280 原生输入','1280 缩至 640','640 插值至 1280']
    for j in range(3):
        cap(v,j*640,0,labels[j]+f'    {t:03} / 099')
        v.paste(picture(preds[j]).resize((640,360),1),(j*640,40))
        cap(im,j*640,280,labels[j]+f'    {t:03} / 099')
        im.paste(picture(preds[j][80:320,:480]).resize((640,320),3),(j*640,320))
    for j in range(5):
        cap(im,j*384,640,labels[j])
        im.paste(picture(preds[j][170:230,140:332]).resize((384,120),0),(j*384,680))
    for r in windows:
        if r['t']!=t:continue
        uv=np.array(r['uv'])
        x=np.array(r['x'])
        src=[contrast(scan(a[r['cam']],np.linspace(*((uv+.5)*z-.5),3))) for z,a in enumerate(fish,1)]
        pred=[contrast(scan(a,np.linspace(*np.stack([x,[212,212]],axis=1),3))) for a in preds]
        evidence.append([t,r['cam'],*src,*pred])
    if t in (20,48,78):im.save(dst/f'view{t}.png')
    video.stdin.write(im.tobytes())
    wide.stdin.write(v.tobytes())
for proc in [wide,video]:
    proc.stdin.close()
    assert proc.wait()==0
print(np.mean(evidence,axis=0))
(dst/'window.json').write_text(json.dumps(evidence))
