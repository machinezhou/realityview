from paired_common import ROOT,N,meta,digest,save
from PIL import Image,ImageFont,ImageDraw
from pathlib import Path
import subprocess as sp
import cv2 as cv
import numpy as np
folder=Path(__file__).parent
path=folder/'depth_comparison.mp4'
w=960
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc',27,index=2)
def panel(z):
    v=np.clip(np.log(np.maximum(z,.5)/.5)/np.log(120),0,1)
    rgb=cv.applyColorMap((255*v).astype('B').reshape(-1,768),cv.COLORMAP_TURBO).reshape(4,768,768,3)
    rgb[(z<=.25)|(z>120)]=0
    a,b,c,d=[cv.resize(k,(480,480),interpolation=cv.INTER_AREA) for k in rgb]
    return np.vstack([np.hstack([a,b]),np.hstack([c,d])])
proc=sp.Popen(['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-s','1920x1024','-pix_fmt','bgr24','-r','10','-i','-','-c:v','libx264','-crf','14','-preset','veryfast','-threads','6','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=sp.PIPE)
for route,gt,label in [('straight','space01','直行'),('turn','transfer01_turn','右转')]:
    dirs=[ROOT/'runs'/('night_pair_'+route),ROOT/'runs'/gt]
    refs=[meta(r/'study/roadview/frozen.json')['source_range'] for r in dirs]
    for t in range(N):
        pair=[]
        for r,hashes in zip(dirs,refs):
            p=r/f'distance/{t:03}.npy'
            assert digest(p)==hashes[t]
            z=np.load(p)
            if route=='turn' and t==48:
                assert abs(float(z[3,402,353])-[10.66195,49.18723][len(pair)])<.0001
            pair.append(panel(z))
        header=Image.new('RGB',(1920,64),'#0d1927')
        draw=ImageDraw.Draw(header)
        for j,caption in enumerate(['当前估计深度','CARLA 真实深度']):
            draw.text((24+j*w,32),caption,font=font,anchor='lm',fill=['#74e5d5','#ffcf85'][j])
            draw.text((w*(j+1)-26,32),f'{label}   {t/10:.1f} s',font=font,anchor='rm',fill='#dce4ef')
        proc.stdin.write(cv.cvtColor(np.asarray(header),cv.COLOR_RGB2BGR).tobytes())
        proc.stdin.write(np.hstack(pair).tobytes())
proc.stdin.close()
assert proc.wait()==0
v=cv.VideoCapture(str(path))
samples=[]
for i in range(202):
    ok,im=v.read()
    assert ok and im.shape==(1024,1920,3)
    if i in (41,100,101,148,149,150):
        samples.append(cv.resize(im,(480,256),interpolation=cv.INTER_AREA))
assert not v.read()[0]
v.release()
times=sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','json',str(path)])
import json
np.testing.assert_allclose([float(f['best_effort_timestamp_time']) for f in json.loads(times)['frames']],np.arange(202)/10)
cv.imwrite(str(folder/'check.jpg'),np.vstack([np.hstack(samples[i:i+2]) for i in [0,2,4]]))
print(path,path.stat().st_size)
