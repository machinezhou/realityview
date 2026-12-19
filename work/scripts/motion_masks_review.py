"""Decode the exact RGB samples GMOS saw. Produce a labelled temporal mask audit."""
import json
from pathlib import Path
import subprocess
import sys
import cv2
from PIL import Image
import numpy as np
from av2_control import sha

def review(masks):
    root=Path('runs/av2_continuity')
    data=json.loads((masks/'mask_manifest.json').read_text())
    assert sha(root/'inputs.json')==data['inputs']
    manifest=json.loads((root/'inputs.json').read_text())
    clip=masks/'observations.mp4'
    ff=['ffmpeg','-nostdin','-n','-v','error','-f','rawvideo','-s','1920x816','-r','10',
        '-pix_fmt','bgr24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','14','-threads','4','-movflags','+faststart',str(clip)]
    counts=[]
    with subprocess.Popen(ff,stdin=subprocess.PIPE) as enc:
        for i,sample in enumerate(manifest['frames']):
            canvas=np.full((816,1920,3),(31,24,20),np.uint8)
            values=[]
            for j,c in enumerate(data['cameras']):
                f=masks/f"frame/{c['name']}/{i:05d}.png"
                assert sha(f)==c['masks'][i]['sha256']
                with Image.open(f) as im:
                    seg=np.array(im)
                src=root/f'images/{i:03d}_{j}.jpg'
                assert sha(src)==sample['sha256'][j]
                rgb=cv2.imread(str(src))
                h,w=rgb.shape[:2]
                assert (h,w)==seg.shape
                ratio=min(478/w,366/h)
                size=(round(w*ratio),round(h*ratio))
                small=cv2.resize(rgb,size,interpolation=cv2.INTER_AREA)
                fg=cv2.resize(seg,size,interpolation=cv2.INTER_NEAREST)
                inside=fg>0
                small[inside]=np.rint(small[inside]*.5+np.array([100,116,5])).astype('uint8')
                contours,_=cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(small,contours,-1,(180,255,20),1,cv2.LINE_AA)
                # First four cells: left oblique, center, right oblique, time.
                # Second row: left side, left rear, right rear, right side.
                x,y=((1,0),(0,0),(2,0),(0,1),(3,1),(1,1),(2,1))[j]
                a=x*480+(480-size[0])//2
                b=y*408+38+(366-size[1])//2
                canvas[b:b+size[1],a:a+size[0]]=small
                cv2.putText(canvas,f"{c['name'][5:].replace('_',' ').title()}    {seg.mean()*100:.2f}%",(x*480+14,y*408+28),
                            cv2.FONT_HERSHEY_DUPLEX,.66,(240,238,229),1,cv2.LINE_AA)
                values.append(int(seg.sum()))
            for r,text in enumerate(['AV2   /   GMOS-S',f'{i/10:.1f} s    |    frame {i:03d}',
                                     'Cyan   /   predicted motion','5 frames    |    stride 1',
                                     'No object labels in predictor']):
                cv2.putText(canvas,text,(1460,75+r*64),cv2.FONT_HERSHEY_DUPLEX,.74,
                            (180,255,20) if r==2 else (245,237,220),1,cv2.LINE_AA)
            enc.stdin.write(canvas.tobytes())
            counts.append(values)
    assert enc.returncode==0
    pts=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                'frame=best_effort_timestamp_time','-of','json',str(clip)]))
    np.testing.assert_allclose([float(r['best_effort_timestamp_time']) for r in pts['frames']],np.arange(len(counts))/10)
    counts=np.array(counts)
    info=dict(sha256=sha(clip),frames=len(counts),nonempty=np.sum(counts>0,axis=0).tolist(),
              peak=counts.max(0).tolist(),peak_frame=counts.argmax(0).tolist())
    print(info)
    with (masks/'review.json').open('x') as f:json.dump(info,f,indent=2)

if __name__=='__main__':
    review(Path(sys.argv[1]))
