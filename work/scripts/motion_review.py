"""Frame-aligned F/M/H/U controls. Export panels and measure each change separately."""
import json
import sys
from pathlib import Path
import subprocess

import cv2
import numpy as np
from av2_control import sha
from dr_consistency import analyze
from motion_project import BASE, read_masks


def verify(path):
    pts=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                'frame=best_effort_timestamp_time','-of','json',str(path)]))
    np.testing.assert_allclose([float(r['best_effort_timestamp_time']) for r in pts['frames']],np.arange(101)/10)
    return sha(path)


def render(root,mode):
    dest=root/(mode+'.mp4')
    panels={'F':BASE/'E',**{k:root/k for k in 'MHU'}}
    labels=['F    Height baseline','M    Current motion mask','H    Mask + filtered history','U    Mask + unfiltered history']
    subtitle='Projection' if mode=='projection' else 'Generated'
    alpha,ego=read_masks(BASE/'E')
    _,motion=read_masks(root/'M')
    new_motion=motion & ~ego
    h=np.load(root/'H/age.npz')['frames']
    u=np.load(root/'U/age.npz')['frames']
    records=[]
    scores={}
    clips={}
    if mode=='generated':
        for k,src in panels.items():
            directory=BASE/'F' if k=='F' else root/f'out_{k}'
            path,=directory.glob('*/generated.mp4')
            assert verify(path)==json.loads((directory/'video.json').read_text())['generated.mp4']['sha256']
            info=json.loads((directory/'measurements.json').read_text())
            assert info['seed']==0 and info['result']['windows']==6 and info['status']=='PASS'
            if k=='F':
                baseline=info
            for field in ('source','seed','weights','prompt_sha256','result'):
                assert info[field]==baseline[field]
            clips[k]=cv2.VideoCapture(str(path))
            scores[k]=analyze(src,path)['summary']
    cmd=['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-s','1664x1048','-r','10','-pix_fmt',
         'bgr24','-i','-','-c:v','libx264','-preset','fast','-crf','15','-pix_fmt','yuv420p','-threads','5',
         '-movflags','+faststart',str(dest)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for t in range(101):
            grid=np.full((1048,1664,3),(35,28,21),np.uint8)
            views={}
            for j,(k,src) in enumerate(panels.items()):
                x,y=(j%2)*832,(j//2)*524
                if mode=='projection':
                    img=cv2.imread(str(src/f'frames_pc/{t:04d}.png'))
                else:
                    ok,img=clips[k].read()
                    assert ok
                views[k]=img
                grid[y+44:y+524,x:x+832]=img
                cv2.putText(grid,labels[j],(x+16,y+28),cv2.FONT_HERSHEY_DUPLEX,.70,
                            [(233,228,215),(244,193,123),(181,225,120),(108,178,252)][j],1,cv2.LINE_AA)
                cv2.putText(grid,f'{subtitle}    {t:03d}    {t/10:.1f} s',(x+528,y+28),0,.64,(229,218,207),1,cv2.LINE_AA)
            row=dict(frame=t,motion=int(new_motion[t].sum()),h_count=int(((h[t]>0)&(h[t]<255)).sum()),
                     u_count=int(((u[t]>0)&(u[t]<255)).sum()))
            for a,b in ['FM','MH','HU']:
                err=np.abs(views[a].astype('f')-views[b]).mean(2)
                row[a+b]=dict(full=float(err.mean()),observed=float(err[alpha[t]&~ego[t]].mean()),
                              foreground=float(err[new_motion[t]].mean()) if row['motion'] else None,
                              no_support=float(err[~alpha[t]].mean()))
            if mode=='projection' and row['motion']:
                # Outline motion at the current time in M only, without altering raw inputs.
                marked=grid[44:524,832:1664]
                contours,_=cv2.findContours(new_motion[t].astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(marked,contours,-1,(255,255,20),1)
            records.append(row)
            enc.stdin.write(grid.tobytes())
    assert enc.returncode==0
    for v in clips.values():
        assert not v.read()[0]
        v.release()
    summary={pair:{key:float(np.mean([r[pair][key] for r in records if r[pair][key] is not None]))
                   if any(r[pair][key] is not None for r in records) else None
                   for key in records[0][pair]} for pair in ('FM','MH','HU')}
    print(summary)
    with (root/(mode+'_review.json')).open('x') as f:
        json.dump(dict(summary=summary,sha256=verify(dest),scores=scores,frames=records),f,indent=2)


if __name__=='__main__':
    assert sys.argv[1] in ('projection','generated')
    render(Path('runs/av2_motion_locked'),sys.argv[1])
