"""Evaluate identical-time control panels and the temporal-only change in generated structure."""
import json
from pathlib import Path
import sys
import subprocess

import cv2
import numpy as np
from av2_control import sha
from dr_consistency import analyze
from motion_review import verify
from motion_project import BASE

def run(root):
    control=Path('runs/av2_motion_locked')
    panels=[('F','1 time',BASE/'E',BASE/'F'),('T','4 times',root/'E',root/'T'),
            ('H','1 time + filtered history',control/'H',control/'out_H'),
            ('R','4 times + filtered history',root/'history/H',root/'R')]
    inputs={}
    videos=[]
    tracks={}
    for label,_,source,path in panels:
        video,=path.glob('*/generated.mp4')
        info=json.loads((path/'measurements.json').read_text())
        if label=='F':
            shared=info
        for k in ('result','seed','source','weights','prompt_sha256'):
            assert info[k]==shared[k]
        assert sha(video)==json.loads((path/'video.json').read_text())['generated.mp4']['sha256']
        assert sha(source/'camera_pose.npz')==sha(BASE/'E/camera_pose.npz')
        videos.append(cv2.VideoCapture(str(video)))
        inputs[label]=str(video)
        tracks[label]=analyze(source,video)['summary']
    dest=root/'time_comparison.mp4'
    cmd=['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-s','1664x1048','-r','10','-pix_fmt','bgr24',
         '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','14','-threads','5','-movflags','+faststart',str(dest)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for t in range(101):
            panel=np.full((1048,1664,3),(34,25,18),np.uint8)
            for j,((label,title,_,_),video) in enumerate(zip(panels,videos)):
                ok,img=video.read()
                assert ok
                x,y=(j%2)*832,(j//2)*524
                panel[y+44:y+524,x:x+832]=img
                cv2.putText(panel,f'{label}    Pi3X    /    {title}',(x+15,y+30),cv2.FONT_HERSHEY_DUPLEX,
                            .70,[(239,219,189),(180,234,110)][j%2],1,cv2.LINE_AA)
                cv2.putText(panel,f'{t:03d}     {t/10:.1f} s',(x+663,y+28),0,.64,(233,221,215),1,cv2.LINE_AA)
            enc.stdin.write(panel.tobytes())
    assert enc.returncode==0
    for cap in videos:
        assert not cap.read()[0]
        cap.release()
    with (root/'time_comparison.json').open('x') as f:
        json.dump(dict(summary=tracks,sha256=verify(dest),inputs=inputs),f,indent=2)

if __name__=='__main__':
    run(Path(sys.argv[1]))
