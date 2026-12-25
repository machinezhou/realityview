"""Label paired simulation clips without changing timing."""
import subprocess as sp
from pathlib import Path
import sys

root=Path('runs/trace_review')
cases={
 'layers':(320,180,['第三人称真值','真值深度回投','模型取样位置的原图','生成结果']),
 'tail':(480,320,['第三人称真值','正常输出','仅模糊细节支路','细节残差放大 1.5 倍']),
 'shift':(480,320,['正常输出','撤回细节偏移','仅保留主相机','高频绕过门控']),
 'inputs':(640,360,['第三人称真值','正常输出','四路模糊','前视置灰','交换相机','全部置灰'])}
for key in sys.argv[1:]:
    w,h,labels=cases[key]
    path=Path('runs/trace_'+key+('02' if key=='layers' else '01'))
    for scene in (['valcurve','city'] if key!='inputs' else ['valcurve']):
        args=['ffmpeg','-loglevel','error','-y']
        filt=[]
        for i,m in enumerate('sm'):
            args+=['-i',str(path/f'{m}_{scene}.mp4')]
            pad=36 if key=='inputs' else 40
            f=f'[{i}:v]pad=iw:ih+{pad}:0:{pad}:color=0x102338'
            for j,t in enumerate(labels):
                row=j//3 if key=='inputs' else 0
                if key=='inputs':j=j%3
                t=m.upper()+'   '+t
                f+=f",drawtext=fontfile=/usr/share/fonts/truetype/arphic/uming.ttc:text='{t}':fontsize=22:fontcolor=white:x={j*w}+( {w}-tw)/2:y={7+row*h}:box=1:boxcolor=0x102338:boxborderw=5"
            if key=='inputs':f+=',scale=1440:568'
            filt.append(f+f'[v{i}]')
        filt.append('[v0][v1]vstack')
        dest=root/f'{key}_{scene}.mp4'
        sp.run(args+['-filter_complex',';'.join(filt),'-c:v','libx264','-threads','4','-crf','14','-preset','veryfast','-movflags','+faststart',str(dest)],check=True)
        print(dest,flush=True)
