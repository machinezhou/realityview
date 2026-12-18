"""Lossless 64-frame outputs and viewing copies with labels outside image areas."""
from pathlib import Path
import subprocess,json
import numpy as np
from PIL import Image,ImageDraw
from continuity_metrics import sha,sequence,read

r=Path('runs/five_replay')
out=Path('runs/five_media')
out.mkdir(exist_ok=False)
meta=read(r/'result.json')
assert meta['status']=='PASS'
videos={}
def write(name,x,lossless):
    path=out/(name+'.mp4')
    codec=['-c:v','libx264rgb','-crf','0'] if lossless else ['-c:v','libx264','-crf','15','-pix_fmt','yuv420p']
    assert x.shape[0]==64 and x.dtype==np.uint8
    subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{x.shape[2]}x{x.shape[1]}',
                    '-r','10','-i','pipe:0',*codec,'-threads','4','-preset','veryfast','-movflags','+faststart',str(path)],
                   input=x.tobytes(),check=True)
    data=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    assert len(data)==x.nbytes and (not lossless or data==x.tobytes())
    videos[path.name]=dict(sha256=sha(path),lossless=lossless,frames=len(x),size=path.stat().st_size)
for n in meta['names']:
    folder=Path('data/carla/g3_scale')/n/'follow'
    gt=np.stack([np.array(Image.open(p)) for p in sorted(folder.glob('*.png'))])
    for seed in meta['seeds']:
        name=f'{seed}_{n}'
        paths=[Path('runs/temporal_replay')/f'A_{name}.npz',r/f'A_{name}.npz',r/f'B_{name}.npz']
        outputs=[sequence(np.load(p)['windows']) for p in paths]
        for tag,x in zip(('start','A','B'),outputs):
            write(f'{tag}_{name}',x,True)
        grid=np.zeros((64,560,768,3),dtype=np.uint8)
        for j,(tag,x) in enumerate(zip(('CARLA FOLLOW GT','START  9000','A  180 routes  18000','B  900 routes  18000'),[gt,*outputs])):
            y,l=280*(j//2),384*(j%2)
            title=Image.new('RGB',(384,24),(18,24,35))
            ImageDraw.Draw(title).text((6,5),tag+'    '+name,fill='white')
            grid[:,y:y+24,l:l+384]=np.array(title)
            grid[:,y+24:y+280,l:l+384]=x
        write('compare_'+name,grid,False)
assert len(videos)==240
Path('reports/g3_five/videos.json').write_text(json.dumps(videos,indent=2)+'\n')
