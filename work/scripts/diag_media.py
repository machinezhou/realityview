"""All original clips and matched six-panel comparisons, no blending or temporal edits."""
from diag_common import O,Path,np,names,seeds,masks,points,sources,windows
from continuity_metrics import sequence,sha,read
from PIL import Image,ImageDraw
import json,subprocess

dest=Path('runs/diag_media')
dest.mkdir(exist_ok=False)
videos={}
old=read('reports/g3_five/videos.json')

def export(path,x,raw):
    codec=['-c:v','libx264rgb','-crf','0'] if raw else ['-c:v','libx264','-crf','15','-pix_fmt','yuv420p']
    assert x.shape[0]==64 and x.dtype==np.uint8
    subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{x.shape[2]}x{x.shape[1]}',
                    '-r','10','-i','pipe:0',*codec,'-threads','4','-preset','veryfast','-movflags','+faststart',str(path)],
                   input=x.tobytes(),check=True)

def check(path,x,raw):
    data=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    assert len(data)==x.nbytes and (not raw or data==x.tobytes())
    videos[str(path)]=dict(hash=sha(path),lossless=raw,frames=64,size=path.stat().st_size)

def compare(kind,order,images,name):
    labels=dict(gt='Follow GT',full='9000  Six',A13='A 13500',B13='B 13500',A18='A 18000',B18='B 18000',
                front='Front only',noLeft='Left pair off',noRight='Right pair off',noRear='Rear off')
    grid=np.empty((64,560,1152,3),np.uint8)
    for j,k in enumerate(order):
        y,l=280*(j//3),384*(j%3)
        title=Image.new('RGB',(384,24),(18,24,35))
        ImageDraw.Draw(title).text((6,5),labels[k]+'    '+name,fill='white')
        grid[:,y:y+24,l:l+384]=np.array(title)
        grid[:,y+24:y+280,l:l+384]=images[k]
    path=dest/f'{kind}_{name}.mp4'
    export(path,grid,False)
    check(path,grid,False)

for n in names:
    gt=np.stack([np.array(Image.open(p)) for p in sorted((Path('data/carla/g3_scale')/n/'follow').glob('*.png'))])
    for s in seeds:
        name=f'{s}_{n}'
        images={'gt':gt}
        for k in sources:
            x=sequence(windows(k,n,s))
            images[k]=x
            if k in ('full','A18','B18'):
                tag='start' if k=='full' else k[0]
                path=Path('runs/five_media')/f'{tag}_{name}.mp4'
                assert sha(path)==old[path.name]['sha256']
            else:
                path=dest/f'{k}_{name}.mp4'
                export(path,x,True)
            check(path,x,True)
        compare('steps',['gt','A13','A18','full','B13','B18'],images,name)
        compare('views',['gt',*masks],images,name)
assert len(videos)==660
(O/'videos.json').write_text(json.dumps(videos,indent=2)+'\n')
print('Videos verified',len(videos))
