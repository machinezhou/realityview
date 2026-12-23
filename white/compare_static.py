"""Check camera pairing and geometry changes with static SR on the original sequences."""
import sys,subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scenery import PALETTE, NAMES, BASE
from pair import load,save,sha
from check import cam
from geometry import W,H,F

def compare(old,d,video):
    manifest=load(d/'manifest.json')
    src=Path(manifest['source'])
    assert load(old/'review.json')==load(d/'review.json')
    assert load(old/'optical_hashes.json')==load(d/'optical_hashes.json')
    rig=load(src.parent/'rig.json')
    last=None
    error=[]
    classes=np.zeros(len(NAMES),int)
    seen=set()
    blocked=[]
    if video:
        pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
            '-s','1920x720','-r','10','-i','-','-c:v','libx264','-threads','4','-crf','14','-preset','veryfast',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(d/'static.mp4')],stdin=subprocess.PIPE)
    try:
        for t,row in enumerate(manifest['frames']):
            name=f'{t:03}'
            p=d/'input'/(name+'.npz')
            with np.load(p) as g:
                c,k,z,a,m=[g[x] for x in ('semantic','instance','z','attributes','backward')]
            with np.load(old/'input'/p.name) as prev:
                oc=prev['semantic']
                oldid=prev['instance']
                oldz=prev['z']
            static=c>=3
            assert np.array_equal(k[~static],oldid[~static])
            assert not np.any(static & (oldz>0) & (z>oldz+.001))
            lost=int(np.count_nonzero((oc==2)&static))
            if lost:blocked.append([t,lost])
            classes+=np.bincount(c.ravel(),minlength=len(NAMES))
            assert np.array_equal(np.asarray(row['static_pixels']),np.bincount(c.ravel(),minlength=len(NAMES))[3:])
            seen.update(np.unique(k[static]).tolist())
            view=cam(load(src/(name+'.json')),rig)
            if last is not None:
                y,x=np.where(static & ((a[:,:,3]&2)>0))
                x,y=x[::211],y[::211]
                depth=z[y,x]
                points=np.array([depth,depth*(x+.5-W/2)/F,-depth*(y+.5-H/2)/F,np.ones(len(x))])
                prior=np.linalg.inv(last)@view@points
                xy=np.array([prior[1],-prior[2]]).T*F/prior[0,:,None]+[W/2,H/2]
                e=np.linalg.norm(xy-np.column_stack((x+.5,y+.5))-m[y,x],axis=1)
                error.extend(e.tolist())
            last=view
            if video:
                rgb=np.load(src/(name+'_gt.npy'))
                image=Image.new('RGB',(1920,720))
                image.paste(Image.fromarray(rgb))
                for i,mat in enumerate((oc,c)):
                    debug=PALETTE[mat]
                    debug[mat==2]=[255,134,75]
                    image.paste(Image.fromarray(debug).resize((640,360)),(1280,360*i))
                pen=ImageDraw.Draw(image)
                for i,title in enumerate(('BEFORE','STATIC SR')):
                    pen.rectangle((1280,360*i,1412,360*i+24),fill='#101828')
                    pen.text((1290,360*i+5),f'{title}   {t:03}',fill='white')
                pipe.stdin.write(image.tobytes())
                if t==24:image.save(d/'static.png')
    finally:
        if video:
            pipe.stdin.close()
            assert pipe.wait()==0
    return dict(map_hash=manifest['static'],frames=len(manifest['frames']),visible_instances=len(seen),
                pixels=dict(zip(NAMES,classes.tolist())),vehicle_occlusion=blocked,
                reprojection_samples=len(error),p95_px=float(np.percentile(error,95)),
                maximum_px=float(np.max(error)))

if __name__=='__main__':
    base,prior,report=map(Path,sys.argv[1:])
    result={}
    for d in [base,*sorted(base.parent.glob(base.name+'_*'))]:
        event=load(d/'audit.json')['sequence']
        result[event]=compare(prior.parent/d.name.replace(base.name,prior.name,1),d,
                              event in ('straight','turn','occlusion'))
    assert len(result)==10 and len({x['map_hash'] for x in result.values()})==1
    save(report,result)
