"""Offline upper bound on recovery by local horizontal edge relocation."""
from pathlib import Path
import subprocess,json
import numpy as np
from PIL import Image
root=Path('runs/memorize03')
def scores(a,b,mask=None):
    g=np.diff(a,axis=1)
    y,x=np.where(abs(g[:,8:-8])>=40)
    x+=8
    if mask is not None:
        ok=mask[y,x]&mask[y,x+1]
        y,x=y[ok],x[ok]
    u=g[y,x]
    # No competing edge of comparable strength in the central neighborhood.
    keep=(abs(g[y[:,None],x[:,None]+np.array([-3,-2,-1,1,2,3])])<abs(u[:,None])*.5).all(1)
    y,x,u=y[keep],x[keep],u[keep]
    v=np.diff(b,axis=1)[y[:,None],x[:,None]+np.arange(-8,9)]*np.sign(u[:,None])
    return np.array([len(u),abs(u).sum()]+[np.minimum(v[:,8-k:9+k].max(1).clip(min=0),abs(u)).sum() for k in [0,2,4,8]],float)
def summarize(a):
    return [int(a[0])]+(a[2:]/a[1]).round(4).tolist()
def png(name):return np.array(Image.open(root/(name+'.png')),dtype=np.float32)[:,:,:3].mean(2)
gt=png('gt')
out={p:summarize(scores(gt,png(p))) for p in ('one/final','four/final','../memorize02/video/final','one/decoder','rgb/final')}
out['shift4']=summarize(scores(gt,np.roll(gt,4,1)))
out['blur5']=summarize(scores(gt,sum(np.roll(gt,i,1) for i in range(-2,3))/5))
for size in 'sm':
    cfg=json.loads(Path('runs',size+'23train','config.json').read_text())
    all_stats=[]
    for c in cfg['clips']:
        name=c['name']
        if name not in ('validation','valcurve','m5r02'):continue
        file=Path('runs',size+'23train','best',name+'.mp4')
        proc=subprocess.Popen(['ffmpeg','-v','error','-i',str(file),'-pix_fmt','gray','-f','rawvideo','-'],stdout=subprocess.PIPE)
        vals=[]
        for i in range(100):
            a,b=np.split(np.frombuffer(proc.stdout.read(720*2560),np.uint8).reshape(720,2560).astype(np.float32),2,axis=1)
            with np.load(Path(c['src'],f'{i:03}_seg.npz')) as z:
                s=z['semantic']
            vals.append(scores(a,b,(s==3)|(s==9)))
        assert proc.wait()==0
        all_stats.extend(vals)
        out[size+name]=summarize(np.sum(vals,0))
    out[size]=summarize(np.sum(all_stats,0))
print(out)
Path('runs/trace_review/peaks.json').write_text(json.dumps(out,indent=2))
