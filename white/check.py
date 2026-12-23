"""Independent review diagnostics for a straight segment with one red lead vehicle."""
import sys,json
from pathlib import Path
import numpy as np
from geometry import F,W,H
from pair import load,save,project

def summary(v):
    x=np.abs(np.asarray(v))
    return dict(n=len(v),median=float(np.median(x)),p95=float(np.percentile(x,95)),maximum=float(x.max()))

def check(dst):
    manifest=load(dst/'manifest.json')
    src=Path(manifest['source'])
    rig=load(src.parent/'rig.json')
    stats={k:[] for k in ('yellow_px','red_target_px','red_front_px','ground_m','backward_px')}
    rows=[]
    for t in range(100):
        stem=f'{t:03d}'
        frame=load(src/(stem+'.json'))
        gt=np.load(src/(stem+'_gt.npy')).astype('i2')
        front=np.load(src/(stem+'_fish.npy'))[0].astype('i2')
        sr=load(dst/'input'/(stem+'.json'))
        assert [a['track'] for a in sr['actors']]==frame['ids']
        with np.load(dst/'input'/(stem+'.npz')) as g:
            z,k,m,a=[g[s] for s in ('z','instance','backward','attributes')]
        # Compare center of yellow paint to a projected marking corridor by image row.
        r,g,b=gt.transpose(2,0,1)
        yellow=(r>110)&(g>95)&(b<.65*g)&(r>b*1.35)
        delta=[]
        for y in range(H//2,H,4):
            line=np.flatnonzero(a[y,:,1])
            if len(line)==0: continue
            x=line.mean()
            observed=np.flatnonzero(yellow[y])
            near=observed[abs(observed-x)<25]
            if len(near)>=2: delta.append(float(np.median(near)-x))
        stats['yellow_px'].extend(delta)
        def red_error(rgb,u,v,radius):
            r,g,b=rgb.transpose(2,0,1)
            y,x=np.where((r>48)&(r>1.6*g)&(r>1.45*b))
            xs=x[(abs(x+.5-u)<radius)&(abs(y+.5-v)<radius)]
            if len(xs)<8: return None
            return float(np.mean(np.percentile(xs,[5,95]))+.5-u)
        y,x=np.where(k==2)
        target=red_error(gt,x.mean()+.5,y.mean()+.5,30)
        rear=np.asarray(sr['actors'][1]['bottom'])+np.array(sr['actors'][1]['rotation'])@[-rig['size'][0]/2,0,.65]
        u,v,_=project(rear[None],rig)[0][0]
        fish=red_error(front,u,v,36)
        for val,key in [(target,'red_target_px'),(fish,'red_front_px')]:
            if val is not None:stats[key].append(val)
        stats['ground_m'].append(frame['poses'][0][2][3]+rig['base'][2])
        # Static road reprojection using independent camera extrinsics.
        if t:
            y,x=np.where((k==0)&((a[:,:,3]&2)!=0))
            x,y=x[::101],y[::101]
            d=z[y,x]
            q=np.array([d,d*(x+.5-W/2)/F,-d*(y+.5-H/2)/F,np.ones(len(x))])
            prev=np.linalg.inv(old)@cam(frame,rig)@q
            uv=np.array([prev[1],-prev[2]])*F/prev[0]
            err=np.linalg.norm(uv.T+[W/2,H/2]-np.column_stack((x+.5,y+.5))-m[y,x],axis=1)
            stats['backward_px'].append(float(np.max(err)))
        old=cam(frame,rig)
        rows.append(dict(t=t,yellow_samples=len(delta),lead=target,front=fish))
    save(dst/'diagnostics.json',rows)
    print(dst,{k:summary(v) for k,v in stats.items() if v})

def cam(frame,rig):
    return np.array(frame['poses'][0])@rig['sensors']['target'][0]

if __name__=='__main__':
    check(Path(sys.argv[1]))
