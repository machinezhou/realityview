"""Compare the actual model input contracts without opening target files or model outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from diagnostics.real24_camera import local,read,save,sha,ORDER
from fit_data import model_input


def disk():
    y,x=np.mgrid[:640,:640]+.5-320
    return (x*x+y*y)<=320**2


def check(inputs,reset,domain):
    fish,z,n,c,k,m,a,signals=inputs
    schema=[((4,640,640,3),'u1'),((720,1280),'f4'),((720,1280,3),'f2'),
            ((720,1280),'u1'),((720,1280),'i4'),((720,1280,2),'f2'),
            ((720,1280,4),'u1'),((6,),'f4')]
    for arr,(shape,dtype) in zip(inputs,schema,strict=True):
        assert arr.shape==shape and arr.dtype==np.dtype(dtype)
    assert np.isfinite(z).all() and z.min()>=0. and c.max()<=11
    assert np.array_equal(z>0,c>0)
    assert np.array_equal(z>0,(a[:,:,3]&1)>0)
    hist=(a[:,:,3]&2)>0
    assert not (reset and hist.any())
    assert not np.any((~hist)&((m[:,:,0]!=0)|(m[:,:,1]!=0)))
    assert not ((k==1)&(c!=2)).any()
    assert not ((c==2)&(k==0)).any()
    assert not ((a[:,:,0]>0)&(c!=2)).any()
    assert np.isin(signals,[0,1]).all()
    assert (signals[:3]<=signals[3:]).all()
    other=(c==2)&(k>1)
    lit=other&(a[:,:,0]>0)
    # Outside-lens pixels use the same zero sentinel. Within-lens black is permitted.
    off=fish.reshape(4,640,640,3).view('V3').reshape(4,640,640)
    assert not np.any((off!=np.void(bytes(3)))&~domain)
    return dict(pixels=z.size,sem=np.bincount(c.ravel(),minlength=12).tolist(),
                history=int(hist.sum()),other=int(other.sum()),marked=int((a[:,:,1]!=0).sum()),
                lamp=int(lit.sum()),cars=int(other.any()),zone=int(lit.any()))


def audit(args):
    dst=local(args.out)
    config=Path(args.config)
    sim=read(config)
    assert [x[0] for x in sim['rig']]==list(ORDER)
    disc=disk()
    ideal=np.broadcast_to(disc,(4,640,640))
    def evaluate(spec):
        image,root,t,signal,reset,mask=spec
        return check(model_input(image,root,t,signal),reset,mask)
    def run(specs,signals,times,mask):
        with ThreadPoolExecutor(2) as pool:
            rows=list(pool.map(evaluate,specs))
        sums={k:np.sum([r[k] for r in rows],axis=0).tolist() for k in rows[0]}
        return dict(frames=len(rows),sums=sums,domain=(mask.sum((1,2))/disc.sum()).tolist(),
                    valid=np.mean(np.array(signals)[:,3:],axis=0).tolist(),
                    intervals_ms=np.percentile(np.diff(times,axis=1)*1e-6,[0,50,100]).tolist())
    results={}
    for path in args.real:
        root=local(path)
        meta=read(root/'sealed.json')
        assert [x[0] for x in meta['rig']]==list(ORDER)
        assert meta['lights']=='unknown' and meta['causal']
        assert sha(root/'domain.npy')==meta['files']['domain.npy']
        mask=np.load(root/'domain.npy')
        assert not np.any(mask&~ideal)
        signals=[[0.]*6]*len(meta['times'])
        specs=[(root,root,t,signal,meta['reset'][t],mask) for t,signal in enumerate(signals)]
        value=run(specs,signals,[meta['times']],mask)
        value.update(manifest=sha(root/'sealed.json'),resets=int(sum(meta['reset'])))
        results[str(root)]=value
        print(root.parent.name,root.name,value,flush=True)
    for split in ('validation','train'):
        clips=[c for c in sim['clips'] if c['split']==split]
        specs=[]
        frames=range(100) if split=='validation' else (0,49,99)
        signals=[]
        times=[]
        for clip in clips:
            signals.extend(clip['signals'])
            times.append([x[1] for x in clip['times']])
            specs.extend((Path(clip['src']),Path(clip['dst'])/'input',t,clip['signals'][t],t==0,ideal)
                         for t in frames)
        results[split]=run(specs,signals,times,ideal)
        print(split,results[split],flush=True)
    save(dst/'audit.json',dict(source=sha(Path(__file__)),config=sha(config),results=results,
        note='Train geometry samples 0,49,99 per clip. All validation and real frames. Full signals and clocks.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('out')
    parser.add_argument('real',nargs='+')
    audit(parser.parse_args())
