"""Read every frame of a split at the model boundary, excluding supervision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from diagnostics.input_parity import check,disk,model_input
from diagnostics.real24_camera import local,read,save,sha,ORDER
from scenery import BASE,NAMES


def channels(inputs,reset,mask,previous):
    row=check(inputs,reset,mask)
    _,z,n,c,k,m,a,_=inputs
    lamp,paint,coverage,bits=a.transpose(2,0,1)
    assert not np.any((k>=BASE)!=(c>=3))
    assert not np.any((c<=1)&(k!=0))
    assert not np.any((paint>0)&(c!=1))
    assert not np.any((coverage>0)!=((bits&4)!=0))
    assert not np.any((bits>7)|((bits&2>0)&(z<=0)))
    assert (m.view('u2')&0x7fff).max()<0x7c00
    nx,ny,nz=n.transpose(2,0,1)
    length2=nx.astype('f')**2+ny.astype('f')**2+nz.astype('f')**2
    assert np.max(abs(length2-(z>0)))<.0041
    edge=(k!=np.roll(k,1,0))|(k!=np.roll(k,1,1))
    h=(bits&2)>0
    row.update(present=[int(x>0) for x in row['sem']],edges=int(edge.sum()),
               static_edges=int((edge&(c>=3)).sum()),static=int((c>=3).sum()),
               history_static=int((h&(c>=3)).sum()),far=int((z>40).sum()),
               coverage=int((coverage!=0).sum()),paint=np.bincount(paint.ravel(),minlength=3).tolist(),
               regions=np.bincount(lamp.ravel(),minlength=7).tolist())
    assert len(row['paint'])==3 and len(row['regions'])==7
    # Recheck the recurrent sampling lattice. Rounding to stored half offsets can
    # move a projected point to the next pixel, so retain disagreement counts.
    y,x=np.where((h&(c>=3))[4::8,4::8])
    x,y=x*8+4,y*8+4
    row.update(sites=len(x),changed=0,disagree=0)
    if len(x):
        assert previous is not None
        j,i=np.floor(np.stack([x,y])+.5+m[y,x].T).astype(int)
        ok=(i>=0)&(i<c.shape[0])&(j>=0)&(j<c.shape[1])
        last_k,last_c=previous
        same=last_k[i[ok],j[ok]]==k[y[ok],x[ok]]
        row['disagree']=int(len(x)-same.sum())
        row['changed']=int((same&(last_c[i[ok],j[ok]]!=c[y[ok],x[ok]])).sum())
    return row


def total(rows):
    return {k:np.sum([r[k] for r in rows],axis=0).tolist() for k in rows[0]}


def sequence(clip):
    src=Path(clip['src'])
    mask=np.broadcast_to(disk(),(4,640,640))
    reset=[True]+[False]*(len(clip['times'])-1)
    if clip['split']=='real':
        seal=read(src/'sealed.json')
        assert seal['causal'] and seal['lights']=='unknown'
        assert [v[0] for v in seal['rig']]==list(ORDER)
        mask=np.load(src/'domain.npy')
        assert not np.any(mask&~disk())
        reset=seal['reset']
        assert reset[0]
        for path,digest in seal['files'].items():
            assert sha(src/path)==digest
    prev=None
    rows=[]
    for t,s in enumerate(clip['signals']):
        x=model_input(src,Path(clip['geometry']),t,s)
        try:
            rows.append(channels(x,reset[t],mask,prev))
        except AssertionError as error:
            raise ValueError((clip['name'],t)) from error
        prev=x[4],x[3]
    assert len(rows)==len(clip['times'])==len(reset)
    dt=np.diff(clip['times'])*1.e-6
    assert np.min(dt)>0
    return dict(name=clip['name'],split=clip['split'],frames=len(rows),resets=sum(reset),
                signals=np.sum(clip['signals'],axis=0).tolist(),domain=(mask.sum((1,2))/disk().sum()).tolist(),
                ms=np.percentile(dt,[0,50,100]).tolist(),sums=total(rows))


def audit(config,real,out):
    sources=[Path(__file__),Path('white/diagnostics/input_parity.py'),Path('white/fit_data.py'),
             Path('white/scenery.py'),Path('white/temporal.py')]
    jobs=[]
    if config:
        sources.append(config)
        sim=read(config)
        assert [v[0] for v in sim['rig']]==list(ORDER)
        for c in sim['clips']:
            jobs.append(dict(src=c['src'],name=c['name'],split=c['split'],signals=c['signals'],
                         geometry=str(Path(c['dst'])/'input'),times=[x[1] for x in c['times']]))
    for path in real:
        root=local(path)
        sources.append(root/'sealed.json')
        meta=read(root/'sealed.json')
        jobs.append(dict(src=root,name=str(root),split='real',times=meta['times'],
                         geometry=root,signals=[[0.]*6]*len(meta['times'])))
    assert jobs
    fixed={str(p):sha(p) for p in sources}
    with ProcessPoolExecutor(max_workers=min(5,len(jobs))) as pool:
        rows=list(pool.map(sequence,jobs))
    assert all(sha(Path(p))==v for p,v in fixed.items())
    result={}
    for split in ('train','validation'):
        group=[x for x in rows if x['split']==split]
        if group:
            result[split]=dict(frames=sum(x['frames'] for x in group),sums=total([x['sums'] for x in group]))
    result.update({r['name']:r for r in rows if r['split']=='real'})
    save(out/'detail.json',rows)
    save(out/'audit.json',dict(sources=fixed,classes=NAMES,detail=sha(out/'detail.json'),results=result))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--real',nargs='+',default=[])
    args=parser.parse_args()
    audit(args.config,args.real,local(args.out))
