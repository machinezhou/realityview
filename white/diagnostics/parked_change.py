"""Measure response to the parked-car proxy control on the original unencoded frames."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from diagnostics.real24_camera import local,read,save,sha
from scenery import PALETTE


def compare(base,test,original,control,out,frames):
    cv2.setNumThreads(1)
    meta=read(test/'control.json')
    assert meta['input']==sha(test/'sealed.json') and meta['base']==sha(base/'sealed.json')
    src=read(original/'config.json')
    dst=read(control/'config.json')
    assert src.pop('input_sha')==meta['base'] and dst.pop('input_sha')==meta['input']
    assert src==dst and src['updates']==0
    values=[]
    for folder in (original,control):
        assert sha(folder/'full.npy')==read(folder/'result.json')['full_sha']
        values.append(np.load(folder/'full.npy',mmap_mode='r'))
    rows=[]
    for row in meta['rows']:
        t=row['t']
        x,y=(v[t] for v in values)
        delta=np.abs(x.astype('i2')-y).astype('i4')
        masks=[]
        panels=[]
        for root,v in zip((base,test),(x,y)):
            name=f'{t:03}.npz'
            with np.load(root/name) as g:
                masks.append((g['instance']>1)&(g['semantic']==2))
                if t in frames:
                    sr=PALETTE[g['semantic']].copy()
                    sr[g['attributes'][:,:,1]>0]=255
                    panels.append((sr,v))
        union=masks[0]|masks[1]
        common=masks[0]&masks[1]
        assert union.sum()==row['original']+row['proxy']-row['common'] and common.sum()==row['common']
        rows.append(dict(t=t,union=int(union.sum()),changes=int(delta[union].sum()),
                         common=int(common.sum()),shared=int(delta[common].sum()),
                         other=int(delta[~union].sum())))
        if t in frames:
            image=np.vstack([np.hstack(p) for p in panels])
            assert cv2.imwrite(str(out/f'{t:03}.png'),image[:,:,::-1])
            if union.any():
                i,j=np.where(union)
                a,b=max(0,i.min()-60),min(720,i.max()+61)
                l,r=max(0,j.min()-60),min(1280,j.max()+61)
                close=np.vstack([np.hstack([u[a:b,l:r] for u in p]) for p in panels])
                assert cv2.imwrite(str(out/f'{t:03}_detail.png'),close[:,:,::-1])
    counts={k:sum(r[k] for r in rows) for k in rows[0] if k!='t'}
    summary={k:counts[k]/(3*n) if n else None for k,n in [('changes',counts['union']),
        ('shared',counts['common']),('other',720*1280*len(rows)-counts['union'])]}
    print(summary)
    save(out/'response.json',dict(code=sha(Path(__file__)),control=sha(test/'control.json'),
        original=sha(original/'result.json'),variant=sha(control/'result.json'),rows=rows,summary=summary,
        note='Change in raw predictions, not reconstruction error. No target used.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('base','test','original','control','out'):
        parser.add_argument(key)
    parser.add_argument('--frames',nargs='+',type=int,required=True)
    args=parser.parse_args()
    compare(local(args.base),local(args.test),local(args.original),local(args.control),local(args.out),args.frames)
