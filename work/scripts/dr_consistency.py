"""Descriptive changes on projected support only. No Follow GT is available."""
from pathlib import Path
import json,sys
import cv2
import numpy as np
cv2.setNumThreads(2)
def analyze(src, gen):
    masks=np.load(src/'masks.npz')
    shape=tuple(masks['shape'])
    alpha=np.unpackbits(masks['alpha'],count=int(np.prod(shape))).reshape(shape)
    source=np.unpackbits(masks['dynamic'],count=int(np.prod(shape))).reshape(shape)
    capture=cv2.VideoCapture(str(gen))
    records=[]
    kernel=np.ones((5,5),np.uint8)
    for i in range(len(alpha)):
        ok,g=capture.read()
        assert ok
        p=cv2.imread(str(src/'frames_pc'/f'{i:04d}.png'))
        assert g.shape==p.shape
        good=cv2.erode(alpha[i]*(1-source[i]),kernel)>0
        err=g.astype(np.int16)-p
        row=dict(frame=i,coverage=float(good.mean()),mae=float(abs(err[good]).mean()))
        if i:
            keep=good&previous
            row.update(cut=bool(i>=17 and (i-17)%20==0),
                       temporal_diff=float(abs(err[keep]-prev[keep]).mean()),
                       common_pixels=int(keep.sum()),
                       projected_change=float(abs(p[keep].astype(np.int16)-lastp[keep]).mean()),
                       generated_change=float(abs(g[keep].astype(np.int16)-lastg[keep]).mean()))
        records.append(row)
        previous,prev,lastp,lastg=good,err,p,g
    assert not capture.read()[0]
    capture.release()
    summary=dict(frames=len(records),mae=np.mean([r['mae'] for r in records]),
                 support=np.mean([r['coverage'] for r in records]))
    for mode,key in [(True,'cuts'),(False,'interior')]:
        selected=[r for r in records[1:] if r['cut']==mode]
        if selected:
            summary[key]={k:np.mean([v[k] for v in selected]) for k in ['projected_change','generated_change','temporal_diff']}
    return dict(summary=summary,rows=records)

if __name__=='__main__':
    src,gen,out=map(Path,sys.argv[1:])
    r=analyze(src,gen)
    with out.open('x') as f:
        json.dump(r,f,indent=2)
    print(r['summary'])
