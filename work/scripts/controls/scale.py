"""Posterior-only lower bound on AbsRel for perfect scalar calibration of fixed source returns."""
from frozen import *
from pathlib import Path
import csv
for file in ('scale.py','scale.sh'):
    pin(Path(__file__).parent/file)
with np.load(PREV/'audit/tables.npz') as tables:
    w=tables['wide']
    upper=(tables['index']<0)&(w>=0)&((w//(504*294))%2==0)&(tables['vec'][...,2]>0)
rows=[]
def describe(t,group,p,g,mask):
    # min sum |s * p/g - 1| at weighted median of g/p with weights p/g.
    x=p[mask].astype('d')/g[mask]
    assert np.all(np.isfinite(x)&(x>0))
    ordered=np.sort(x)
    if len(x):
        c=np.cumsum(ordered)
        factor=1/ordered[np.searchsorted(c,c[-1]/2)]
    else:
        factor=1.
    raw=np.abs(x-1)
    best=np.abs(x*factor-1)
    assert best.sum()<=raw.sum()+1e-7
    rows.append(dict(t=t,group=group,n=len(x),near=int((x<.95).sum()),far=int((x>1.05).sum()),
                     over20=int((raw>.2).sum()),abs_sum=raw.sum(),oracle_sum=best.sum(),scale=factor))
for t in range(N):
    tag,j,src=audit(t,'tag','before','src')
    g=dist(PRIOR,t)
    p=dist(PAIR,t)
    v=(g>.25)&(g<=120)
    take=v&(src==1)
    describe(t,'main',j,g,take)
    for group,k in [('vegetation',9),('bridge',26),('buildings',3),('sidewalk',2),('road',1)]:
        describe(t,'main_'+group,j,g,take&(tag==k))
    select=upper&v&(p>0)
    assert (src[select]==3).all()
    describe(t,'upper',p,g,select)
    describe(t,'upper_vegetation',p,g,select&(tag==9))
csv_out('scale.csv',rows)
finish(outputs={'scale.csv':digest(OUT/'scale.csv')})
