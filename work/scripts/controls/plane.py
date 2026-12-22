"""Check why the pure source plane switch loses prior sidewalk/road/marking successes."""
from frozen import *
from night_media import require,rebuild
import os,csv
for file in ('plane.py','plane.sh'):
    pin(Path(__file__).parent/file)
base=RUN/os.environ['EXP']/ROUTE
vec=np.load(PREV/'audit/tables.npz')['vec']
raw=np.stack([rgb(t).reshape(-1,3) for t in range(N)])
tags=np.stack([audit(t,'tag')[0].ravel() for t in range(N)])
rows=[]
for arm in ['sidewalk','flat']:
    source=base/arm/'data'
    lat=meta(pin(source/'lateral/frozen.json'))
    trace=meta(pin(base/('score_'+arm)/'trace.json'))
    assert trace['status']=='PASS' and require(source)==trace['source']
    for t in range(N):
        _,gt,who,label,ego=truth(t)
        a,_=states(t)
        p=file_at(source/'lateral',t)
        with np.load(pin(p,lat['frames'][t])) as delta:
            _,(_,z,key,age)=rebuild(source,t,RIG_DATA,VIEW,vec,raw,delta)
        p=file_at(base/('score_'+arm),t)
        with np.load(pin(p,trace['outputs'][p.name])) as q:
            b=q['state']
        valid=(gt>.25)&(gt<=120)&~ego
        actual=tags[t-age.astype('i4'),key]
        tol=np.maximum(.2,.02*gt)
        # Disjoint loss categories, identity/colour are evaluated separately.
        flags={'hole':key<0,'direction':(key>=0)&(z<=0),
               'category':(key>=0)&(z>0)&(actual!=label),
               'near':(key>=0)&(z>0)&(actual==label)&(gt-z>tol),
               'far':(key>=0)&(z>0)&(actual==label)&(z-gt>tol)}
        assert np.array_equal(np.logical_or.reduce(list(flags.values()))&valid,(b!=3)&valid)
        for g,k in [('sidewalk',2),('road',1),('markings',24)]:
            m=valid&(label==k)
            lost=m&(a==3)&(b!=3)
            loss=int(lost.sum())
            counts={name:int(np.count_nonzero(mask&lost)) for name,mask in flags.items()}
            assert sum(counts.values())==loss
            rows.append(dict(t=t,arm=arm,group=g,loss=loss,**counts))
csv_out('rows.csv',rows)
finish(outputs={'rows.csv':digest(OUT/'rows.csv')})
