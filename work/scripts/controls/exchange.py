"""Second scoring protocol for the same frozen output, no search and no model calls."""
from frozen import *
from night_media import require,rebuild
import csv,os
here=Path(__file__).parent
for x in ('exchange.py','exchange.sh'):
    pin(here/x)
d=RUN/os.environ['EXP']/ROUTE
lookup=np.broadcast_to(np.arange(65536,dtype='i4'),(32,65536)).copy()
if not TURN:
    lookup.fill(-1)
    path=PRIOR/'review/visibility_8m'
    for row in meta(old(path/'registration.json'))['mapping']+meta(old(path/'matches.json'))['extra']:
        tag,who,source=row['tag'],row['replay'],row['source']
        assert lookup[tag,who] in (-1,source)
        lookup[tag,who]=source
vec=np.load(PREV/'audit/tables.npz')['vec']
allraw=np.stack([rgb(t).reshape(-1,3) for t in range(N)])
objects=np.stack([audit(t,'obj')[0].ravel() for t in range(N)])
categories=['environment','vegetation','buildings','bridge','sidewalk','traffic','road','markings']
groups=[(),(9,),(3,),(26,),(2,),(14,15),(1,),(24,)]
catmap=np.full(256,8,'B')
for i,group in enumerate(groups):
    if group:
        catmap[list(group)]=i
sources={}
replay={}
lat={}
for arm in ['A_verify','A_hold','long','long_hold']:
    src=PAIR if arm.startswith('A_') else d/'long/data'
    sources[arm]=src
    replay[arm]=meta(pin(d/('score_'+arm)/'trace.json'))
    lat[arm]=meta(pin(d/arm/'data/lateral/frozen.json'))
    assert require(src)==replay[arm]['source']
rows=[]
for t in range(N):
    im,z,who,label,ego=truth(t)
    zone=(z>.25)&(z<=120)&~ego
    expected=lookup[label[zone],who[zone]]
    cat=catmap[label[zone]]
    info={}
    for arm,src in sources.items():
        f=file_at(d/arm/'data/lateral',t)
        with np.load(pin(f,lat[arm]['frames'][t])) as delta:
            _,(color,depth,k,age)=rebuild(src,t,RIG_DATA,VIEW,vec,allraw,delta)
        path=file_at(d/('score_'+arm),t)
        with np.load(pin(path,replay[arm]['outputs'][path.name])) as q:
            state=q['state'][zone]
        assert np.array_equal(k[zone]>=0,state!=0)
        ok=state==3
        err=cv.absdiff(color,im).sum(-1)[zone].astype('i4')
        obj=objects[t-age[zone].astype('i'),k[zone]]
        same=ok&(expected==obj)
        strict=same&(err<=45)
        info[arm]=ok,same,strict,age[zone],depth[zone],err,k[zone]
    for base,arm in [('A_verify','A_hold'),('long','long_hold'),('A_verify','long_hold')]:
        before,org,old,dt,d0,e0,key=info[base]
        ok,same,exact,age,depth,err,k=info[arm]
        color_loss=old&same&~exact
        older=age>dt
        current=(dt==0)&(age>0)
        both=org&same
        changed=both&((key!=k)|(dt!=age))
        flags=dict(n=cat>=0,native=ok,correct_id=same,strict=exact,id_gain=same&~org,id_loss=org&~same,
            strict_gain=exact&~old,strict_loss=old&~exact,loss_color_only=color_loss,loss_older=color_loss&older,
            loss_current_history=color_loss&current,loss_nearer=color_loss&(depth<d0),
            loss_current_history_nearer=color_loss&current&(depth<d0),changed=changed,
            old_color=e0*changed,new_color=err*changed,changed_older=changed&older,
            changed_closer=changed&(depth<d0),gain_history=(~before)&ok&(age>0))
        fields={}
        for field,flag in flags.items():
            counts=np.bincount(cat,weights=flag,minlength=9).astype('i8')
            counts[0]=counts.sum()
            fields[field]=counts
        for i,g in enumerate(categories):
            rows.append(dict(t=t,base=base,arm=arm,group=g,**{a:int(q[i]) for a,q in fields.items()}))
csv_out('rows.csv',rows)
finish(outputs={'rows.csv':digest(OUT/'rows.csv')})
