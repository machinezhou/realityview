"""Second scoring protocol for the same frozen output, no search and no model calls."""
from frozen import *
from night_media import require,rebuild
import csv,os
here=Path(__file__).parent
for x in ('identity.py','identity.sh'):
    pin(here/x)
d=RUN/os.environ['EXP']/ROUTE
modes=['A_verify']+sys.argv[2:]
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
for arm in modes:
    root=d/arm/'data'
    src=PAIR if arm.startswith('A_') else root
    sources[arm]=src
    replay[arm]=meta(pin(d/('score_'+arm)/'trace.json'))
    lat[arm]=meta(pin(root/'lateral/frozen.json'))
    assert require(src)==replay[arm]['source']
rows=[]
for t in range(N):
    im,z,who,label,ego=truth(t)
    zone=(z>.25)&(z<=120)&~ego
    expected=lookup[label[zone],who[zone]]
    cat=catmap[label[zone]]
    for arm in modes:
        f=file_at(d/arm/'data/lateral',t)
        with np.load(pin(f,lat[arm]['frames'][t])) as delta:
            _,(color,depth,k,age)=rebuild(sources[arm],t,RIG_DATA,VIEW,vec,allraw,delta)
        path=file_at(d/('score_'+arm),t)
        with np.load(pin(path,replay[arm]['outputs'][path.name])) as q:
            state=q['state'][zone]
        has=k[zone]>=0
        assert np.array_equal(has,state!=0)
        ok=state==3
        err=cv.absdiff(color,im).sum(-1)[zone].astype('i4')
        obj=objects[t-age[zone].astype('i'),k[zone]]
        same=ok&(expected==obj)
        exact=same&(err<=45)
        if arm=='A_verify':
            before,had,old_err,org,strict=ok,has,err,same,exact
        common=has&had
        success=before&ok
        flags=dict(n=np.ones(len(cat),'B'),registered=expected>=0,native=ok,correct_id=same,
            id_gain=same&~org,id_loss=org&~same,strict=exact,strict_gain=exact&~strict,strict_loss=strict&~exact,
            common=common,old_color=old_err*common,new_color=err*common,both_pass=success,old_pass_color=old_err*success,
            new_pass_color=err*success,id_unknown=ok&(expected<0),id_mismatch=ok&~same&(expected>=0),
            history_gain=(~before)&ok&(age[zone]>0),history_id_gain=(~org)&same&(age[zone]>0))
        fields={}
        for field,flag in flags.items():
            counts=np.bincount(cat,weights=flag,minlength=9).astype('i8')
            counts[0]=counts.sum()
            fields[field]=counts
        for i,g in enumerate(categories):
            rows.append(dict(t=t,arm=arm,group=g,**{a:int(q[i]) for a,q in fields.items()}))
csv_out('rows.csv',rows)
finish(outputs={'rows.csv':digest(OUT/'rows.csv')},arms=modes)
