"""Paired target transitions after freeze; no new inference or sampling."""
import os,csv
from pathlib import Path
from collections import Counter,defaultdict
from common import *
from night_data import target,TURN
r='turn' if TURN else 'straight'
root=ROOT/'runs'/os.environ['EXP']/r
out=Path(sys.argv[1])
assert not (ROOT/'private').exists()
assert not (ROOT/'data/models').exists()
order=meta(ROOT/'work/scripts/observability/protocol.json')['order']
cat=np.full(256,list(order).index('other'),'B')
for i,v in enumerate(order.values()):
    if v:
        cat[v]=i
cols=['environment']+list(order)
pre=ROOT/'runs/phase4_1'/r/'measure1'
evidence=meta(ROOT/'reports/phase4/evidence/baseline.json')
assert digest(pre/'results.json')==evidence['routes'][r]['manifests']['measure1/results']
result=meta(pre/'results.json')
indices=[]
classes=[]
bprev=[]
aprev=[]
for t in range(N):
    _,d,who,tag,ego=target(t)
    sel=np.flatnonzero((d>.25)&(d<=120)&~ego)
    indices.append(sel)
    classes.append(cat[tag.ravel()[sel]])
    assert digest(file_at(pre,t))==result['frames'][t]['sha256']
    with np.load(file_at(pre,t)) as z:
        bprev.append(z['b'].ravel()[sel])
        aprev.append(z['a'].ravel()[sel])
data={'B':bprev}
sha={}
def states(k):
    if k not in data:
        folder=root/('score_'+k)
        trace=meta(folder/'trace.json')
        assert trace['status']=='PASS' and trace['arm']==k and trace['route']==r
        sha[k]=digest(folder/'trace.json')
        data[k]=[]
        for t,sel in enumerate(indices):
            p=file_at(folder,t)
            assert digest(p)==trace['outputs'][p.name]
            with np.load(p) as z:
                data[k].append(z['state'].ravel()[sel])
    return data[k]
for a,z in zip(aprev,states('A_verify')):
    np.testing.assert_array_equal(a,z)

pairs=[s.split(',') for s in sys.argv[2:]]
rows=[]
for x,y in pairs:
    # Two simulated bridge interventions are exact identity in Town02, as
    # independently checked against every valid source label in the frozen table.
    def source(a):
        if not TURN and a in ('bridge','bridgefill'):
            f=ROOT/'reports/phase4/evidence/straight/source.csv'
            assert evidence['files'][str(f.relative_to(ROOT))]==digest(f)
            assert not any(q['scope']=='native_P' and q['group']=='tag/26' and int(q['valid'])>0
                           for q in csv.DictReader(f.open()))
            return states('A_verify')
        return states(a)
    aa,bb=source(x),source(y)
    for t,(k,l,g) in enumerate(zip(aa,bb,classes)):
        c=k*4+l
        hist=np.bincount(g.astype('i4')*16+c,minlength=16*len(order)).reshape(len(order),4,4)
        for name,q in zip(cols,[hist.sum(0),*hist]):
            hit=int(q[:,3].sum())
            before=int(q[3].sum())
            rows.append(dict(route=r,base=x,arm=y,t=t,group=name,n=int(q.sum()),before=before,correct=hit,
                gain=hit-int(q[3,3]),loss=before-int(q[3,3]),net=hit-before,
                gain_empty=int(q[0,3]),loss_empty=int(q[3,0]),hole_change=int(q[:,0].sum()-q[0].sum())))
with (out/'frames.csv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
save(out/'frozen.json',dict(route=r,script=digest(Path(__file__)),launcher=digest(Path(__file__).with_name('contrast.sh')),
    scores=sha,frames=digest(out/'frames.csv'),pairs=pairs))
print('PASS pairs',r,len(pairs),len(rows))
