"""Paired checks on the same upper rays and all valid sources, before Follow scoring."""
from shared45 import *
from numba import njit
pin(here/'source.py')
exec(shared_functions('ranges.py',['collect']))
names='all common edge far near moving road buildings vegetation bridge sidewalk markings traffic'.split()
cols='n covered common_A lost new abs_sum over20 over50 A_joint_sum joint_sum A_joint20 joint20 improved5 damaged5'.split()
mask=np.load(pin(proposals/'mask.npy',manifest['mask']))
with np.load(PREV/'audit/tables.npz') as tables:
    w=tables['wide']
    expected=(tables['index']<0)&(w>=0)&((w//(504*294))%2==0)&(tables['vec'][...,2]>0)
    np.testing.assert_array_equal(expected,mask)
stats={a:np.zeros((13,14)) for a in arms}
upper=[]
fingerprints={a:[] for a in arms}
for t in range(N):
    lab,obj,ed,fix=audit(t,'tag','obj','edge','common')
    motion=np.isin(obj,[s for s in REF['source_actors'][1:] if s is not None])&np.isin(lab,[14,15])
    gt=dist(PRIOR,t)
    a=dist(PAIR,t)
    data=first_ranges['frames'][t]
    with np.load(pin(win/f'd{t:03d}.npz',data['digest'])) as f:
        b=(a.view('u4')^f['xor']).view('f')
    assert hashlib.sha256(b).hexdigest()==data['raw']
    np.testing.assert_array_equal(a[mask],b[mask])
    avg={}
    for arm in ['raw','local','pair']:
        evidence0=manifest['frames'][t]['arms'][arm]
        with np.load(pin(file_at(proposals/arm,t),evidence0['sha'])) as f:
            avg[arm]=f['d']
        assert np.array_equal(avg[arm]>0,a[mask]>0)
    for arm in arms:
        z=b if arm==winner or arm.startswith('mix') else a
        if arm in plan['arms']:
            z=z.copy()
            z[mask]=avg[arm.removeprefix('mix')]
        fingerprints[arm].append(hashlib.sha256(z).hexdigest())
        stats[arm]+=collect(a.ravel(),z.ravel(),gt.ravel(),lab.ravel(),ed.ravel(),fix.ravel(),motion.ravel())
    truth0=gt[mask]
    tags=lab[mask]
    valid=(truth0>.25)&(truth0<=120)
    active=valid&(a[mask]>0)
    for key,sel in [('upper',valid),('vegetation',valid&(tags==9)),('edge_vegetation',valid&(tags==9)&ed[mask].astype(bool)),('other',valid&(tags!=9))]:
        use=sel&active
        g=truth0[use].astype('d')
        err0=a[mask][use]/g-1
        unscaled=avg['raw'][use]/g-1
        for arm,d in [('A_verify',a[mask]),*avg.items()]:
            err=d[use]/g-1
            ae=abs(err)
            upper.append(dict(t=t,group=key,arm=arm,valid=int(sel.sum()),n=len(g),missing=int((sel&~active).sum()),
                    abs_sum=ae.sum(),near=int((err<-.05).sum()),far=int((err>.05).sum()),severe=int((ae>.2).sum()),
                    fixed5=int(((abs(err0)>.05)&(ae<=.05)).sum()),lost5=int(((abs(err0)<=.05)&(ae>.05)).sum()),
                    raw_worse=int((ae>abs(unscaled)+1e-6).sum()),raw_better=int((ae+1e-6<abs(unscaled)).sum())))
rows=[]
for arm in arms:
    for g,c in zip(names,stats[arm]):
        rows.append(dict(arm=arm,group=g,**{k:(float(v) if k.endswith('sum') else int(v)) for k,v in zip(cols,c)}))
for ref in interval('source.csv'):
    row=next(r for r in rows if (r['arm'],r['group'])==(ref['arm'],ref['group']))
    for k in cols:
        assert abs(float(ref[k])-row[k])<1e-5
for arm in ['A_verify','raw','local','pair']:
    zs=[r for r in upper if r['group']=='vegetation' and r['arm']==arm]
    print(arm, sum(r['n'] for r in zs),sum(r['abs_sum'] for r in zs)/sum(r['n'] for r in zs),sum(r['severe'] for r in zs))
csv_out('upper.csv',upper)
csv_out('source.csv',rows)
finish(fingerprints=fingerprints,outputs={k:digest(OUT/k) for k in ('source.csv','upper.csv')})
