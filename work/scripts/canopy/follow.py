"""Posterior-only paired scoring against A and the single-goal interval winner."""
from shared45 import *
from numba import njit
from night_media import rebuild,require
pin(here/'follow.py')
replay=meta(pin(base/'source/trace.json'))
assert replay['status']=='PASS'
for k,h in replay['outputs'].items():
    pin(base/'source'/k,h)
traces={winner:first}
prev=RUN/'phase4_4a'/ROUTE
controls=['A_verify']
acct=meta(pin(report/'controls/receipt.json'))['results'][str((prev/'score_A_verify').relative_to(ROOT))]
lateral={'A_verify':meta(pin(prev/'A_verify/data/lateral/frozen.json',acct['lateral']))['frames']}
native={'A_verify':PAIR}
require(PAIR)
for arm in plan['arms']:
    folder=base/arm
    traces[arm]=meta(pin(folder/'freeze.json'))
    data=meta(pin(folder/'ranges.json',traces[arm]['ranges']))
    inp=meta(pin(folder/'input.json',data['input']))
    assert inp['upper']==digest(proposals/'manifest.json') and inp['arm']==arm and inp['lookahead']==0
    for k,h in inp['code'].items():
        pin(ROOT/k,h)
    assert [r['raw'] for r in data['frames']]==replay['fingerprints'][arm]
    if arm.startswith('mix'):
        assert inp['winner']==winner and inp['prior']==first['ranges']
vec=np.load(PREV/'audit/tables.npz')['vec']
imgs=np.stack([rgb(t).reshape(-1,3) for t in range(N)])
lookup=np.broadcast_to(np.arange(65536,dtype='i4'),(32,65536)).copy()
if not TURN:
    lookup.fill(-1)
    d=PRIOR/'review/visibility_8m'
    for row in meta(old(d/'registration.json'))['mapping']+meta(old(d/'matches.json'))['extra']:
        tag,who,source=row['tag'],row['replay'],row['source']
        assert lookup[tag,who] in (-1,source)
        lookup[tag,who]=source
cats=np.empty((N,4*PIX),'B')
objs=np.empty((N,4*PIX),'uint16')
pose=np.load(old(PRIOR/'study/native5/pose.npy')).astype('d')
grid=grid_for(RIG_DATA).reshape(-1,3)
groups=['environment','vegetation','buildings','bridge','sidewalk','traffic','road','markings','posts','tag23','other','fence','rail']
idx=np.full(256,groups.index('other'),'B')
for tag,name in {9:'vegetation',3:'buildings',26:'bridge',2:'sidewalk',14:'traffic',15:'traffic',1:'road',24:'markings',6:'posts',23:'tag23',5:'fence',28:'rail'}.items():
    idx[tag]=groups.index(name)
# Reuse the first goal's loader. Only the timer lives in the preceding directory.
fn=shared_functions('follow.py',['stats','load_result'])
exec(fn)
reader=dict(globals(),base=win.parent)
exec(fn,reader)
fields='n holes correct gain loss same strict strict_gain strict_loss history strict_gain_timer strict_loss_timer gain_timer loss_timer wrong color_sum strict_gain_local strict_loss_local color_only_loss'.split()
frames=[]
series=[]
prev_state={}
previous=None
samples=[40,41,42,64,65,66] if not TURN else [31,32,33,47,48,49,79,80,81]
for t in range(N):
    lab,obj=audit(t,'tag','obj')
    cats[t],objs[t]=lab.ravel(),obj.ravel()
    gt=truth(t)
    rgb0,d,who,tag,ego=gt
    valid=(d>.25)&(d<=120)&~ego
    expected=lookup[tag,who]
    limit=np.maximum(.2,.02*d)
    if previous is not None:
        i,j=temporal(t,grid,VIEW[:3,3],pose,VIEW[:3,:3]@K.T,previous,gt)
    results={}
    for arm in arms:
        im,z,k,age=(reader['load_result'] if arm==winner else load_result)(arm,t)
        assert k.min()>=-1 and k.max()<4*PIX and age.max()<=min(50,t) and np.isfinite(z).all()
        dt=t-age.astype('i')
        tag0=cats[dt,k]
        has=k>=0
        assert not im[~has].any()
        good=valid&has&(z>0)&(tag0==tag)&(abs(z-d)<=limit)
        state=np.select([~valid|~has,z<=0,good],[0,2,3],1).astype('B')
        if arm=='A_verify':
            np.testing.assert_array_equal(states(t)[0],state)
        same=good&(expected==objs[dt,k])
        err=cv.absdiff(im,rgb0).sum(-1).astype('i')
        strict=same&(err<=45)
        history=valid&has&(age>0)
        results[arm]=(has,good,same,strict,history,err)
        if t in samples:
            assert cv.imwrite(str(OUT/f'{arm}_{t:03d}.png'),im)
        leak=int((history&np.isin(tag0,[14,15])&~np.isin(tag,[14,15])).sum())
        m=dict(t=t,arm=arm,vehicle_leak=leak,pairs=0,flip=0,coverage_flip=0,color_pairs=0,color_abs=0)
        if previous is not None:
            oldstate,oldim=prev_state[arm]
            both=(oldstate.flat[i]>0)&(state.flat[j]>0)
            m.update(pairs=len(i),flip=int(((oldstate.flat[i]==3)!=(state.flat[j]==3)).sum()),
                coverage_flip=int(((oldstate.flat[i]>0)!=(state.flat[j]>0)).sum()),
                color_pairs=int(both.sum()),color_abs=int(cv.absdiff(oldim.reshape(-1,3)[i],im.reshape(-1,3)[j])[both].sum()))
        series.append(m)
        prev_state[arm]=state,im
    for arm,row in results.items():
        st=stats(*[v.ravel() for v in (idx[tag],valid,*row,results['A_verify'][1],results['A_verify'][3],
                     results[winner][3],results[winner][1],results['mixlocal' if arm.startswith('mix') else 'local'][3])])
        for g,recs in zip(groups,st):
            frames.append(dict(t=t,arm=arm,group=g,**dict(zip(fields,recs))))
    previous=gt
for name,data in [('frames.csv',frames),('temporal.csv',series)]:
    key=lambda x:(x['arm'],int(x['t']),x.get('group'))
    expected={key(x):x for x in interval(name)}
    checked=0
    for r in data:
        if r['arm'] in arms[:2]:
            ref=expected[key(r)]
            for k in r.keys()&ref.keys()-{'arm','group'}:
                assert r[k]==int(ref[k]),(name,k,r[k],ref[k])
            checked+=1
    assert checked==len(expected)
    csv_out(name,data)
for arm in arms:
    target_rows=[r for r in frames if r['arm']==arm and r['group']=='environment']
    print(arm,*[sum(r[p+'gain']-r[p+'loss'] for r in target_rows) for p in ('','strict_')])
finish(outputs={p.name:digest(p) for p in OUT.iterdir() if p.is_file()})
