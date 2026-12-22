"""Reconstruct point competition, offline, on the frozen set of omitted 4.3 witnesses."""
from frozen import *
from night_media import require
from recover_samples import project
from yaw import relative
import csv,os
here=Path(__file__).parent
for k in [Path(__file__),here/'forensics.sh']:
    pin(k)
prior=meta(pin(ROOT/'reports/phase4/observability/receipt.json'))
proto=meta(pin(ROOT/'work/scripts/observability/protocol.json',prior['code']['protocol.json']))
order=list(proto['order'])
cat=np.full(256,order.index('other'),'B')
for j,k in enumerate(order):
    if proto['order'][k]:
        cat[proto['order'][k]]=j
d=RUN/'phase4_3a'/ROUTE/'reach'
trace=meta(pin(d/'trace.json',prior['results'][str(d.relative_to(ROOT))]['trace']))
bit=1<<trace['flags'].index('p_rgb')
flags={g:np.load(pin(d/(g+'.npy'),trace['outputs'][g+'.npy']),mmap_mode='r')
       for g in order if g+'.npy' in trace['outputs']}
for k,h in require(PAIR).items():
    pin(PAIR/'study'/k/'frozen.json',h)
actual=np.stack([dist(PAIR,t) for t in range(N)])
labels=np.stack([audit(t,'tag')[0].ravel() for t in range(N)])
poses=np.load(old(PAIR/'study/native5/pose.npy')).astype('d')
vec=np.load(PREV/'audit/tables.npz')['vec']
base=VIEW[:3,:3].astype('d')@K.T
rows=[]
offset=Counter()
for t in range(N):
    _,gt,who,tag,ego=truth(t)
    a,b=states(t)
    valid=(gt>.25)&(gt<=120)&~ego
    groups=cat[tag]
    subset=np.zeros_like(valid)
    for j,g in enumerate(order):
        flat=np.flatnonzero(valid&(groups==j))
        if len(flat):
            subset.flat[flat]=(flags[g][offset[g]:offset[g]+len(flat)]&bit)!=0
            offset[g]+=len(flat)
    pick=np.flatnonzero(subset&(a!=3))
    owner,age,z=provenance(0,t)
    old0=layer(PAIR,'study/roadview',t,'base8')[0]
    st=layer(PAIR,'lateral',t,'status')[0]
    initial=layer(PAIR,'scene',t,'status','envelope')
    # Same per-epoch front samples as the scene pass, including bins it normally skips.
    lookup=np.full(gt.shape,-1,'i')
    lookup.flat[pick]=np.arange(len(pick))
    trans=relative(poses,t,np.arange(min(t,50)+1))
    off=((trans[:,None]@RIG_DATA['mounts'])[:,:,:3,3]-VIEW[:3,3])@base
    dz,keys,err=project(t,actual,vec,off,lookup,len(pick),trans[:,:3,:3].transpose(0,2,1)@base)
    zz=gt.ravel()[pick]
    tol=np.maximum(.20,.02*zz)
    clazz=tag.ravel()[pick]
    candidate=(keys>=0)&(abs(dz-zz[:,None])<=tol[:,None])
    candidate&=labels[t-np.arange(keys.shape[1])[None,:],keys]==clazz[:,None]
    # Looser than the witness: do not require RGB or identity, only the original score.
    possible=candidate.any(1)
    current=candidate[:,0]
    any_closer=((keys>=0)&(dz<zz[:,None]-tol[:,None])).any(1)
    same_closer=(keys[:,0]>=0)&(dz[:,0]<zz-tol)
    wrong=a.ravel()[pick]!=0
    depth=z.ravel()[pick]
    same_raw=old0.ravel()[pick]==owner.ravel()[pick]
    current_lock=(st.ravel()[pick]==0)&(age.ravel()[pick]==0)&wrong
    high=initial[1].ravel()[pick]>0
    # Cases with a pre-existing owner and no scene replacement or rejection.
    locked=(initial[0].ravel()[pick]==0)&wrong&(st.ravel()[pick]==0)
    near=wrong&(depth>0)&(depth<zz-tol)
    far=wrong&(depth>zz+tol)
    for j,g in enumerate(order):
        sub=groups.ravel()[pick]==j
        def count(mask):
            return int(np.count_nonzero(sub&mask))
        rows.append(dict(t=t,group=g,n=int(sub.sum()),empty=count(~wrong),wrong=count(wrong),
                 near=count(near),far=count(far),other=count(wrong&~near&~far),
                 old_current=count(current_lock),old_direct=count(current_lock&same_raw),
                 locked=count(locked),locked_near=count(locked&near),locked_far=count(locked&far),
                 body=count(high),possible=count(possible),current=count(current),only_history=count(possible&~current),
                 eligible_locked=count(locked&possible&~high),eligible_near=count(locked&possible&~high&near),
                 eligible_far=count(locked&possible&~high&far),closer_now=count(possible&same_closer),
                 no_pass_with_nearer=count(~possible&any_closer),no_pass_other=count(~possible&~any_closer)))
assert all(offset[k]==len(f) for k,f in flags.items())
csv_out('chain.csv',rows)
summary={k:sum(r[k] for r in rows) for k in rows[0] if k not in ('t','group')}
assert summary['wrong']==summary['near']+summary['far']+summary['other']
assert summary['possible']+summary['no_pass_with_nearer']+summary['no_pass_other']==summary['n']
finish(summary=summary,outputs={'chain.csv':digest(OUT/'chain.csv')})
