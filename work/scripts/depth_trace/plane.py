"""Check the exact fixed-height intersection against ground-truth elevation, on frozen rays."""
from frozen import *
import csv
vec=np.load(PREV/'audit/tables.npz')['vec']
height=RIG_DATA['mounts'][:,2,3]-RIG_DATA['mid'][2,3]+6
plane=height[:,None,None]/np.maximum(1e-4,-vec[...,2])
counts=defaultdict(Counter)
samples=defaultdict(list)
examples={}
for t in range(N):
    g=dist(PRIOR,t)
    p=dist(PAIR,t)
    tag,src,before,ground,lattice,score=audit(t,'tag','src','before','ground','common','score')
    q=np.where(lattice&ground)
    assert (src[q]==1).all()
    np.testing.assert_array_equal(p[q],plane[q])
    H=height[q[0]].astype('d')
    gt=g[q]
    h=H+vec[q][:,2].astype('d')*gt
    after=(p[q]-gt)/gt
    start=(before[q]-gt)/gt
    np.testing.assert_allclose(after,h/(H-h),atol=3e-6,rtol=1e-6)
    lose=(abs(start)<.1)&(abs(after)>=.1)
    win=(abs(start)>=.1)&(abs(after)<.1)
    labels=tag[q]
    for group,mask in [('all',gt>0),('sidewalk',labels==2),('road',labels==1),('line',labels==24),
                       ('sidewalk_lost',lose&(labels==2)),('sidewalk_won',win&(labels==2)),
                       ('sidewalk_front_back',(labels==2)&(q[0]<2)),('sidewalk_sides',(labels==2)&(q[0]>=2))]:
        if not mask.any():
            continue
        counts[group].update(n=int(mask.sum()),lost=int(lose[mask].sum()),won=int(win[mask].sum()),
             higher_8cm=int((h[mask]>.08).sum()),raised_over10=int((h[mask]>H[mask]/11).sum()),
             overestimated=int((after[mask]>0).sum()),worse=int((abs(after[mask])>abs(start[mask])).sum()),
             absrel_before_sum=float(abs(start[mask]).sum(dtype='d')),absrel_after_sum=float(abs(after[mask]).sum(dtype='d')))
        samples[group].append(h[mask].astype('f'))
    if t==(48 if TURN else 41):
        for i,a in enumerate(CASES['cases']):
            for arm in 'AB':
                r=a[arm+'_owner']
                if r and r['t']==t and r['ground']:
                    c,y,x=RIG.index(r['lens']),r['y'],r['x']
                    s=c,y,x
                    if src[s]==1:
                        examples[f'{i:02d}{arm}']=dict(t=t,camera=RIG[c],xy=[x,y],category=tag[s],height=height[c],
                            elevation=height[c]+vec[s][2]*g[s],before=before[s],p=p[s],truth=g[s],score=score[s])
        for name,m in [('sidewalk_lost',(labels==2)&lose),('road_won',(labels==1)&win),('line_kept',(labels==24)&(abs(after)<.02))]:
            chosen=np.flatnonzero(m)
            if not len(chosen):
                continue
            i=chosen[len(chosen)//2]
            c,y,x=[int(r[i]) for r in q]
            s=c,y,x
            examples[name]=dict(t=t,camera=RIG[c],xy=[x,y],category=tag[s],height=height[c],elevation=h[i],
                 before=before[s],p=p[s],truth=g[s],score=score[s],before_error=start[i],after_error=after[i])
for key,row in counts.items():
    row['h_p10_50_90']=np.percentile(np.concatenate(samples[key]),[10,50,90]).tolist()
    for name in ['before','after']:
        row['absrel_'+name]=row['absrel_'+name+'_sum']/row['n']
with evidence('plane.csv').open() as f:
    ref={row['group']:row for row in csv.DictReader(f)}
for key,name in [('all','all/valid'),('sidewalk','tag/2'),('road','tag/1'),('line','tag/24')]:
    assert int(ref[name]['lost10'])==counts[key]['lost'] and int(ref[name]['won10'])==counts[key]['won']
finish(lens_height_m=height,groups=counts,examples=examples)
