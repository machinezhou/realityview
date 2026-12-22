"""Attribute empty endpoints to saved decisions, never infer all rejected proposals."""
from frozen import *
import csv
from yaw import relative

totals=defaultdict(Counter)
cases={}
regions=[]
observed=[]
grid=grid_for(RIG_DATA).reshape(-1,3)
names=['unfilled','drop','ego','body','now','past','direction','stale','tangent','shadow']
for branch in (PAIR,SWAP):
    for path,prior in [('lateral','clean'),('clean','final'),('final','scene'),
                       ('study/recovery_sight8','study/recovery_samples8')]:
        assert manifest(branch,path)['prior']==digest(branch/prior/'frozen.json')
    assert manifest(branch,'scene')['visual']
    assert manifest(branch,'study/recovery_samples8')['pose']==digest(old(branch/'study/native5/pose.npy'))
for t in range(N):
    a,b=states(t)
    _,gt,obj,tag,ego=truth(t)
    zone=(gt>.25)&(gt<=120)&~ego
    regions0={'all':zone,'traffic':zone&np.isin(tag,[14,15]),'both_empty':zone&(a==0)&(b==0),
              'loss':zone&(a==3)&(b==0),'gain':zone&(a==0)&(b==3),'tag23':zone&(tag==23)}
    windows={}
    for w in CASES['windows']:
        if w['t']==t:
            x,y,u,v=w['xyxy']
            m=np.zeros_like(zone)
            m[y:v+1,x:u+1]=True
            windows[w['title']]=m&zone&(tag==w['tag'])
    for j,branch in enumerate((PAIR,SWAP)):
        arm='AB'[j]
        state=(a,b)[j]
        empty=zone&(state==0)
        status,blocked,levels=layer(branch,'lateral',t,'status','blocked','levels')
        st,why=layer(branch,'clean',t,'status','why')
        prev,idx=layer(branch,'final',t,'status','added')
        assert len(why)==len(idx)
        reject=np.zeros_like(st)
        reject.flat[idx]=why
        shadow=np.zeros_like(st)
        shadow.flat[blocked]=levels
        assert np.array_equal(status==9,shadow>0)
        assert ((reject>0)[status==7]).all()
        assert np.array_equal(st[status!=9],status[status!=9])
        assert not np.isin(status[empty],[4,5,6,8]).any()
        scene,body,first,cur=layer(branch,'scene',t,'status','envelope','first','current')
        assert (body[status==3]>0).all()
        assert (scene[status==2]==2).all()
        flat,rows,mesh,mode=layer(branch,'study/recovery_samples8',t,'f','rows','mesh','mode')
        decision,=layer(branch,'study/recovery_sight8',t,'decision')
        assert len(decision)==len(flat)
        # Reconstruct only the depth tested by screen() from saved row fields.
        depth=np.where(rows[:,2]>0,rows[:,2],np.where(mode>=2,mesh,0))
        height=VIEW[2,3]+grid[flat,2]*depth
        dec=np.full(a.shape,99,'i2')
        dec.flat[flat]=decision
        low=np.zeros(a.shape,bool)
        low.flat[flat]=(decision==-3)&(height<-.22)&(depth>0)
        has=np.zeros(a.shape,bool)
        has.flat[flat]=depth>0
        now=np.zeros(a.shape,bool)
        now.flat[flat]=rows[:,11]>0
        assert not ((decision==0)&(depth>0)).any()
        def describe(mask):
            k=empty&mask
            r=Counter(n=int(k.sum()))
            for l,num in enumerate(np.bincount(status[k],minlength=10)):
                if num:
                    r[names[l]]=int(num)
            for l in range(1,5):
                r['reject'+str(l)]=int((k&(status==7)&(reject==l)).sum())
            assert sum(r['reject'+str(i)] for i in range(1,5))==r['stale']
            none=k&(status==0)
            for label,sub in [('empty',k),('unfilled',none)]:
                r[label+'_recovery_no_candidate']=int((sub&(dec==0)).sum())
                r[label+'_recovery_negative']=int((sub&(dec<0)).sum())
                r[label+'_recovery_low']=int((sub&low).sum())
                r[label+'_recovery_not_queried']=int((sub&(dec==99)).sum())
                r[label+'_recovery_positive']=int((sub&(dec>0)&(dec!=99)).sum())
                r[label+'_recovery_now']=int((sub&now).sum())
                r[label+'_current_owner']=int((sub&(cur>=0)).sum())
                r[label+'_first']=int((sub&(first>0)).sum())
                assert sum(r[label+suffix] for suffix in ['_recovery_no_candidate','_recovery_negative',
                    '_recovery_not_queried','_recovery_positive'])==sub.sum()
            return r
        for group,m in regions0.items():
            if (group=='loss' and j==0) or (group=='gain' and j==1):
                continue
            if (m&empty).any():
                totals[arm+'/'+group].update(describe(m))
        for group,m in windows.items():
            r=describe(m)
            regions.append(dict(t=t,arm=arm,title=group,counts=r))
        for n,case in enumerate(CASES['cases']):
            if t!=case['t']:
                continue
            q=case['v'],case['u']
            cases[f'{n:02d}{arm}']=dict(t=t,state=state[q],scene=scene[q],policy=prev[q],clean=st[q],
                 last=status[q],stale_code=reject[q],shadow_levels=shadow[q],body_z=body[q],first_z=first[q],
                 current_owner=cur[q],early_decision=dec[q],early_low=low[q])
        if TURN and 79<=t<=81:
            for x,y in [(731,300),(731,215),(735,208)]:
                q=y,x
                e=np.flatnonzero(flat==y*832+x)
                observed.append(dict(t=t,arm=arm,xy=[x,y],gt=gt[q],id=obj[q],state=state[q],scene=scene[q],
                      policy=prev[q],clean=st[q],last=status[q],first=first[q],body=body[q],current=cur[q],
                      early_decision=dec[q],candidate_depth=depth[e],early_point_row=rows[e],mesh=mesh[e]))
with evidence('target.csv').open() as f:
    ref={v['group']:v for v in csv.DictReader(f)}
for j in 'AB':
    for key,region,field in [('all','environment',j+'_holes'),('traffic','traffic',j+'_holes'),
                              ('both_empty','environment','A0B0'),('gain' if j=='A' else 'loss','environment','A0B3' if j=='A' else 'A3B0')]:
        data=totals[j+'/'+key]
        assert data['n']==sum(data[k] for k in names)==int(ref[region][field])
finish(groups=totals,examples=cases,windows=regions,water=observed)
