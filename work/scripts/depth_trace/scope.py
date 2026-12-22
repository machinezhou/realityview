"""Separate total target reach from diagnostic examples. Counts include repeated exposures."""
from frozen import *
import csv
# Use the frozen target label, independent of which source wins in each branch.
CLASSES={'vegetation':[9],'buildings':[3],'sidewalk':[2],'bridge':[26],'road':[1],
        'posts':[6],'tag23':[23],'traffic':[14,15],'fence':[5],'rail':[28],'markings':[24]}
group=list(CLASSES)+['other']
lookup=np.full(256,len(group)-1,'i4')
for i,labels in enumerate(CLASSES.values()):
    for label in labels:
        assert lookup[label]==len(group)-1
        lookup[label]=i
origins=['absent_main','absent_score','absent_range','J','single','polar','J_plane_worse','J_plane_better_equal','other_plane']
errors=['missing','le5','5to20','over20']
shape=(51,4*PIX)
bucket=np.empty(shape,'B')
origin=np.empty(shape,'B')
far=np.empty(shape,bool)
edge=np.empty(shape,bool)
frames=[]
by_origin=np.zeros((len(group),len(origins),len(errors),2,2),'int64')
masks=[]
for t in range(N):
    p,g=dist(PAIR,t),dist(PRIOR,t)
    src,plane,conf,before,outline=audit(t,'src','ground','score','before','edge')
    # Same stored float ratio and comparison convention as the 4.1 aggregate.
    valid=(g>.25)&(g<=120)
    r=np.abs((p-g)/np.maximum(g,.25)).astype('d')
    bad=abs(before-g)<abs(p-g)
    h=t%51
    bucket[h]=np.select([~valid,p<=0,r<=.05,r<=.2],[255,0,1,2],3).ravel()
    origin[h]=np.select([(src==0)&(conf<0),(src==0)&(conf.astype('f')<=.1),src==0,
        plane&(src==1)&bad,plane&(src==1),plane,src==1,src==2],[0,1,2,6,7,8,3,4],5).ravel()
    far[h]=(g>=20).ravel()
    edge[h]=outline.ravel()
    a,b=states(t)
    _,z,oid,tag,ego=truth(t)
    region=(z>.25)&(z<=120)&~ego
    label=lookup[tag]
    def count(sel):
        return np.bincount(label[sel],minlength=len(group))
    gain=region&(a!=3)&(b==3)
    loss=region&(a==3)&(b!=3)
    status,=layer(SWAP,'lateral',t,'status')
    body=(status==3)
    assert not np.any(body&region&(b!=0))
    vectors=dict(n=count(region),A=count(a==3),B=count(b==3),gain=count(gain),loss=count(loss),
        both_fail=count(region&(a!=3)&(b!=3)),both_empty=count(region&(a==0)&(b==0)),
        B_empty=count(region&(b==0)),B_body=count(region&body),A_wrong_gain=count(gain&(a==1)),
        A_empty_gain=count(gain&(a==0)),A_direction_gain=count(gain&(a==2)))
    for i,k in enumerate(group):
        frames.append(dict(t=t,group=k,**{key:int(v[i]) for key,v in vectors.items()},
            net=int(vectors['gain'][i]-vectors['loss'][i])))
    key,dt,_=provenance(1,t)
    own=key[gain]
    slot=(t-dt[gain])%51
    w=slot,own
    assert (own>=0).all() and (bucket[w]!=255).all()
    index=np.ravel_multi_index((label[gain],origin[w],bucket[w],far[w].astype('B'),edge[w].astype('B')),by_origin.shape)
    by_origin+=np.bincount(index,minlength=by_origin.size).reshape(by_origin.shape)
    # Confirm source condition of actual A wrong-depth or wrong-label exposures.
    key,dt,_=provenance(0,t)
    m=gain&(a==1)
    keys=(t-dt[m])%51,key[m]
    for k,sel in [('A_mid',bucket[keys]==2),('A_plane_worse',origin[keys]==6),('A_over20',bucket[keys]==3)]:
        v=np.bincount(label[m][sel],minlength=len(group))
        for i in range(len(group)):
            frames[i-len(group)][k]=int(v[i])

ref={}
with evidence('target.csv').open() as f:
    ref={r['group']:r for r in csv.DictReader(f)}
table=[]
for i,cls in enumerate(group):
    v=[r for r in frames if r['group']==cls]
    n={k:sum(row[k] for row in v) for k in v[0] if k not in ('group','t')}
    assert n['gain']==by_origin[i].sum() and n['gain']-n['loss']==n['net']==n['B']-n['A']
    assert n['gain']+n['both_fail']+n['A']==n['n']
    if cls!='other':
        names=['tag/'+str(tag) for tag in CLASSES[cls] if 'tag/'+str(tag) in ref]
        for k in ['n','gain','loss','net']:
            assert n[k]==sum(int(ref[name][k]) for name in names)
    if not n['n']:
        continue
    values=np.array([r['net'] for r in v])
    table.append(dict(group=cls,**n,appears=sum(r['n']>0 for r in v),positive=int((values>0).sum()),
        negative=int((values<0).sum()),median_net=int(np.median(values)),peak_net=int(values.max()),
        B_fail=n['n']-n['B'],top10_gain=sum(sorted((r['gain'] for r in v),reverse=True)[:10])))
for key in ('n','gain','loss','net'):
    assert sum(v[key] for v in table)==int(ref['environment'][key])
rows=[]
for i,j,k,f,e in zip(*np.nonzero(by_origin)):
    rows.append(dict(group=group[i],origin=origins[j],error=errors[k],far20=f,edge=e,n=by_origin[i,j,k,f,e]))
with evidence('links.csv').open() as fp:
    links={r['group']:r for r in csv.DictReader(fp) if r['branch']=='B'}
for test,v in [('edge/yes',by_origin[:,:,:,:,1].sum()),('range/far20',by_origin[:,:,:,1].sum()),
               ('P_source/missing',by_origin[:,:,0].sum()),('plane/yes',by_origin[:,6:].sum())]:
    assert int(links[test]['correct'])-int(links[test]['both_ok'])==v
for name,r in [('by_frame',frames),('gain_sources',rows),('targets',sorted(table,key=lambda r:-r['net']))]:
    csv_out(name+'.csv',r)
finish(groups=table,tables={f.name:digest(f) for f in OUT.glob('*.csv')})
