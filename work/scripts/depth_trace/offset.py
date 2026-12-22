"""Analytic point displacement on existing A/B owners. No rasterization or new visual output."""
from frozen import *
from yaw import relative
import csv
poses=np.load(old(PAIR/'study/native5/pose.npy')).astype('d')
np.testing.assert_array_equal(poses,np.load(old(SWAP/'study/native5/pose.npy')))
eye=VIEW[:3,3].astype('d')
rotation=VIEW[:3,:3].astype('d')
centers=RIG_DATA['mounts'][:,:3,3].astype('d')
vec=np.load(PREV/'audit/tables.npz')['vec'].reshape(-1,3).astype('d')
buf=np.empty((51,4*PIX),'f')
gtbuf=np.empty_like(buf)
labels=np.empty(buf.shape,'B')
ids=np.empty(buf.shape,'uint16')
totals=defaultdict(Counter)
cases={}
samples=defaultdict(list)


def project(t,keys,age,flat):
    slot=(t-age)%51
    p,g=buf[slot,keys],gtbuf[slot,keys]
    origin=(cams[age,keys//PIX]-eye)@rotation
    direction=np.einsum('ni,nij->nj',vec[keys],rot[age])
    xyz_g=origin+g[:,None]*direction
    xyz_p=origin+p[:,None]*direction
    valid=(g>.25)&(g<=120)&(p>0)&(xyz_g[:,2]>.1)&(xyz_p[:,2]>.1)
    def uv(x):
        h=x@K.T
        return h[:,:2]/np.maximum(h[:,2:],.1)
    uvg,uvp=uv(xyz_g),uv(xyz_p)
    duv=np.linalg.norm(uvp-uvg,axis=1)
    # u(r)=f*(ox+r*dx)/(oz+r*dz)+cx, similarly for v.
    lever=(direction[:,:2]*origin[:,2:]-origin[:,:2]*direction[:,2:])*np.diag(K)[:2]
    f=np.linalg.norm(lever,axis=1)*np.abs(p.astype('d')-g)/np.maximum(.01,xyz_g[:,2]*xyz_p[:,2])
    np.testing.assert_allclose(duv[valid],f[valid],rtol=1e-7,atol=1e-5)
    return p,g,xyz_p[:,2],xyz_g[:,2],uvp,uvg,duv,valid,labels[slot,keys],ids[slot,keys]


def summarize(j,arm,where,selection):
    owner,age,z=owners[j]
    flat=np.flatnonzero(selection)
    key,dt=owner.flat[flat],age.flat[flat]
    assert np.all(key>=0)
    p,g,zp,zg,up,ug,shift,ok,lab,oid=project(t,key,dt,flat)
    xy=np.stack((flat%832,flat//832),axis=1)
    base,alt,z0=(up,ug,zp) if j==0 else (ug,up,zg)
    rel=abs((p-g)/np.maximum(g,.25)).astype('d')
    middle=(p>0)&(g>.25)&(g<=120)&(rel>.05)&(rel<=.20)
    wrong_class=lab!=tag.flat[flat]
    wrong_z=np.abs(z.flat[flat]-depth.flat[flat])>np.maximum(.2,.02*depth.flat[flat])
    if where=='wrong_A':
        assert (wrong_class|wrong_z).all()
    same_id=(oid==obj.flat[flat]) if TURN else np.zeros(len(key),bool)
    # Restrict to current, non-blended endpoints whose recorded source projects back
    # into this target cell and agrees with its recorded optical Z to 1 mm.
    aligned=(abs(base-xy)<.5).all(1)&(abs(z0-z.flat[flat])<=.001)
    direct=(dt==0)&~blended[j][flat]&aligned&ok
    outside=((alt<-.5)|(alt>=np.array([831.5,479.5]))).any(1)
    other_dist=np.linalg.norm(alt-xy,axis=1)
    for group,m in [('all',middle),('current',middle&direct),('history',middle&(dt>0)),
                    ('near',middle&direct&(g<20)),('far',middle&direct&(g>=20)),
                    ('same_id',middle&direct&same_id),('near5',middle&direct&(g<5)),
                    ('five_to_ten',middle&direct&(g>=5)&(g<10)),('ten_to_twenty',middle&direct&(g>=10)&(g<20)),
                    ('over40',middle&direct&(g>=40)),('lowerr',direct&(rel<=.05))]:
        valid=ok&m
        if not m.any():
            continue
        h=totals[where+'/'+group]
        h.update(n=int(m.sum()),valid=int(valid.sum()),wrong_class_only=int((m&wrong_class&~wrong_z).sum()),
             wrong_depth_only=int((m&wrong_z&~wrong_class).sum()),wrong_both=int((m&wrong_z&wrong_class).sum()),
             outside=int((valid&outside).sum()),alt_miss_cell=int((valid&(np.abs(alt-xy)>=.5).any(1)).sum()),
             shift_over5=int((valid&(shift>5)).sum()),shift_under2=int((valid&(shift<=2)).sum()),
             offset_over5=int((valid&(other_dist>5)).sum()),delta_z_above_tol=int((valid&(abs(zp-zg)>np.maximum(.2,.02*depth.flat[flat]))).sum()))
        if group in ('current','near','far','near5','five_to_ten','ten_to_twenty','over40','lowerr'):
            samples[where+'/'+group].append(shift[valid].astype('f'))
    return len(flat)


for t in range(N):
    buf[t%51]=dist(PAIR,t).ravel()
    gtbuf[t%51]=dist(PRIOR,t).ravel()
    lab,oid=audit(t,'tag','obj')
    labels[t%51],ids[t%51]=lab.ravel(),oid.ravel()
    a,b=states(t)
    _,depth,obj,tag,_=truth(t)
    tx=relative(poses,t,np.arange(min(50,t)+1))
    cams=(tx[:,None]@RIG_DATA['mounts'])[:,:,:3,3]
    rot=tx[:,:3,:3].transpose(0,2,1)@rotation
    owners=[provenance(j,t) for j in range(2)]
    blended=[]
    for folder in (PAIR,SWAP):
        i,=layer(folder,'study/roadview',t,'i8')
        use,=layer(folder,'study/road_checked',t,'8')
        table=np.zeros(a.size,bool)
        table[i[use]]=True
        # Original blend locations subsequently replaced with a different source are also excluded.
        blended.append(table)
    summarize(0,'A','wrong_A',(a==1)&(b==3))
    summarize(1,'B','gain_B',(a!=3)&(b==3))
    summarize(1,'B','both_B',(a==3)&(b==3))
    for n,case in enumerate(CASES['cases']):
        if case['t']!=t:
            continue
        x,y=case['u'],case['v']
        flat=y*832+x
        for j,arm in enumerate('AB'):
            owner,age,z=owners[j]
            if owner[y,x]<0:
                assert not case[arm+'_owner']
                continue
            p,g,zp,zg,up,ug,shift,ok,lab,oid=project(t,owner.ravel()[[flat]],age.ravel()[[flat]],np.array([flat]))
            base=up if j==0 else ug
            z0=zp if j==0 else zg
            cases[f'{n:02d}{arm}']=dict(t=t,title=case['title'],kind=case['kind'],target=[x,y],st=t-age[y,x],z_actual=z[y,x],
                 z_target=depth[y,x],label_match=lab[0]==tag[y,x],original_face=blended[j][flat],p=p[0],gt=g[0],
                 point_at_p=up[0] if p[0]>0 and zp[0]>.1 else None,point_at_g=ug[0] if g[0]>0 and zg[0]>.1 else None,
                 z_p=zp[0] if p[0]>0 else None,z_g=zg[0],shift=shift[0] if ok[0] else None,
                 centered=(abs(base[0]-[x,y])<.5).all() and abs(z0[0]-z[y,x])<=.001)
for label,chunks in samples.items():
    if totals[label]['valid']:
        totals[label]['shift_p10_50_90']=np.percentile(np.concatenate(chunks),[10,50,90]).tolist()
with evidence('links.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['group'] in ('P_error/5-10%','P_error/10-20%')]
for where,arm in [('wrong_A','A'),('gain_B','B'),('both_B','B')]:
    h=[r for r in rows if r['branch']==arm]
    expected=sum(int(r['wrong_other_ok']) if arm=='A' else int(r['both_ok']) if where=='both_B'
                 else int(r['correct'])-int(r['both_ok']) for r in h)
    assert totals[where+'/all']['n']==expected,(where,expected,totals[where+'/all'])
finish(groups=totals,cases=cases)
