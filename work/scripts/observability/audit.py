"""Check partitions, co-occurrence, sensitivity and geometry independently of ordering."""
from shared import *
import pairs as pair
import reach as reach
from collections import Counter


def inputs_of(task,flags):
    path=RUN/os.getenv(task.upper(),OUT.parent.parent.name)/ROUTE/task
    z=meta(pin(path/'trace.json'))
    assert z['protocol']==PROTO and z['status']=='PASS' and z['flags']==flags
    inp=meta(pin(path/'inputs.json',z['manifest']))
    for k,v in inp.items():
        if not k.startswith('runs/'):
            pin(ROOT/k,v)
    for k,v in z['outputs'].items():
        pin(path/k,v)
    return path


def angles():
    # Independent Cartesian triangulation with two measured angles; both signs varied.
    rng=np.random.default_rng(PROTO['seed'])
    n=4000
    alpha,beta=rng.uniform(.10,1.47,(2,n))
    gamma=np.pi-alpha-beta
    r=5*np.sin(beta)/np.sin(gamma)
    d=5*np.sin(alpha)/np.sin(gamma)
    for fc in (FC,pair.TF,2*pair.TF,pair.TF/2):
        delta=1/fc
        actual=[]
        for x in (-delta,delta):
            for y in (-delta,delta):
                a,b=alpha+x,beta+y
                first=np.stack([np.cos(a),np.sin(a)],axis=1)
                second=np.stack([-np.cos(b),np.sin(b)],axis=1)
                rhs=np.tile([5.,0.],(n,1))
                distance=np.linalg.solve(np.stack([first,-second],axis=2),rhs[...,None])[:,0,0]
                actual.append(abs(distance/r-1))
        bound=[pair.ratio_error(u,v,math.cos(g),math.sin(g),math.cos(delta),math.sin(delta))
               for u,v,g in zip(r,d,gamma)]
        np.testing.assert_allclose(bound,np.max(actual,axis=0),atol=1.e-10)
    return n


def cross(x,b):
    flags=lambda f:(b&f)!=0
    good=flags(pair.OK)
    fail=flags(pair.ERROR)
    valid=good&fail
    tr=(x&reach.PCOLOR)!=0
    score=flags(pair.REJECT)
    pre=flags(pair.PRE_GOOD)
    distinct=flags(pair.DISTINCT)
    hist=flags(pair.ALT)&~flags(pair.NG)
    missingbank=flags(pair.NG)&~flags(pair.MAIN)
    unc=(x&(reach.BLOCKED|reach.OUTSIDE))!=0
    return dict(n=len(x),under_p=int(tr.sum()),triangulable_error=int((fail&flags(pair.ONE)).sum()),
        missed_and_pre_good=int((tr&good&pre).sum()),pre_good_score=int((good&pre&score).sum()),
        pre_good_plane=int((good&pre&flags(pair.PLANE)).sum()),
        pre_good_additional=int((good&pre&~tr&~unc).sum()),
        distinct_additional=int((valid&distinct&~tr&~pre&~unc).sum()),
        bank_gap_error=int((fail&missingbank).sum()),bank_gap_no_main=int((missingbank&flags(pair.NOMAIN)).sum()),
        bank_gap_polar=int((missingbank&flags(pair.POLAR)).sum()),
        extra_time_error=int((fail&hist).sum()),bank_or_time_overlap_p=int((tr&(hist|missingbank)).sum()),
        alt_possible_half_px=int((hist&flags(pair.HALF)).sum()),
        input_strong_temporal=int((flags(pair.ONE)&flags(pair.TEMP)).sum()),
        earlier_unavailable=int((~flags(pair.OTHER)&good&~flags(pair.UNKNOWN)).sum()),
        strict_unconfirmed=int((~good&tr).sum()),conflict=int((unc&good).sum()))


def spot(t,idx,record,D,C,L,I,T,V,bounds,by_id,gt,ids,tags,im,p,nominal,length):
    # Independent exhaustive vectorized probe at a fixed frame-varying lattice, plus
    # some existing photometrically similar endpoints. No optimizer or image synthesis.
    sel=idx[(idx+t*73)%2017==0]
    more=idx[(record[idx]&reach.PCOLOR)!=0]
    if len(more):
        sel=np.unique(np.r_[sel,more[::max(len(more)//16,1)][:16]])
    sel=sel[(record[sel]&(reach.IDENTITY|reach.BOXBAD))==0]
    owner=I[sel]
    label=L[sel]
    loc=np.where(np.isin(label,[14,15]),by_id[owner],0)
    assert np.all(loc>=0)
    ages=np.arange(min(t,50)+1)
    z=D[sel].astype('d')
    point=EYE+G[sel]*z[:,None]
    transforms0=T[ages[None,:],loc[:,None]]
    pos=(transforms0[:,:,:3,:3]@point[:,None,:,None])[...,0]+transforms0[:,:,:3,3]
    cam=pos[:,:,None,:]-MOUNT[None,None,:,:3,3]
    local=np.einsum('nljk,jki->nlji',cam,MOUNT[:,:3,:3])
    h=np.linalg.norm(local[...,:2],axis=-1)
    rho=FC*np.arctan2(h,local[...,2])
    d=np.linalg.norm(local,axis=-1)
    uv=np.rint(383.5+local[...,:2]*(rho/np.maximum(h,1.e-10))[...,None]).astype(int)
    q=np.clip(uv[...,0],1,766)+768*np.clip(uv[...,1],1,766)+np.arange(4)*PIX
    s=t-ages[None,:,None]
    k=s,q
    valid=(rho<382)&(d>.25)
    ok=valid&(ids[k]==owner[:,None,None])&(tags[k]==label[:,None,None])&(gt[k]>.25)&(gt[k]<=120)
    ok&=abs(gt[k]-d)<=.05+.006*d
    near=valid.copy()
    for j in [-768,0,768]:
        for i in [-1,0,1]:
            rays=gt[s,q+i+j]
            near&=(rays>.25)&(rays<d-np.maximum(.25,.03*d))
    all_near=((rho>=386)|near).all((1,2))
    out=(rho>=386).all((1,2))
    rgb=np.abs(im[k].astype('i4')-C[sel,None,None,:]).sum(-1)<=45
    hit=ok.any((1,2))
    checks=[(reach.HIT,hit),(reach.BLOCKED,all_near&~out),(reach.OUTSIDE,out),
            (reach.COLOR,(ok&rgb).any((1,2))),(reach.NOW,ok[:,0].any(1)),(reach.MULTI,ok.sum((1,2))>=2)]
    for raw,flag,cf in [(p[k],reach.PBIN,reach.PCOLOR),(gt[k]/np.maximum(.00001,length[q]),reach.BBIN,reach.BCOLOR)]:
        xyz=nominal[q].astype('d')*raw[...,None]+MOUNT[None,None,:,:3,3]
        loc0=(np.einsum('lij,nlkj->nlki',V[ages,:3,:3],xyz)+V[ages,:3,3][None,:,None,:]-EYE)@ROT
        w=loc0[...,2]
        xy=F*loc0[...,:2]/np.maximum(.1,w)[...,None]+[415.5,239.5]
        dst=np.stack((sel%832,sel//832),axis=-1)
        same=ok&(raw>.25)&(raw<=120)&(w>=.25)&(np.abs(xy-dst[:,None,None,:])<.5).all(-1)
        same&=abs(w-z[:,None,None])<=np.maximum(.2,.02*z[:,None,None])
        checks.extend([(flag,same.any((1,2))),(cf,(same&rgb).any((1,2)))])
    for flag,result in checks:
        np.testing.assert_array_equal((record[sel]&flag)!=0,result,err_msg=f'frame {t}, bit {flag}')
    return len(sel),int(hit.sum()),int((record[sel]&reach.PCOLOR!=0).sum())


def run():
    count=angles()
    a=inputs_of('reach',reach.FLAGS)
    b=inputs_of('pairs',pair.FLAGS)
    D,C,L,I,code,group=target_arrays()
    flags=np.zeros_like(D,dtype='uint16')
    fields=[]
    frames=[]
    for i,g in enumerate(ORDER):
        where=group==i
        if not where.any():
            continue
        data=np.load(a/(g+'.npy'))
        flags[where]=data
        if not (b/(g+'.npz')).exists():
            assert not (code[where]%4==3).any()
            continue
        with np.load(b/(g+'.npz')) as zz:
            bits=zz['bits']
        sub=code[where]
        keep=(sub%4)==3
        times=np.repeat(np.arange(N),where.sum(1))[keep]
        data,sub=data[keep],sub[keep]
        assert len(bits)==len(sub)
        offset=0
        for t,n in enumerate(np.bincount(times,minlength=N)):
            rows=slice(offset,offset+n)
            offset+=n
            m=sub[rows]!=15
            assert m.sum()==int(EXPECTED[g,t]['gain'])
            frames.append(dict(t=t,group=g,**cross(data[rows][m],bits[rows][m])))
        for title,sel in [('gain',sub!=15),('both',sub==15)]:
            fields.append(dict(group=g,subset=title,**cross(data[sel],bits[sel])))
    T,V,bounds,by_id=transforms()
    gt,ids,tags,im,p,nominal,phys,length=arrays()
    verify=np.array([spot(t,np.flatnonzero(group[t]!=255),flags[t],D[t],C[t],L[t],I[t],T[t],V[t],bounds,by_id,
                          gt,ids,tags,im,p,nominal,length) for t in range(N)])
    assert np.all(verify[:,0]>0)
    save_summary(fields,frames,angles=count,checked=verify.sum(0).tolist(),checks_per_point=10)
if __name__=='__main__':
    run()
