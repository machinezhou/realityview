"""Where existing rays ended, and whether historical evidence fits the frozen main views."""
from shared import *
import pairs as pair
import reach
from audit import inputs_of

pin(HERE/'support.sh')
pin(HERE/'audit.py')
from pairs import ratio_error, appearance, COS, SIN, ALPHACOS


@njit(parallel=True)
def past(times,keys,gt,ids,tag,idx,physical,length,T,by_id,centers,images,valid):
    # No alternate depth inference: query only GT counterparts of the fixed B source.
    lags=np.zeros(len(keys),'i4')
    checks=np.zeros(len(keys),'uint32')
    for i in prange(len(keys)):
        k=keys[i]
        if idx[k]<0:
            continue
        s=times[i]
        label,who=tag[s,k],ids[s,k]
        a=by_id[who] if label==14 or label==15 else 0
        origin=MOUNT[k//PIX,:,3]
        r=float(gt[s,k])
        dx,dy,dz=physical[k,0]/length[k],physical[k,1]/length[k],physical[k,2]/length[k]
        x,y,z=origin[0]+dx*r,origin[1]+dy*r,origin[2]+dz*r
        for dt in range(1,min(50,s)+1):
            if dt==min(s,6):
                continue
            m=T[s,dt,a]
            xx,yy,zz=transform(m,x,y,z)
            bx,by,bz=(m[0,0]*dx+m[0,1]*dy+m[0,2]*dz,m[1,0]*dx+m[1,1]*dy+m[1,2]*dz,
                      m[2,0]*dx+m[2,1]*dy+m[2,2]*dz)
            best=2.
            choice=-1
            for j in range(4):
                mount=MOUNT[j]
                u,d,_,_=lens(mount,xx,yy,zz)
                q=j*PIX+u
                if u<0 or idx[q]<0 or not witness(gt,tag,ids,s-dt,q,d,label,who):
                    continue
                cx,cy,cz=xx-mount[0,3],yy-mount[1,3],zz-mount[2,3]
                c=(cx*bx+cy*by+cz*bz)/d
                if abs(c)>ALPHACOS:
                    continue
                err=ratio_error(r,d,c,math.sqrt(1.-c*c),COS,SIN)
                if err<=STRONG and err<best:
                    best=err
                    choice=q
            if choice>=0:
                lags[i]=dt
                checks[i]=appearance(s,dt,k,choice,(x,y,z),origin,m,gt,tag,ids,idx,centers,images,valid)
                break
    return lags,checks


def stages(branch,mask,code,arm):
    out=np.zeros_like(code,'B')
    for t in range(N):
        status,=layer(branch,'lateral',t,'status')
        flat,=layer(branch,'study/recovery_samples8',t,'f')
        dec,=layer(branch,'study/recovery_sight8',t,'decision')
        assert len(flat)==len(dec)
        step=np.full(HW,99,'i2')
        step[flat]=dec
        # Terminal codes 1,2,3,7,9 correspond to recorded removals or exclusions.
        v=status.ravel().astype("i8")
        c=code[t]//4 if arm=='A' else code[t]%4
        sel=mask[t]&(c!=3)
        assert not np.isin(v[sel&(c==0)],[4,5,6,8]).any()
        out[t]=np.select([~sel,c>0,v>0,step==0,step<0,step==99],[0,10,v,11,12,13],14)
        assert np.all((out[t]>0)==sel)
    return out

NAMES={1:'removed',2:'ego',3:'body',7:'stale',9:'shadow',10:'wrong_fill',
       11:'none',12:'negative',13:'not_queried',14:'positive_unfilled'}


def unpack(row,st,arm):
    counts=np.bincount(st,minlength=15)
    assert counts.sum()-counts[0]==sum(counts[k] for k in NAMES)
    row[arm+'_all']=int(len(st)-counts[0])
    for i,k in NAMES.items():
        row[arm+'_'+k]=int(counts[i])


def run():
    a=inputs_of('reach',reach.FLAGS)
    b=inputs_of('pairs',pair.FLAGS)
    D,C,L,I,code,group=target_arrays()
    del D,C,L
    flags=np.zeros_like(code,'uint16')
    for i,g in enumerate(ORDER):
        mask=group==i
        if mask.any():
            flags[mask]=np.load(a/(g+'.npy'))
    sa=stages(PAIR,flags&reach.PCOLOR!=0,code,'A')
    sb=stages(SWAP,flags&reach.BCOLOR!=0,code,'B')
    T,V,bounds,by_id=transforms()
    gt,ids,tag,im,p,nominal,phys,length=arrays(False)
    centers,images,valid=pair.patch_data(im)
    del im,nominal
    with np.load(PREV/'audit/tables.npz') as z:
        idx,wide=z['index'].ravel(),z['wide'].ravel()
    keys=np.empty_like(code,'i4')
    ages=np.empty_like(code,'i4')
    for t in range(N):
        owner,age,z=provenance(1,t)
        keys[t],ages[t]=owner.ravel(),age.ravel()
    rows=[]
    frames=[]
    for i,g in enumerate(ORDER):
        mask=group==i
        if not mask.any():
            continue
        both=mask&(code%4==3)
        where=np.flatnonzero(both)
        ts=where//HW
        k=keys.ravel()[where]
        times=ts-ages.ravel()[where]
        if len(where):
            with np.load(b/(g+'.npz')) as z:
                f=z['bits']
        else:
            assert not (b/(g+'.npz')).exists()
            f=np.empty(0,'uint32')
        assert len(f)==len(where)
        missed=code.ravel()[where]!=15
        gap=(f&pair.NG!=0)&(f&pair.MAIN==0)
        alt=(f&pair.ALT!=0)&(f&pair.NG==0)
        good=sa.ravel()[where]>0
        err=f&pair.ERROR!=0
        nocover=idx[k]<0
        upper=phys[k,2]>0
        lag=np.zeros_like(f,'i4')
        flags2=np.zeros_like(f)
        lag[alt],flags2[alt]=past(times[alt],k[alt],gt,ids,tag,idx,phys,length,T,by_id,centers,images,valid)
        main=lag>0
        distinct=flags2&pair.DISTINCT!=0
        stats=dict(bank=gap,bank_with_P=gap&good,bank_err_without_P=gap&err&~good,
             bank_noindex=gap&nocover,bank_noindex_up=gap&nocover&upper,
             bank_noindex_wide=gap&nocover&(wide[k]>=0),bank_absent=gap&(f&pair.MISSING!=0),
             bank_noindex_up_absent=gap&nocover&upper&(f&pair.MISSING!=0),
             alt=alt,alt_with_P=alt&good,alt_err_without_P=alt&err&~good,
             alt_main=main,alt_main_short=main&(lag<6),alt_main_7to15=main&(lag>6)&(lag<=15),
             alt_main_16to30=main&(lag>15)&(lag<=30),alt_main_31to50=main&(lag>30),
             alt_main_error=main&err,alt_main_with_P=main&good,alt_main_err_without_P=main&err&~good,
             alt_main_ncc=flags2&pair.TEST!=0,alt_main_similar=flags2&pair.SIMILAR!=0,
             alt_main_distinct=distinct,alt_main_err_distinct=distinct&err)
        slices=np.searchsorted(ts,np.arange(N+1))
        for t,(start,end) in enumerate(zip(slices,slices[1:])):
            sel=slice(start,end)
            m=mask[t]
            row=dict(group=g,t=t,subset='gain',n=int(missed[sel].sum()))
            for name,v in stats.items():
                row[name]=int(np.count_nonzero(v[sel]&missed[sel]))
            frames.append(row)
            row=dict(group=g,t=t,subset='all',n=int(m.sum()))
            unpack(row,sa[t,m],'A')
            unpack(row,sb[t,m],'B')
            frames.append(row)
        for label,test in [('gain',missed),('both',~missed)]:
            row=dict(group=g,subset=label,n=int(test.sum()))
            for name,v in stats.items():
                row[name]=int(np.count_nonzero(v&test))
            rows.append(row)
        row=dict(group=g,subset='all',n=int(mask.sum()))
        unpack(row,sa[mask],'A')
        unpack(row,sb[mask],'B')
        rows.append(row)
        print('complete',g,flush=True)
    # Separate the two instances identified by the existing bank/water probes.
    regions=[]
    if TURN:
        for sid in np.unique(I[group==ORDER.index('tag23')]):
            m=(group==ORDER.index('tag23'))&(I==sid)
            for name,v in masks(code[m]).items():
                if name in ('all','A_fail','B_fail','gain'):
                    regions.append(dict(instance=int(sid),subset=name,**reach.describe(flags[m][v])))
    cols=list(dict.fromkeys(k for row in rows for k in row))
    save_summary([{k:row.get(k,0) for k in cols} for row in rows],
                 [dict(t=row['t'],**{k:row.get(k,0) for k in cols}) for row in frames],tag23=regions)
if __name__=='__main__':
    run()
