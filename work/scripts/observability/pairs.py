"""Depth observability on actual B owners. Reference data constructs diagnostics only."""
from shared import *
from paired_depth import geometry

FLAGS=('aligned wrong_object ambiguous no_motion bad_box no_main missing mid severe '
       'pre_good_lost score_rejected plane single_or_polar '
       'synchronous temporal native_pair main_pair angle3 half_px one_px two_px '
       'native_good other_age_good any_other all_blocked all_out unseen_uncertain '
       'ncc_tested texture similar distinctive polar_pair').split()
assert len(FLAGS)==32
(OK,WRONG,UNCLEAR,NOMOTION,BADBOX,NOMAIN,MISSING,MID,SEVERE,
 PRE_GOOD,REJECT,PLANE,FALLBACK,SYNC,TEMP,NATIVE,MAIN,ANG,HALF,ONE,TWO,
 NG,ALT,OTHER,BLOCKED,OUTSIDE,UNKNOWN,TEST,TEXTURE,SIMILAR,DISTINCT,POLAR)=[1<<i for i in range(len(FLAGS))]
ERROR=MISSING|MID|SEVERE
RADIUS=PROTO['patch_radius']
NCC=PROTO['ncc']
MIN_SD=PROTO['patch_sd']
GAP=PROTO['min_gap']
RATIOS=np.array(PROTO['alternative_ratios'])
MAPS,MT=geometry(RIG_DATA,2)
TF=float(MAPS[0]['k'][0,0])
assert np.array_equal(MAPS[0]['k'][:2,2],[251.5,146.5])
HALFCOS=math.cos(.5/TF)
HALFSIN=math.sin(.5/TF)
COS=math.cos(1./TF)
SIN=math.sin(1./TF)
TWOCOS=math.cos(2./TF)
TWOSIN=math.sin(2./TF)
NCOS=math.cos(1./FC)
NSIN=math.sin(1./FC)
ALPHACOS=math.cos(ALPHA)


@njit(inline='always')
def ratio_error(r,d,c,s,co,si):
    # Law of sines at the two optical centres. Vary both bearings by +/- one
    # angular bound independently within the epipolar plane. Unitless errors.
    den=s*(co*co-si*si)
    if den<=abs(2*si*co*c)+1.e-12:
        return 1.e6
    term=(d/r-c)*si
    # If the triangle loses a positive base angle, count as degenerate.
    if s*co<=abs(term) or s*co<=(r/d-c)*si:
        return 1.e6
    v=s*co
    k=2*si*co*c
    return max(abs((v+term)/(den-k)-1),abs((v-term)/(den+k)-1),
               abs((v+term)/s-1),abs((v-term)/s-1))


@njit(inline='always')
def patch(a,b,u0,v0,u1,v1):
    sx=sy=sxx=syy=sxy=0.
    for y in range(-RADIUS,RADIUS+1):
        for x in range(-RADIUS,RADIUS+1):
            p=float(a[v0+y,u0+x])
            q=float(b[v1+y,u1+x])
            sx+=p
            sy+=q
            sxx+=p*p
            syy+=q*q
            sxy+=p*q
    n=(2*RADIUS+1)**2
    vx=sxx-sx*sx/n
    vy=syy-sy*sy/n
    if vx<1.e-5 or vy<1.e-5:
        return -1.,0.
    return (sxy-sx*sy/n)/math.sqrt(vx*vy),math.sqrt(min(vx,vy)/n)


@njit(inline='always')
def inside(u,v):
    return RADIUS<=u<504-RADIUS and RADIUS<=v<294-RADIUS


@njit
def appearance(s,dt,k,q,xyz,anchor,m,gt,tag,ids,idx,centers,images,valid):
    # The positive and the six distractors come entirely from GT geometry,
    # never from a predicted depth or score. No search, no inferred disparity.
    i0=idx[k]
    i1=idx[q]
    j0=i0//(504*294)
    j1=i1//(504*294)
    u0,v0=i0%504,(i0//504)%294
    u1,v1=i1%504,(i1//504)%294
    if not inside(u0,v0) or not inside(u1,v1):
        return 0
    if not valid[j0,v0,u0] or not valid[j1,v1,u1]:
        return 0
    if not witness(gt,tag,ids,s,centers[i0],gt[s,k],tag[s,k],ids[s,k]):
        return 0
    if not witness(gt,tag,ids,s-dt,centers[i1],gt[s-dt,q],tag[s,k],ids[s,k]):
        return 0
    first,second=images[s,j0],images[s-dt,j1]
    true_score,sd=patch(first,second,u0,v0,u1,v1)
    flags=TEST
    if sd<MIN_SD:
        return flags
    flags|=TEXTURE
    if true_score<NCC:
        return flags
    flags|=SIMILAR
    best=-2.
    sides=0
    camera=MT[j1]
    for ratio in RATIOS:
        x,y,z=transform(m,anchor[0]+ratio*(xyz[0]-anchor[0]),
                           anchor[1]+ratio*(xyz[1]-anchor[1]),anchor[2]+ratio*(xyz[2]-anchor[2]))
        x-=camera[0,3]
        y-=camera[1,3]
        z-=camera[2,3]
        w=x*camera[0,2]+y*camera[1,2]+z*camera[2,2]
        if w<=.1:
            continue
        u=round(251.5+TF*(x*camera[0,0]+y*camera[1,0]+z*camera[2,0])/w)
        v=round(146.5+TF*(x*camera[0,1]+y*camera[1,1]+z*camera[2,1])/w)
        if not inside(u,v) or not valid[j1,v,u] or (u-u1)**2+(v-v1)**2<4:
            continue
        score,_=patch(first,second,u0,v0,u,v)
        sides|=1 if ratio<1 else 2
        best=max(best,score)
    if sides==3 and true_score-best>=GAP:
        flags|=DISTINCT
    return flags


@njit
def observe(s,key,a,gt,ids,tag,idx,wide,physical,length,T,centers,images,valid):
    label,who=tag[s,key],ids[s,key]
    cam=key//PIX
    origin=MOUNT[cam,:,3]
    r=float(gt[s,key])
    dx,dy,dz=physical[key,0]/length[key],physical[key,1]/length[key],physical[key,2]/length[key]
    x,y,z=origin[0]+dx*r,origin[1]+dy*r,origin[2]+dz*r
    flags=0
    best_err=1.e8
    best_key=best_dt=-1
    best_angle=0.
    hidden=False
    unknown=False
    previous=min(6,s)
    # The first pair of slots covers actual estimator times. Earlier samples
    # are separate availability evidence; never mix them into primary results.
    for slot in range(min(s,50)+1):
        dt=slot
        if slot==1:
            dt=previous
        elif 1<slot<=previous:
            dt=slot-1
        base=slot<=1
        m=T[s,dt,a]
        xx,yy,zz=transform(m,x,y,z)
        for j in range(4):
            if dt==0 and j==cam:
                continue
            mount=MOUNT[j]
            u,d,_,_=lens(mount,xx,yy,zz)
            if u==-1:
                continue
            if u==-2:
                unknown=True
                continue
            q=j*PIX+u
            if not witness(gt,tag,ids,s-dt,q,d,label,who):
                if not (flags&OTHER) and not unknown:
                    if occluded(gt,s-dt,q,d):
                        hidden=True
                    else:
                        unknown=True
                continue
            flags|=OTHER
            if base:
                flags|=NATIVE
                flags|=SYNC if dt==0 else TEMP
            # Compare bearings in the same world frame or rigid actor frame.
            cx,cy,cz=xx-mount[0,3],yy-mount[1,3],zz-mount[2,3]
            bx=m[0,0]*dx+m[0,1]*dy+m[0,2]*dz
            by=m[1,0]*dx+m[1,1]*dy+m[1,2]*dz
            bz=m[2,0]*dx+m[2,1]*dy+m[2,2]*dz
            c=max(-1.,min(1.,(cx*bx+cy*by+cz*bz)/d))
            sn=math.sqrt(max(0.,1-c*c))
            if abs(c)<=ALPHACOS and ratio_error(r,d,c,sn,NCOS,NSIN)<=STRONG:
                if base:
                    flags|=NG
                else:
                    flags|=ALT
            if not base:
                if flags&ALT:
                    break
                continue
            if not dt and (idx[key]>=0 or wide[key]>=0) and (idx[q]>=0 or wide[q]>=0):
                flags|=POLAR
            if idx[key]<0 or idx[q]<0:
                continue
            flags|=MAIN
            best_angle=max(best_angle,math.acos(abs(c)))
            if abs(c)>ALPHACOS:
                continue
            flags|=ANG
            err=ratio_error(r,d,c,sn,COS,SIN)
            if ratio_error(r,d,c,sn,HALFCOS,HALFSIN)<=STRONG:
                flags|=HALF
            if err<=STRONG:
                flags|=ONE
                if err<best_err:
                    best_err=err
                    best_key=q
                    best_dt=dt
            if ratio_error(r,d,c,sn,TWOCOS,TWOSIN)<=STRONG:
                flags|=TWO
        if not base and flags&ALT:
            break
    if not flags&OTHER:
        flags|=UNKNOWN if unknown else BLOCKED if hidden else OUTSIDE
    if best_key>=0:
        flags|=appearance(s,best_dt,key,best_key,(x,y,z),origin,T[s,best_dt,a],
                          gt,tag,ids,idx,centers,images,valid)
    return flags,best_angle


@njit(parallel=True)
def inspect(t,pixels,depth,labels,sid,owner,ages,T,bounds,by_id,gt,ids,tag,status,
            idx,wide,physical,length,centers,images,valid):
    data=np.zeros(len(pixels),'uint32')
    angles=np.zeros(len(pixels),'uint8')
    for i in prange(len(pixels)):
        f=pixels[i]
        key=owner[f]
        age=ages[f]
        s=t-age
        result=int(status[s,key])
        if idx[key]<0:
            result|=NOMAIN
        who=sid[f]
        label=labels[f]
        if who<0 or who!=ids[s,key] or label!=tag[s,key]:
            data[i]=result|WRONG
            continue
        x=EYE[0]+depth[f]*G[f,0]
        y=EYE[1]+depth[f]*G[f,1]
        z=EYE[2]+depth[f]*G[f,2]
        a=actor(t,label,who,x,y,z,by_id,bounds)
        if a<0:
            data[i]=result|(BADBOX if a==-2 else NOMOTION)
            continue
        xx,yy,zz=transform(T[t,age,a],x,y,z)
        v,d,u0,v0=lens(MOUNT[key//PIX],xx,yy,zz)
        if v<0 or (key%768-u0)**2+((key//768)%768-v0)**2>2.25 or abs(gt[s,key]-d)>SENSOR_BASE+SENSOR_SLOPE*d:
            data[i]=result|UNCLEAR
            continue
        if a>0:
            m=MOUNT[key//PIX]
            r=gt[s,key]/length[key]
            if actor(s,label,who,m[0,3]+r*physical[key,0],m[1,3]+r*physical[key,1],
                     m[2,3]+r*physical[key,2],by_id,bounds)!=a:
                data[i]=result|BADBOX
                continue
        bits,angle=observe(s,key,a,gt,ids,tag,idx,wide,physical,length,T,centers,images,valid)
        data[i]=result|OK|bits
        angles[i]=min(90,int(angle*180/math.pi))
    return data,angles


def fields():
    raw=np.empty((N,4*PIX),'uint16')
    for t in range(N):
        g,p=dist(PRIOR,t),dist(PAIR,t)
        before,conf,plane,src=audit(t,'before','score','ground','src')
        r=np.abs((p-g)/np.maximum(.25,g)).astype('d')
        err=np.select([p<=0,r>.20,r>.05],[MISSING,SEVERE,MID],0).astype('uint16')
        err|=np.where((err>0)&(before>0)&(abs(before-g)<=.05*g),PRE_GOOD,0).astype('uint16')
        err|=np.where((conf>=0)&(conf.astype('f')<=.1),REJECT,0).astype('uint16')
        err|=np.where(plane,PLANE,0).astype('uint16')
        err|=np.where(src>1,FALLBACK,0).astype('uint16')
        raw[t]=err.ravel()
    return raw


def patch_data(im):
    center=[]
    images=np.empty((N,8,294,504),'B')
    valid=[]
    for j,m in enumerate(MAPS):
        u,v=np.rint(m['uv']).astype('i4').transpose(2,0,1)
        center.append(m['c']*PIX+np.clip(v,0,767)*768+np.clip(u,0,767))
        valid.append(cv.erode(m['valid'].astype('B'),np.ones((7,7),'B')))
        for t in range(N):
            src=im[t].reshape(4,768,768,3)[m['c']]
            images[t,j]=cv.cvtColor(cv.remap(src,m['uv'],None,cv.INTER_LINEAR),cv.COLOR_BGR2GRAY)
    return np.stack(center).ravel(),images,np.stack(valid)


def describe(values,angle):
    cnt=dict(n=len(values))
    for i,k in enumerate(FLAGS):
        cnt[k]=int(np.count_nonzero(values&(1<<i)))
    assert sum(cnt[k] for k in FLAGS[:5])==len(values)
    assert cnt['one_px']<=cnt['half_px']<=cnt['angle3']<=cnt['main_pair']<=cnt['native_pair']
    assert cnt['distinctive']<=cnt['similar']<=cnt['texture']<=cnt['ncc_tested']<=cnt['one_px']
    assert cnt['any_other']+cnt['all_blocked']+cnt['all_out']+cnt['unseen_uncertain']==cnt['aligned']
    assert cnt['two_px']<=cnt['one_px']<=cnt['native_good']
    ok=(values&OK)!=0
    rich=(values&ONE)!=0
    native=(values&NG)!=0
    alt=(values&ALT)!=0
    seen=(values&OTHER)!=0
    active=(values&MAIN)!=0
    buckets=dict(anchor_unconfirmed=~ok,only_anchor=ok&~seen,geometry_weak=seen&~native&~alt,
        extra_time_only=alt&~native,bank_gap=native&~active,resolution_gap=native&active&~rich,
        input_strong=rich)
    for k,m in buckets.items():
        cnt['partition_'+k]=int(m.sum())
    assert sum(cnt['partition_'+k] for k in buckets)==len(values)
    for threshold in (1,3,5,10,15,30):
        cnt['angle_at_least_'+str(threshold)]=int((active&(angle>=threshold)).sum())
    for k,bits in [('error',ERROR),('missing',MISSING),('mid',MID),('severe',SEVERE),('accurate',0),
                   ('pre_good',PRE_GOOD),('after_plane',PLANE),('low_score',REJECT)]:
        flagged=(values&bits)!=0 if bits else (values&ERROR)==0
        for sub,mask in [('aligned',ok),('strong',rich),('similar',(values&SIMILAR)!=0),('distinct',(values&DISTINCT)!=0)]:
            cnt[k+'_'+sub]=int((flagged&mask).sum())
    return cnt


def run():
    tx,vtx,bounds,by_id=transforms()
    depth,color,labels,sid,code,group=target_arrays()
    gt,ids,tag,im,p,nominal,phys,length=arrays(False)
    centers,images,valid=patch_data(im)
    del im,color,nominal
    status=fields()
    with np.load(PREV/'audit/tables.npz') as z:
        idx,wide=z['index'].ravel(),z['wide'].ravel()
    owners=np.empty((N,HW),'i4')
    ages=np.empty((N,HW),'i4')
    for t in range(N):
        owner,age,z=provenance(1,t)
        owners[t],ages[t]=owner.ravel(),age.ravel()
        assert (owner.ravel()[code[t]%4==3]>=0).all()
    frames=[]
    rows=[]
    for i,key in enumerate(ORDER):
        samples=[]
        codes=[]
        angles=[]
        for t in range(N):
            pix=np.flatnonzero((group[t]==i)&(code[t]%4==3))
            if not len(pix):
                continue
            r,angle=inspect(t,pix,depth[t],labels[t],sid[t],owners[t],ages[t],tx,bounds,by_id,gt,ids,tag,status,
                            idx,wide,phys,length,centers,images,valid)
            sel=code[t,pix]
            samples.append(r)
            codes.append(sel)
            angles.append(angle)
            for label,m in [('gain',sel!=15),('both',sel==15)]:
                row=describe(r[m],angle[m])
                if label=='gain':
                    assert row['n']==int(EXPECTED[key,t]['gain'])
                frames.append(dict(group=key,t=t,subset=label,**row))
        if not samples:
            continue
        values,codes0,angle=np.concatenate(samples),np.concatenate(codes),np.concatenate(angles)
        np.savez(OUT/(key+'.npz'),bits=values,angle_deg_floor=angle)
        for label,m in masks(codes0).items():
            if label in ('gain','both','A_wrong_gain','A_empty_gain'):
                rows.append(dict(group=key,subset=label,**describe(values[m],angle[m])))
        print('complete',key,len(values),flush=True)
    src=prev_table('gain_sources')
    for name,bin_name in [('missing','missing'),('mid','5to20'),('severe','over20')]:
        assert sum(r[name] for r in rows if r['subset']=='gain')==sum(int(r['n']) for r in src if r['error']==bin_name)
    save_summary(rows,frames,flags=FLAGS,f_tangent=TF,f_fisheye=FC)
if __name__=='__main__':
    run()
