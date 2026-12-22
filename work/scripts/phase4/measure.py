"""Descriptive statistics for frozen native rays and paired 8 m target pixels."""
from collections import Counter
import json
from numba import njit
from inputs import *

names=['unused']
def groups(prefix,options):
    start=len(names)
    names.extend(prefix+'/'+v for v in options.split())
    return start

ALL=groups('all','valid')
D=groups('m','0.25-5 5-10 10-20 20-40 40-80 80-120')
F=groups('range','near20 far20')
E=groups('edge','no yes')
X=groups('joint','near_plain near_edge far_plain far_edge')
C=groups('tag',' '.join(map(str,range(32))))
M=groups('motion','fixed_class ego moving unknown')
O=groups('actor','ego truck red lead silver other_vehicle')
L=groups('lens','front rear left right')
R=groups('radius','0-.33 .33-.67 .67-.9 .9-1')
S=groups('tangent','interior switch_3px border_3px no_main')
T=groups('gray_sd','0-4 4-16 16+')
H=groups('bright_neutral','no yes')
V=groups('other_view','outside unconfirmed supported')
Q=groups('J_score','absent <=.1 .1-.2 .2-.4 .4-.6 .6-.8 .8+')
B=groups('P_source','missing J single polar')
G=groups('plane','no yes')
Z=groups('P_error','missing <=2% 2-5% 5-10% 10-20% 20-50% >50%')
W=groups('surface','other tag23_49834 tag23_49836 tag23_other')
Y=groups('distance_edge',' '.join(str(k)+'_'+j for k in range(6) for j in ('plain','edge')))
U=groups('phase','first ramp steady')
J=groups('J_gate','no_tangent low_score out_of_range accepted')
KIND=groups('type','external_moving nonvehicle vehicle_class')
INVALID=groups("aux","no_valid_gt")
NAMES=len(names)
DIM=21
assert NAMES<256
def fixed(index):
    sub=index%(294*504)
    x,y=sub%504,sub//504
    tang=(index//(294*504)).astype('f')
    seam=np.stack([cv.dilate(f,np.ones((7,7),'B'))!=cv.erode(f,np.ones((7,7),'B')) for f in tang])
    cut=np.select([index<0,(x<3)|(x>=501)|(y<3)|(y>=291),seam],[3,2,1],0)
    y,x=np.mgrid[:768,:768]
    radius=np.hypot(x-383.5,y-383.5)/384
    rad=np.digitize(radius,[.33,.67,.9]).astype('B')
    return cut.astype('B').ravel(),rad.ravel()


@njit(inline='always')
def bucket(score):
    return 0 if score<0 else 1 if score<=np.float32(.1) else 2 if score<.2 else 3 if score<.4 else 4 if score<.6 else 5 if score<.8 else 6


@njit
def classify(t,g,p,tag,inst,edge,branch,ground,texture,hl,cov,conf,raw,actors,moving,cut,rad,turn):
    keys=np.zeros((len(g),DIM),np.uint8)
    for i in range(len(g)):
        v=g[i]
        if not .25<v<=120:
            keys[i,0]=INVALID
            continue
        c=tag[i]
        assert c<32
        vehicle=c==14 or c==15
        oid=inst[i]
        actor=5
        motion=0 if (1<=c<=11 or c==20 or 23<=c<=28) else 3
        if vehicle:
            motion=3
            for j in range(len(actors)):
                if oid==actors[j]:
                    actor=(0 if j==0 else (3 if j==1 else 4 if j==3 else 1)) if turn else j
                    motion=1 if j==0 else 2 if moving[j] else 3
        db=0 if v<5 else 1 if v<10 else 2 if v<20 else 3 if v<40 else 4 if v<80 else 5
        e=int(edge[i])
        far=int(v>=20)
        diff=abs((p[i]-v)/v)
        err=0 if p[i]<=0 else 1 if diff<=.02 else 2 if diff<=.05 else 3 if diff<=.1 else 4 if diff<=.2 else 5 if diff<=.5 else 6
        gate=0 if conf[i]<0 else 1 if conf[i]<=np.float32(.1) else 2 if not .25<raw[i]<=120 else 3
        assert (gate==3)==(branch[i]==1)
        surface=0 if c!=23 else 1 if turn and oid==49834 else 2 if turn and oid==49836 else 3
        row=keys[i]
        row[0]=ALL
        row[1]=D+db
        row[2]=F+far
        row[3]=E+e
        row[4]=X+far*2+e
        row[5]=C+c
        row[6]=M+motion
        row[7]=O+actor if vehicle else 0
        row[8]=L+i//PIX
        row[9]=R+rad[i%PIX]
        row[10]=S+cut[i]
        row[11]=T+texture[i]
        row[12]=H+int(hl[i])
        row[13]=V+cov[i]
        row[14]=Q+bucket(conf[i])
        row[15]=B+branch[i]
        row[16]=G+int(ground[i])
        row[17]=Z+err
        row[18]=W+surface
        row[19]=Y+db*2+e
        row[20]=U+(0 if t==0 else 1 if t<6 else 2)
    return keys


# Relative bins are .0005 through 2. Above that, use .01 through 10 and 1 thereafter.
@njit(inline='always')
def add(stats,hist,k,g,p):
    s=stats[k]
    s[0]+=1
    if p<=0:
        return
    delta=float(p)-float(g)
    rel=delta/g
    e=abs(rel)
    s[1]+=1
    s[2]+=e
    s[3]+=abs(delta)
    s[4]+=rel
    s[5]+=delta
    s[6]+=int(rel<0)
    s[7]+=int(rel>0)
    s[8]+=int(e<.1)
    s[9]+=int(e>.2)
    s[10]+=int(e>.5)
    s[11]+=int(rel<-.2)
    s[12]+=int(rel>.2)
    s[13]+=int(e<=.02)
    s[14]+=int(rel<-.5)
    s[15]+=int(rel>.5)
    h=int(2000*e) if e<2 else 4000+int((e-2)*100) if e<10 else min(5399,4800+int(e-10))
    hist[k,h]+=1


@njit
def accumulate(keys,g,p,raw,accepted,common,score,stats,hist,flips):
    for i in range(len(g)):
        row=keys[i]
        if row[0]!=ALL:
            continue
        truth=g[i]
        pred=p[i]
        j=raw[i]
        for k in row:
            if k==0:
                continue
            add(stats[0],hist[0],k,truth,pred)
            if common[i]:
                add(stats[1],hist[1],k,truth,pred)
                add(stats[2],hist[2],k,truth,j)
                a,b=abs((j-truth)/truth),abs((pred-truth)/truth)
                s=flips[k]
                s[0]+=int(a<.1 and b>=.1)
                s[1]+=int(a>=.1 and b<.1)
                s[2]+=int(b>a)
                s[3]+=int(b<a)
                s[4]+=int(pred!=j)
                s[5]+=int(a<=.2 and b>.2)
                s[6]+=int(a>.2 and b<=.2)
        # Scores prior to acceptance: finite positive metric J before threshold/range gate.
        for k in (row[0],row[14],row[15],row[3],row[2],row[5],row[4],row[13]):
            add(stats[3],hist[3],k,truth,j)
            add(stats[4],hist[4],k,truth,j if accepted[i] else 0)
        gate=J+(0 if score[i]<0 else 1 if score[i]<=np.float32(.1) else 3 if accepted[i] else 2)
        for k in (gate,KIND+(2 if row[7]!=0 else 1),KIND if row[6]==M+2 else 0):
            if k==0:
                continue
            add(stats[0],hist[0],k,truth,pred)
            add(stats[3],hist[3],k,truth,j)
            add(stats[4],hist[4],k,truth,j if accepted[i] else 0)
            if common[i]:
                add(stats[1],hist[1],k,truth,pred)
                add(stats[2],hist[2],k,truth,j)
                a,b=abs((j-truth)/truth),abs((pred-truth)/truth)
                flips[k,0]+=int(a<.1 and b>=.1)
                flips[k,1]+=int(a>=.1 and b<.1)
                flips[k,2]+=int(b>a)
                flips[k,3]+=int(b<a)
                flips[k,4]+=int(pred!=j)
                flips[k,5]+=int(a<=.2 and b>.2)
                flips[k,6]+=int(a>.2 and b<=.2)


def rows(stats,hists):
    def quant(h,n,f):
        if not n:
            return None
        i=int(h.searchsorted(np.ceil(n*f)))
        return i/2000 if i<4000 else 2+(i-4000)/100 if i<4800 else 10+(i-4800)
    for scope,arr,hh in zip(['native_P','common_P','common_J','ungated_J','accepted_J'],stats,hists):
        for name,s,h in zip(names,arr,hh):
            n=int(s[1])
            if not s[0]:
                continue
            assert h.sum()==n
            c=h.cumsum()
            def rate(v):
                return float(v/n) if n else None
            yield dict(scope=scope,group=name,valid=int(s[0]),n=n,missing=int(s[0]-n),coverage=n/s[0],
                absrel=rate(s[2]),mae_m=rate(s[3]),bias_rel=rate(s[4]),bias_m=rate(s[5]),
                near=int(s[6]),far=int(s[7]),under10=rate(s[8]),over20=int(s[9]),over50=int(s[10]),
                rate20=rate(s[9]),rate50=rate(s[10]),near20=int(s[11]),far20=int(s[12]),within2=rate(s[13]),
                near50=int(s[14]),far50=int(s[15]),**{f'p{q}':quant(c,n,q/100) for q in (50,90,95,99)})


# Each target exposure is counted once per branch. Keys use the actual historical source frame.
@njit
def link(t,owners,ages,zs,zone,labels,z_ok,source_tags,pred,vec,mount,poses,eye,intr):
    result=np.zeros((2,len(zone)),np.uint8)
    shift=np.zeros(len(zone),np.float32)
    for b in range(2):
        for f in range(len(zone)):
            if not zone[f]:
                continue
            k=owners[b,f]
            if k<0:
                continue
            state=1
            dt=ages[b,f]
            h=(t-dt)%51
            if zs[b,f]<=0:
                state=2
            elif source_tags[h,k]==labels[f] and z_ok[b,f]:
                state=3
            result[b,f]=state
            if b!=1 or state!=3:
                continue
            # Same frozen visual poses. A point offset is diagnostic only, including for face owners.
            r=pred[h,k]
            if r<=0:
                shift[f]=-1
                continue
            xyz=mount[k//PIX,:3,3]+vec[k]*r
            mat=poses[dt]
            x=mat[0,0]*xyz[0]+mat[0,1]*xyz[1]+mat[0,2]*xyz[2]+mat[0,3]-eye[0]
            y=mat[1,0]*xyz[0]+mat[1,1]*xyz[1]+mat[1,2]*xyz[2]+mat[1,3]-eye[1]
            z=mat[2,0]*xyz[0]+mat[2,1]*xyz[1]+mat[2,2]*xyz[2]+mat[2,3]-eye[2]
            d=x*intr[0,2]+y*intr[1,2]+z*intr[2,2]
            if d<=.1:
                shift[f]=-2
                continue
            u=(x*intr[0,0]+y*intr[1,0]+z*intr[2,0])/d
            v=(x*intr[0,1]+y*intr[1,1]+z*intr[2,1])/d
            shift[f]=-3 if not (-.5<=u<831.5 and -.5<=v<479.5) else ((u-f%832)**2+(v-f//832)**2)**.5
    return result,shift


LINK='used correct wrong direction history other_ok both_ok other_empty wrong_other_ok empty_other_ok gain_status_drop gain_status_ego gain_status_body gain_status_stale gain_status_shadow gain_status_other gain_no_pred gain_outside gain_shift5 gain_close gain_mid'.split()


@njit
def summarize(t,keys,ages,states,shift,status,ring,sums,zone):
    for b in range(2):
        for i in range(len(zone)):
            if not zone[i] or keys[b,i]<0:
                continue
            dt=ages[b,i]
            row=ring[(t-dt)%51,keys[b,i]]
            own=states[b,i]
            alt=states[1-b,i]
            for k in row:
                if k==0:
                    continue
                a=sums[b,k]
                a[0]+=1
                a[1]+=int(own==3)
                a[2]+=int(own==1)
                a[3]+=int(own==2)
                a[4]+=int(dt>0)
                a[5]+=int(alt==3)
                a[6]+=int(own==3 and alt==3)
                a[7]+=int(alt==0)
                a[8]+=int(own==1 and alt==3)
                a[9]+=int(own==3 and alt==0)
                if b==1 and own==3 and alt!=3:
                    d=shift[i]
                    a[16 if d==-1 else 17 if d<0 else 18 if d>5 else 19 if d<=2 else 20]+=1
                    if alt==0:
                        mark=status[i]
                        a[10 if mark==1 else 11 if mark==2 else 12 if mark==3 else 13 if mark==7 else 14 if mark==9 else 15]+=1


def main():
    meta0=meta(AUDIT/'frozen.json')
    assert digest(AUDIT/'inputs.json')==meta0['inputs'] and digest(AUDIT/'tables.npz')==meta0['tables']
    source=meta(AUDIT/'inputs.json')
    actors=np.array([i if i is not None else -1 for i in source['actor_ids']])
    moving=np.min(source['speed'],axis=0)>.1
    with np.load(AUDIT/'tables.npz') as f:
        cut,rad=fixed(f['index'])
        vec=f['vec'].reshape(-1,3)
    stats=np.zeros((5,NAMES,16),'d')
    hist=np.zeros((5,NAMES,5400),'i8')
    flips=np.zeros((NAMES,7),'i8')
    links=np.zeros((2,NAMES,len(LINK)),'i8')
    ring=np.zeros((51,4*PIX,DIM),'B')
    gt=np.zeros((51,4*PIX),'f')
    source_tags=np.zeros(gt.shape,'B')
    p=np.zeros_like(gt)
    poses=np.load(PAIR/'study/native5/pose.npy').astype('d')
    by_target=Counter()
    series=[]
    maps=np.zeros((4,768,768,4),'f')
    for t in range(N):
        h=t%51
        path=file_at(AUDIT,t)
        assert digest(path)==meta0['frames'][t]['sha256']
        with np.load(path) as a:
            f={k:a[k].ravel() for k in a.files}
        gt[h]=distance(PRIOR,t).ravel()
        p[h]=distance(PAIR,t).ravel()
        score=f['score'].astype('f')
        ring[h]=classify(t,gt[h],p[h],f['tag'],f['obj'],f['edge'],f['src'],f['ground'],f['texture'],f['highlight'],
                         f['cov'],score,f['before'],actors,moving,cut,rad,TURN)
        raw=f['before']
        assert np.isfinite(raw).all()
        accumulate(ring[h],gt[h],p[h],raw,f['src']==1,f['common'],score,stats,hist,flips)
        source_tags[h]=f["tag"]
        valid=ring[h,:,0]==ALL
        ok=valid&(p[h]>0)
        err=abs(p[h]-gt[h])/np.maximum(gt[h],.25)
        maps+=np.stack([valid,ok,ok&(err>.2),ok&(err>.5)],axis=-1).reshape(maps.shape)
        _,depth,ids,tag,ego=target(t)
        zone=(depth>.25)&(depth<=120)&~ego
        rec=[]
        for root in AB:
            with np.load(file_at(root/'provenance',t)) as z:
                rec.append([z[k].ravel() for k in ('owner','age','z')])
        keys,ages,zs=[np.stack(a) for a in zip(*rec)]
        with np.load(file_at(PAIR/'lateral',t)) as lat:
            status=lat['status'].ravel()
        tx=np.linalg.inv(poses[t])@poses[t-np.arange(min(t,50)+1)]
        states,shift=link(t,keys,ages,zs,zone.ravel(),tag.ravel(),
                          abs(zs-depth.ravel())<=np.maximum(.2,.02*depth.ravel()),source_tags,p,vec,
                          RIG_DATA['mounts'],tx,VIEW[:3,3],VIEW[:3,:3]@K.T)
        # The source tag must remain available even when a direction has no GT in range.
        summarize(t,keys,ages,states,shift,status,ring,links,zone.ravel())
        a,b=states.reshape(2,480,832)
        np.savez(file_at(OUT,t),a=a,b=b,shift=shift.reshape(480,832))
        pairs=(a*4+b)
        areas={'environment':zone,'traffic':zone&np.isin(tag,[14,15])}
        for c in np.unique(tag[zone]):
            areas['tag/'+str(c)]=zone&(tag==c)
        if TURN:
            for obj in [49834,49836]:
                areas['tag23/'+str(obj)]=zone&(tag==23)&(ids==obj)
        for title,m in areas.items():
            for k,n in enumerate(np.bincount(pairs[m],minlength=16)):
                by_target[title,k]+=int(n)
        series.append(dict(t=t,valid=int(valid.sum()),covered=int(ok.sum()),over20=int((ok&(err>.2)).sum()),
            over50=int((ok&(err>.5)).sum()),absrel=float(err[ok].mean()),gain=int(((a!=3)&(b==3)).sum()),
            loss=int(((a==3)&(b!=3)).sum()),sha256=digest(file_at(OUT,t))))
    target_rows=[]
    for group in sorted(set(g for g,k in by_target)):
        matrix=np.array([by_target[group,i] for i in range(16)]).reshape(4,4)
        ar,br=matrix.sum(1),matrix.sum(0)
        target_rows.append(dict(group=group,n=int(matrix.sum()),A_ok=int(ar[3]),B_ok=int(br[3]),
            gain=int(br[3]-matrix[3,3]),loss=int(ar[3]-matrix[3,3]),net=int(br[3]-ar[3]),
            A_holes=int(ar[0]),B_holes=int(br[0]),**{f'A{i}B{j}':int(matrix[i,j]) for i in range(4) for j in range(4)}))
    csv_out('target.csv',target_rows)
    csv_out('source.csv',list(rows(stats,hist)))
    csv_out('links.csv',[dict(branch=arm,group=name,**dict(zip(LINK,r.tolist()))) for arm,arr in zip('AB',links)
                         for name,r in zip(names,arr) if r[0]])
    csv_out('plane.csv',[dict(group=name,**dict(zip(['lost10','won10','worse','better','changed','new20','fixed20'],r.tolist())))
                        for name,r in zip(names,flips) if r[4]])
    np.save(OUT/'maps.npy',maps)
    for row in target_rows:
        key=row['group']
        if key not in ('environment','traffic'):
            continue
        for arm,name in zip('AB',['visual','reference_depth']):
            ref=meta0['follow'][name]
            assert row['n']==ref[key+'/n'] and row[arm+'_ok']==ref[key+'/correct'] and row[arm+'_holes']==ref[key+'/unknown'],(row,name,ref)
    assert stats[1,ALL,1]==meta0['count']['common'] and stats[0,ALL,0]==sum(r['valid'] for r in meta0['frames'])
    assert stats[0,ALL,1]==sum(r['covered'] for r in meta0['frames'])
    save(OUT/'results.json',dict(audit=digest(AUDIT/'frozen.json'),code=script_hashes(),frames=series,
        files={p.name:digest(p) for p in sorted(OUT.glob('*')) if p.is_file() and p.suffix in ('.npy','.csv')}))
    print('PASS',ROUTE,'valid, covered',stats[0,ALL,:2], 'common', stats[1,ALL,1])


if __name__=='__main__':
    main()
