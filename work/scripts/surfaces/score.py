"""Per-frame paired comparisons on a fixed environment mask; truth never reaches the renderer."""
from products import *
from numba import njit
pin(here/'score.py')
source_names=['all','common','edge','far','moving','bridge','shore','water','vegetation','buildings','sidewalk','road','traffic','markings','tag23']
source_cols='n covered lost changed better worse abs_sum over20 over50 fixed20 broken20'.split()
@njit
def source_stats(gt,d,a,lab,who,edge,fixed,moving,turn):
    result=np.zeros((15,11),np.float64)
    for i in range(gt.size):
        r=gt[i]
        if not .25<r<=120:continue
        tag=lab[i]
        g=5 if tag==26 else 8 if tag==9 else 9 if tag==3 else 10 if tag==2 else 11 if tag==1 else 12 if tag in (14,15) else 13 if tag==24 else 14 if tag==23 else -1
        zone=6 if who[i]==49834 else 7 if who[i]==49836 else -1
        x=abs((d[i]-r)/r)
        y=abs((a[i]-r)/r)
        for j in (0,1 if fixed[i] else -1,2 if edge[i] else -1,3 if r>=20 else -1,4 if moving[i] else -1,g,zone if turn and tag==23 else -1):
            if j<0:continue
            row=result[j]
            row[0]+=1
            row[1]+=d[i]>0
            row[2]+=d[i]<=0 and a[i]>0
            if d[i]<=0:continue
            row[3]+=d[i]!=a[i]
            row[4]+=x<y
            row[5]+=x>y
            row[6]+=x
            row[7]+=x>.2
            row[8]+=x>.5
            row[9]+=y>.2 and x<=.2
            row[10]+=y<=.2 and x>.2
    return result

group_names='environment vegetation buildings bridge sidewalk road traffic markings fence rail posts other tag23 shore water shore_box water_box'.split()
idx=np.full(256,11,np.int64)
for tag,group in {9:1,3:2,26:3,2:4,1:5,14:6,15:6,24:7,5:8,28:9,6:10,23:12}.items():idx[tag]=group
fields='n holes wrong correct strict same history leak gain loss strict_gain strict_loss gainA lossA strict_gainA strict_lossA gainS lossS strict_gainS strict_lossS both error_sum closer farther rgb_change coverage_plus coverage_minus'.split()
@njit
def tally(cls,sub,roi,valid,has,good,strict,same,hist,leak,error,bh,bg,bs,be,ag,ast,sg,ss,change):
    out=np.zeros((17,27),np.int64)
    for i in range(valid.size):
        if not valid[i]:continue
        m=has[i];g=good[i];s=strict[i]
        for k in (0,cls[i],sub[i],roi[i]):
            if k<0:continue
            c=out[k]
            c[0]+=1
            c[1]+=not m
            c[2]+=m and not g
            c[3]+=g
            c[4]+=s
            c[5]+=same[i]
            c[6]+=hist[i]
            c[7]+=leak[i]
            c[8]+=g and not bg[i]
            c[9]+=not g and bg[i]
            c[10]+=s and not bs[i]
            c[11]+=not s and bs[i]
            c[12]+=g and not ag[i]
            c[13]+=not g and ag[i]
            c[14]+=s and not ast[i]
            c[15]+=not s and ast[i]
            c[16]+=g and not sg[i]
            c[17]+=not g and sg[i]
            c[18]+=s and not ss[i]
            c[19]+=not s and ss[i]
            if m and bh[i]:
                c[20]+=1
                c[21]+=error[i]
                c[22]+=be[i]-error[i]>45
                c[23]+=error[i]-be[i]>45
            c[24]+=change[i]>45
            c[25]+=m and not bh[i]
            c[26]+=not m and bh[i]
    return out

lookup=np.broadcast_to(np.arange(65536,dtype='i4'),(32,65536)).copy()
if not TURN:
    lookup.fill(-1)
    d=PRIOR/'review/visibility_8m'
    for row in meta(old(d/'registration.json'))['mapping']+meta(old(d/'matches.json'))['extra']:
        lookup[row['tag'],row['replay']]=row['source']
poses=np.load(old(PRIOR/'study/native5/pose.npy')).astype('d')
grid=grid_for(RIG_DATA).reshape(-1,3)
cats=np.empty((N,4*PIX),'B')
objs=np.empty((N,4*PIX),'uint16')
frozen_csv={(int(r['t']),r['arm'],r['group']):r for r in rows('frames.csv')}
totals={a:np.zeros((len(source_names),len(source_cols))) for a in arms}
trajectory={}
prev=None
history=[]
marks=[]
digests=defaultdict(list)
Y,X=np.indices((480,832))
for t in range(N):
    lab,obj,edge,fix=audit(t,'tag','obj','edge','common')
    cats[t],objs[t]=lab.ravel(),obj.ravel()
    motion=np.isin(obj,[q for q in REF['source_actors'][1:] if q is not None])&np.isin(lab,[14,15])
    gt=dist(PRIOR,t)
    a=src.get(t)
    pin(file_at(data/'sweep',t),sweep['frames'][t]['sha'])
    for arm in arms:
        d=apply(a.copy(),data/'sweep',sweep,t,arm)
        assert np.array_equal(a>0,d>0) and sha(d)==traces[arm][t]['raw']
        totals[arm]+=source_stats(*[v.ravel() for v in (gt,d,a,lab,obj,edge,fix,motion)],TURN)
    current=truth(t)
    im0,z0,who,tag,ego=current
    valid=(z0>.25)&(z0<=120)&~ego
    expected=lookup[tag,who]
    cls=idx[tag]
    sub=np.full_like(cls,-1)
    roi=np.full_like(cls,-1)
    if TURN:
        sub[(who==49834)&(tag==23)]=13
        sub[(who==49836)&(tag==23)]=14
        if 79<=t<=81:
            roi[(X>=704)&(X<=767)&(Y>=196)&(Y<=220)&(tag==23)]=15
            roi[(X>=726)&(X<=780)&(Y>=285)&(Y<=310)&(tag==23)]=16
    if prev is not None:
        i,j=temporal(t,grid,VIEW[:3,3],poses,VIEW[:3,:3]@K.T,prev,current)
    images={'A':reference(t)}
    for arm in arms:images.update(products(t,arm))
    results={}
    for name,(im,z,k,h) in images.items():
        assert k.min()>=-1 and k.max()<4*PIX and h.max()<=min(50,t) and np.isfinite(z).all()
        dt=t-h.astype('i')
        src_tag=cats[dt,k]
        has=k>=0
        good=valid&has&(z>0)&(src_tag==tag)&(abs(z-z0)<=np.maximum(.20,.02*z0))
        if name=='A':np.testing.assert_array_equal(good,states(t)[0]==3)
        same=good&(expected==objs[dt,k])
        error=cv.absdiff(im,im0).sum(-1,dtype=np.int32)
        strict=same&(error<=45)
        hist=valid&has&(h>0)
        leak=hist&((src_tag==14)|(src_tag==15))&(tag!=14)&(tag!=15)
        results[name]=(has,good,strict,same,hist,leak,error)
        digests[name].append(sha(im))
        item=dict(t=t,arm=name,pairs=0,flip=0,coverage_flip=0,color_pairs=0,color_abs=0)
        if prev is not None:
            ph,pg,pi=trajectory[name]
            both=ph.flat[i]&has.flat[j]
            item.update(pairs=len(i),flip=int((pg.flat[i]!=good.flat[j]).sum()),coverage_flip=int((ph.flat[i]!=has.flat[j]).sum()),
                  color_pairs=int(both.sum()),color_abs=int(cv.absdiff(pi.reshape(-1,3)[i],im.reshape(-1,3)[j])[both].sum()))
        trajectory[name]=has,good,im
        history.append(item)
    b=results['base']
    for name,row in results.items():
        simple=name.split('_')[0]
        changed=cv.absdiff(images[name][0],images['base'][0]).sum(-1,dtype=np.int32)
        groups=tally(*[x.ravel() for x in (cls,sub,roi,valid,*row,*b[:3],b[-1],*results['A'][1:3],*results[simple][1:3],changed)])
        for g,stat in zip(group_names,groups):
            q=dict(zip(fields,stat))
            assert q['correct']+q['holes']+q['wrong']==q['n']
            if name in ('base','A') and g in group_names[:13]:
                original=frozen_csv[t,'mixlocal' if name=='base' else 'A_verify',g]
                assert all(q[k]==int(original[k]) for k in ('n','holes','wrong','correct','strict','same','history')),(t,name,g,q,original)
            if g=='environment' or stat[0]:
                marks.append(dict(t=t,arm=name,group=g,**q))
    prev=current
sources=[]
old_src={r['group']:r for r in rows('source.csv') if r['arm']=='mixlocal'}
for arm in arms:
    for g,counts in zip(source_names,totals[arm]):
        row={k:float(v) if k.endswith('sum') else int(v) for k,v in zip(source_cols,counts)}
        if arm=='base' and g in old_src:
            assert all(abs(row[k]-float(old_src[g][k]))<1e-4 for k in ('n','covered','abs_sum','over20','over50')),(g,row,old_src[g])
        sources.append(dict(arm=arm,group=g,**row))
for name,records in [('frames.csv',marks),('temporal.csv',history),('source.csv',sources)]:
    csv_out(name,records)
save(OUT/'rgb.json',dict(digests))
finish_phase()
