"""Posterior only. Frozen source intersection, endpoint, provenance and predeclared 4.3 subsets."""
from frozen import *
from night_media import rebuild,require
from numba import njit
import os,csv
here=Path(__file__).parent
for k in ['score.py','score.sh']:
    pin(here/k)
arm=os.environ['ARM']
path=RUN/os.environ['EXP']/ROUTE
record=path/arm/'data'
origin=arm.split('_')[0]
source=PAIR if origin=='A' else SWAP if origin=='B' else path/origin/'data'
check=meta(pin(record/'lateral/frozen.json'))
assert check['visual'] and check['compact']==2 and check['lookahead']==0
assert len(check['frames'])==N
if '_' in arm:
    assert meta(pin(record/'lateral/switch.json'))['result']==digest(record/'lateral/frozen.json')
prior=meta(pin(ROOT/'reports/phase4/observability/receipt.json'))
protocol=meta(pin(ROOT/'work/scripts/observability/protocol.json',prior['code']['protocol.json']))
groups=list(protocol['order'])
NG=len(groups)
category=np.full(256,groups.index('other'),'B')
for i,labels in enumerate(protocol['order'].values()):
    if labels:
        category[labels]=i
obs=RUN/'phase4_3a'/ROUTE
fl={}
for name in ['reach','pairs']:
    d=obs/name
    data=prior['results'][str(d.relative_to(ROOT))]
    tr=meta(pin(d/'trace.json',data['trace']))
    fl[name]={k:1<<i for i,k in enumerate(tr['flags'])}
    for k,h in data['outputs'].items():
        pin(d/k,h)
reach={}
pairs={}
for g in groups:
    if (obs/'reach'/(g+'.npy')).exists():
        reach[g]=np.load(obs/'reach'/(g+'.npy'),mmap_mode='r')
    if (obs/'pairs'/(g+'.npz')).exists():
        with np.load(obs/'pairs'/(g+'.npz')) as f:
            pairs[g]=f['bits']

@njit
def source_count(x,y,gt,tag,edge,moving,fixed,group,sky,raw):
    # All valid, same covered subset, plus transitions in coverage and error.
    out=np.zeros((NG+6,17),'d')
    for i in range(len(x)):
        v=gt[i]
        if not .25<v<=120:
            continue
        a,b=x[i],y[i]
        ma,mb=a>0,b>0
        ea,eb=abs((a-v)/v),abs((b-v)/v)
        for j in (0,1 if fixed[i] else -1,2 if edge[i] else -1,3 if v>=20 else -1,
                  4 if moving[i] else -1,5 if sky[i] else -1,6+int(group[tag[i]])):
            if j<0:
                continue
            out[j,0]+=1
            out[j,1]+=ma
            out[j,2]+=mb
            out[j,3]+=ma and not mb
            out[j,4]+=mb and not ma
            out[j,5]+=ma and mb
            if ma and mb:
                out[j,6]+=ea
                out[j,7]+=eb
                out[j,8]+=ea>.2
                out[j,9]+=eb>.2
                out[j,10]+=ea>.05 and eb<=.05
                out[j,11]+=eb>.05 and ea<=.05
            if mb:
                out[j,12]+=eb
                out[j,13]+=eb>.2
                out[j,14]+=eb>.5
            out[j,15]+=ma and a!=b
            out[j,16]+=raw[i]>0 and abs((raw[i]-v)/v)<=.05 and (not mb or eb>.05)
    return out


def measure():
    manifest0=require(source)
    pose=pin(source/'study/native5/pose.npy')
    native=meta(pin(source/'study/native5/frozen.json'))
    assert native['pose']==digest(pose)
    for name,h in manifest0.items():
        pin(source/'study'/name/'frozen.json',h)
    rgbraw=np.stack([rgb(t).reshape(-1,3) for t in range(N)])
    with np.load(PREV/'audit/tables.npz') as data:
        vec=data['vec']
        ids=data['wide']
        sky=(data['index']<0)&(ids>=0)&((ids//(504*294))%2==0)&(vec[...,2]>0)
    tagbank=np.empty((N,4*PIX),'B')
    previous=None
    poses=np.load(old(PRIOR/'study/native5/pose.npy')).astype('d')
    grid=grid_for(RIG_DATA).reshape(-1,3)
    start=Counter()
    start2=Counter()
    video={}
    src=None
    all_frames=[]
    stream=[]
    sample=[40,41,42,64,65,66] if not TURN else [31,32,33,47,48,49,79,80,81]
    for t in range(N):
        with np.load(pin(file_at(record/'lateral',t),check['frames'][t])) as delta:
            _,(im,z,key,age)=rebuild(source,t,RIG_DATA,VIEW,vec,rgbraw,delta)
            status=delta['status']
        if t in sample:
            assert cv.imwrite(str(OUT/f'{t:03d}.png'),im)
            video[t]=digest(OUT/f'{t:03d}.png')
        dep=dist(PRIOR,t).ravel()
        p=dist(PAIR,t).ravel()
        q=np.load(source/f'distance/{t:03d}.npy',mmap_mode='r').ravel()
        lab,obj,edge,fixed,before=audit(t,'tag','obj','edge','common','before')
        tagbank[t]=lab.ravel()
        moving=np.isin(obj,[a for a in REF['source_actors'][1:] if a is not None])&np.isin(lab,[14,15])
        sub=source_count(p,q,dep,lab.ravel(),edge.ravel(),moving.ravel(),fixed.ravel(),category,sky.ravel(),before.ravel())
        src=sub if src is None else src+sub
        gt=truth(t)
        rgb0,d,who,tag,ego=gt
        valid=(d>.25)&(d<=120)&~ego
        actual=tagbank[t-age.astype('i4'),key]
        keep=(key>=0)&valid
        passed=keep&(actual==tag)&(abs(z-d)<=np.maximum(.2,.02*d))
        state=np.select([~keep,z<=0,passed],[0,2,3],1).astype('B')
        a,b=states(t)
        if arm=='A_verify':
            np.testing.assert_array_equal(a,state)
            for u,v in zip(provenance(0,t),(key,age,z)):
                np.testing.assert_array_equal(u,v)
        assert ((state==3)==passed).all()
        fit=np.flatnonzero(valid.ravel())
        cls=category[tag.ravel()[fit]]
        base=a.ravel()[fit]
        other=b.ravel()[fit]
        curr=state.ravel()[fit]
        appear=np.zeros(len(fit),'uint16')
        proof=np.zeros(len(fit),'uint32')
        for j,g in enumerate(groups):
            sel=np.flatnonzero(cls==j)
            if not len(sel):
                continue
            n=len(sel)
            appear[sel]=reach[g][start[g]:start[g]+n]
            start[g]+=n
            idx=sel[other[sel]==3]
            if len(idx):
                proof[idx]=pairs[g][start2[g]:start2[g]+len(idx)]
                start2[g]+=len(idx)
        f=lambda k:(proof&fl['pairs'][k])!=0
        flag=lambda k:(appear&fl['reach'][k])!=0
        plus=(base!=3)&(other==3)
        err=f('missing')|f('mid')|f('severe')
        subsets=dict(environment=np.ones(len(fit),bool),P_endpoint=flag('p_rgb')&(base!=3),
            P_wrong=flag('p_rgb')&(base!=3)&(base!=0),bank=plus&f('native_good')&~f('main_pair'),
            alt=plus&f('other_age_good')&~f('native_good'),strong_error=plus&f('one_px')&err,
            strong_distinct=plus&f('distinctive')&err,plane=plus&f('aligned')&f('pre_good_lost')&f('plane'),
            gate=plus&f('aligned')&f('pre_good_lost')&f('score_rejected'),
            blocked=flag('blocked')|flag('outside'),B_gains=plus)
        for j,g in enumerate(groups):
            subsets[g]=cls==j
        for g in ['vegetation','buildings','sidewalk','bridge']:
            for k in ['P_endpoint','bank','alt','strong_error','plane','gate']:
                subsets[g+'_'+k]=subsets[g]&subsets[k]
        out=curr==3
        good=base==3
        changed=out!=good
        behind=((z-d)>(.15+.01*d)).ravel()[fit]&(curr>0)
        history=(age.ravel()[fit]>0)&(curr>0)
        stats=np.zeros((len(groups),16),'i8')
        joint=(base*4+curr)
        stats[:]=np.bincount(16*cls.astype(int)+joint,minlength=16*len(groups)).reshape(-1,16)
        for i,(g,mask) in enumerate(subsets.items()):
            table=stats[groups.index(g)] if g in groups else np.bincount(joint[mask],minlength=16)
            matrix=table.reshape(4,4)
            n=table.sum()
            hit=matrix[:,3].sum()
            a0=matrix[3].sum()
            row=dict(t=t,group=g,n=n,A=a0,correct=hit,gain=hit-table[15],loss=a0-table[15],net=hit-a0,
                holes=matrix[:,0].sum(),wrong=matrix[:,1:3].sum(),wrong_to_ok=table[7]+table[11],
                hole_to_ok=table[3],lost_empty=table[12],lost_wrong=table[13]+table[14],
                behind=np.count_nonzero(behind&mask),history=np.count_nonzero(history&mask))
            all_frames.append(row)
        stats=dict(t=t,vehicle_leak=int((keep&(age>0)&np.isin(actual,[14,15])&~np.isin(tag,[14,15])).sum()),
            correct_diff=int(cv.absdiff(im,rgb0)[passed].sum()),pairs=0,flip=0,coverage_flip=0,
            color_pairs=0,color_abs=0,red=0)
        if TURN and t in (47,48):
            c=im[200:300,311:620].astype('i')
            stats['red']=int(((tag[200:300,311:620]==1)&(c[:,:,2]>1.42*c[:,:,1])&(c[:,:,2]>60)).sum())
        if previous is not None:
            i,j=temporal(t,grid,VIEW[:3,3],poses,VIEW[:3,:3]@K.T,previous,gt)
            mask=(prev_state.flat[i]>0)&(state.flat[j]>0)
            stats.update(pairs=len(i),flip=int(((prev_state.flat[i]==3)!=(state.flat[j]==3)).sum()),
               coverage_flip=int(((prev_state.flat[i]>0)!=(state.flat[j]>0)).sum()),
               color_pairs=int(mask.sum()),color_abs=int(cv.absdiff(prev_im.reshape(-1,3)[i],im.reshape(-1,3)[j])[mask].sum()))
        stream.append(stats)
        np.savez_compressed(file_at(OUT,t),state=state,status=status)
        prev_im,prev_state,previous=im,state,gt
    assert all(start[g]==len(v) for g,v in reach.items()) and all(start2[g]==len(v) for g,v in pairs.items())
    assert src[1,0]==src[1,1]==REF['count']['common']
    source_names=['all','common','edge','far','moving','upper']+groups
    fields='n A_n covered lost new joint A_abs_sum joint_abs_sum A_over20 joint_over20 fixed5 lost5 abs_sum over20 over50 changed_original pre_good_lost'.split()
    rows=[]
    for name,count in zip(source_names,src):
        x=dict(group=name,**dict(zip(fields,count)))
        for k,v in x.items():
            if k!='group' and not k.endswith('_sum'):
                x[k]=int(v)
        rows.append(x)
    refrows={r['group']:r for r in csv.DictReader(evidence('source.csv').open()) if r['scope']=='native_P'}
    for j,k in [(0,'all/valid'),(4,'motion/moving')]:
        assert src[j,0]==int(refrows[k]['valid']) and src[j,1]==int(refrows[k]['n'])
    csv_out('source.csv',rows)
    csv_out('frames.csv',all_frames)
    csv_out('temporal.csv',stream)
    env=[x for x in all_frames if x['group']=='environment']
    print('all',arm,sum(x['net'] for x in env))
    finish(arm=arm,review=video,source=manifest0,outputs={p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file()})
if __name__=='__main__':
    measure()
