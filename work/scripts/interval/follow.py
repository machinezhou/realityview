"""Paired per-pixel comparisons of compact lossless native Follow records."""
from measure import *
from night_media import require,rebuild
from numba import njit

pin(here/'follow.py')
traces={}
native={}
lateral={}
for arm in new:
    d=base/arm
    traces[arm]=meta(pin(d/'freeze.json'))
    pin(d/'ranges.json',traces[arm]['ranges'])
    read_ranges(arm)
for arm in controls:
    j='score_'+arm
    rec=earlier(j)
    traces[arm]=meta(pin(prev/j/'trace.json',rec['trace']))
    native[arm]=PAIR if arm=='A_verify' else prev/arm/'data'
    assert require(native[arm])==traces[arm]['source']
    lateral[arm]=meta(pin(prev/arm/'data/lateral/frozen.json',rec['lateral']))['frames']
vec=np.load(PREV/'audit/tables.npz')['vec']
imgs=np.stack([rgb(t).reshape(-1,3) for t in range(N)])
lookup=np.broadcast_to(np.arange(65536,dtype='i4'),(32,65536)).copy()
if not TURN:
    lookup.fill(-1)
    d=PRIOR/'review/visibility_8m'
    for row in meta(old(d/'registration.json'))['mapping']+meta(old(d/'matches.json'))['extra']:
        tag,who,source=row['tag'],row['replay'],row['source']
        assert lookup[tag,who] in (-1,source)
        lookup[tag,who]=source
cats=np.empty((N,4*PIX),'B')
objs=np.empty((N,4*PIX),'uint16')
pose=np.load(old(PRIOR/'study/native5/pose.npy')).astype('d')
grid=grid_for(RIG_DATA).reshape(-1,3)
groups=['environment','vegetation','buildings','bridge','sidewalk','traffic','road','markings','posts','tag23','other','fence','rail']
idx=np.full(256,groups.index('other'),'B')
for tag,name in {9:'vegetation',3:'buildings',26:'bridge',2:'sidewalk',14:'traffic',15:'traffic',1:'road',24:'markings',6:'posts',23:'tag23',5:'fence',28:'rail'}.items():
    idx[tag]=groups.index(name)
def load_result(arm,t):
    if arm in controls:
        with np.load(pin(file_at(prev/arm/'data/lateral',t),lateral[arm][t])) as delta:
            _,(im,z,k,age)=rebuild(native[arm],t,RIG_DATA,VIEW,vec,imgs,delta)
            return im,z,k,age
    with np.load(pin(file_at(base/arm,t),traces[arm]['frames'][t])) as f:
        def array(name,tp):
            return f[name].T.copy().view(tp).reshape(480,832)
        return f['color'],array('depth','f'),array('owner','i'),f['age']

@njit
def stats(cls,valid,keep,geom,same,strict,hist,err,old,orig,before,prior,anchor):
    out=np.zeros((13,19),np.int64)
    for i in range(len(cls)):
        if not valid[i]:
            continue
        y=cls[i]
        a,b,c=geom[i],same[i],strict[i]
        out[y,0]+=1
        out[y,1]+=not keep[i]
        out[y,2]+=a
        out[y,3]+=a and not old[i]
        out[y,4]+=not a and old[i]
        out[y,5]+=b
        out[y,6]+=c
        out[y,7]+=c and not orig[i]
        out[y,8]+=not c and orig[i]
        out[y,9]+=hist[i]
        out[y,10]+=c and not before[i]
        out[y,11]+=not c and before[i]
        out[y,12]+=a and not prior[i]
        out[y,13]+=not a and prior[i]
        out[y,14]+=keep[i] and not a
        out[y,15]+=err[i] if a else 0
        out[y,16]+=c and not anchor[i]
        out[y,17]+=not c and anchor[i]
        out[y,18]+=b and not c and orig[i]
    out[0]=out.sum(axis=0)
    return out

def measure():
    frames=[]
    series=[]
    prev_state={}
    previous=None
    fields='n holes correct gain loss same strict strict_gain strict_loss history strict_gain_long strict_loss_long gain_long loss_long wrong color_sum strict_gain_angle strict_loss_angle color_only_loss'.split()
    samples=[40,41,42,64,65,66] if not TURN else [31,32,33,47,48,49,79,80,81]
    for t in range(N):
        lab,obj=audit(t,'tag','obj')
        cats[t],objs[t]=lab.ravel(),obj.ravel()
        gt=truth(t)
        rgb0,d,who,tag,ego=gt
        valid=(d>.25)&(d<=120)&~ego
        expected=lookup[tag,who]
        limit=np.maximum(.2,.02*d)
        if previous is not None:
            i,j=temporal(t,grid,VIEW[:3,3],pose,VIEW[:3,:3]@K.T,previous,gt)
        results={}
        for arm in arms:
            im,z,k,age=load_result(arm,t)
            assert k.min()>=-1 and k.max()<4*PIX and age.max()<=min(50,t) and np.isfinite(z).all()
            dt=t-age.astype('i')
            tag0=cats[dt,k]
            has=k>=0
            assert not im[~has].any()
            good=valid&has&(z>0)&(tag0==tag)&(abs(z-d)<=limit)
            state=np.select([~valid|~has,z<=0,good],[0,2,3],1).astype('B')
            if arm in controls:
                oldpath=file_at(prev/('score_'+arm),t)
                with np.load(pin(oldpath,traces[arm]['outputs'][oldpath.name])) as saved:
                    np.testing.assert_array_equal(saved['state'],state)
            if arm=='A_verify':
                np.testing.assert_array_equal(states(t)[0],state)
                for orig,got in zip(provenance(0,t),(k,age,z)):
                    np.testing.assert_array_equal(orig,got)
                a0=(im,z,k,age)
            if t<=6 and arm in new:
                for orig,got in zip(a0,(im,z,k,age)):
                    np.testing.assert_array_equal(orig,got)
            same=good&(expected==objs[dt,k])
            err=cv.absdiff(im,rgb0).sum(-1).astype('i')
            strict=same&(err<=45)
            history=valid&has&(age>0)
            results[arm]=(has,good,same,strict,history,err)
            if t in samples:
                assert cv.imwrite(str(OUT/f'{arm}_{t:03d}.png'),im)
            leak=int((history&np.isin(tag0,[14,15])&~np.isin(tag,[14,15])).sum())
            m=dict(t=t,arm=arm,vehicle_leak=leak,pairs=0,flip=0,coverage_flip=0,color_pairs=0,color_abs=0)
            if previous is not None:
                oldstate,oldim=prev_state[arm]
                both=(oldstate.flat[i]>0)&(state.flat[j]>0)
                m.update(pairs=len(i),flip=int(((oldstate.flat[i]==3)!=(state.flat[j]==3)).sum()),
                    coverage_flip=int(((oldstate.flat[i]>0)!=(state.flat[j]>0)).sum()),
                    color_pairs=int(both.sum()),color_abs=int(cv.absdiff(oldim.reshape(-1,3)[i],im.reshape(-1,3)[j])[both].sum()))
            series.append(m)
            prev_state[arm]=state,im
        for arm,row in results.items():
            st=stats(*[v.ravel() for v in (idx[tag],valid,*row,results['A_verify'][1],results['A_verify'][3],
                         results['long'][3],results['long'][1],results['angle'][3])])
            for g,recs in zip(groups,st):
                frames.append(dict(t=t,arm=arm,group=g,**dict(zip(fields,recs))))
        previous=gt
    for arm in controls:
        for name,rows,keys in [('identity.csv',frames,'strict strict_gain strict_loss'),('overview.csv',frames,'gain loss holes correct n wrong'),
                                 ('temporal.csv',series,'vehicle_leak flip coverage_flip pairs color_pairs color_abs')]:
            totals=next(r for r in table(name) if r['route']==ROUTE and r['arm']==arm and r.get('group','environment')=='environment')
            for k in keys.split():
                got=sum(e[k] for e in rows if e['arm']==arm and e.get('group','environment')=='environment')
                assert got==int(totals[k]),(name,arm,k,got,totals[k])
    csv_out('frames.csv',frames)
    csv_out('temporal.csv',series)
    for arm in arms:
        rows=[r for r in frames if r['group']=='environment' and r['arm']==arm]
        print(arm,'net & strict',sum(r['gain']-r['loss'] for r in rows),sum(r['strict_gain']-r['strict_loss'] for r in rows))
    finish(outputs={p.name:digest(p) for p in OUT.iterdir() if p.is_file()})
measure()
