"""Source diagnostics. No Follow images, labels or target distances mounted."""
from measure import *
from numba import njit
pin(here/'ranges.py')
meta45={a:read_ranges(a) for a in new}
names=['all','common','edge','far','near','moving','road','buildings','vegetation','bridge','sidewalk','markings','traffic']
columns='n covered common_A lost new abs_sum over20 over50 A_joint_sum joint_sum A_joint20 joint20 improved5 damaged5'.split()
@njit
def collect(a,b,gt,cls,edge,fixed,motion):
    out=np.zeros((13,14),np.float64)
    for i in range(a.size):
        v=gt[i]
        if not .25<v<=120:
            continue
        ma,mb=a[i]>0,b[i]>0
        ea=abs((a[i]-v)/v)
        eb=abs((b[i]-v)/v)
        c=cls[i]
        k=6 if c==1 else 7 if c==3 else 8 if c==9 else 9 if c==26 else 10 if c==2 else 11 if c==24 else 12 if c in (14,15) else -1
        for j in (0,1 if fixed[i] else -1,2 if edge[i] else -1,3 if v>=20 else 4,5 if motion[i] else -1,k):
            if j<0:
                continue
            out[j,0]+=1
            out[j,1]+=mb
            out[j,2]+=ma and mb
            out[j,3]+=ma and not mb
            out[j,4]+=mb and not ma
            if mb:
                out[j,5]+=eb
                out[j,6]+=eb>.2
                out[j,7]+=eb>.5
            if ma and mb:
                out[j,8]+=ea
                out[j,9]+=eb
                out[j,10]+=ea>.2
                out[j,11]+=eb>.2
                out[j,12]+=ea>.05 and eb<=.05
                out[j,13]+=ea<=.05 and eb>.05
    return out

def gen():
    data={arm:np.zeros((len(names),len(columns))) for arm in arms}
    manifests={}
    for arm in controls[1:]:
        h=earlier('score_'+arm)['layers']['study/roadview/frozen.json']
        manifests[arm]=meta(pin(prev/arm/'data/study/roadview/frozen.json',h))['source_range']
    rows=[]
    for t in range(N):
        a=dist(PAIR,t)
        lab,obj,ed,fix=audit(t,'tag','obj','edge','common')
        motion=np.isin(obj,[s for s in REF['source_actors'][1:] if s is not None])&np.isin(lab,[14,15])
        gt=dist(PRIOR,t).ravel()
        for arm in arms:
            if arm=='A_verify':
                b=a
            elif arm in controls:
                b=np.load(pin(prev/arm/f'data/distance/{t:03d}.npy',manifests[arm][t]),mmap_mode='r')
            else:
                r=meta45[arm][t]
                with np.load(pin(base/arm/f'd{t:03d}.npz',r['digest'])) as raw:
                    b=(a.view('u4')^raw['xor']).view('f')
                assert sha(b)==r['raw'] and t==r['t']
            counts=collect(a.ravel(),b.ravel(),gt,lab.ravel(),ed.ravel(),fix.ravel(),motion.ravel())
            data[arm]+=counts
            for j,g in enumerate(names[:6]):
                rows.append(dict(arm=arm,t=t,group=g,**dict(zip(columns,counts[j]))))
    csv_out('sources_by_frame.csv',rows)
    ref={(r['arm'],r['group']):r for r in table('source.csv') if r['route']==ROUTE}
    result=[]
    for arm in arms:
        for g,count in zip(names,data[arm]):
            row=dict(arm=arm,group=g)
            row.update({k:float(v) if k.endswith('sum') else int(v) for k,v in zip(columns,count)})
            if arm in controls and g!='near':
                r=ref[arm,g]
                for k in ('n','covered','lost','new','over20','over50'):
                    assert int(r[k])==row[k],(arm,g,k,r[k],row[k])
                assert abs(row['abs_sum']-float(r['abs_sum']))<1e-4
            if arm in new:
                assert row['lost']==0
            result.append(row)
        print(arm,int(data[arm][0,1]),round(100*data[arm][1,5]/data[arm][1,1],5),int(data[arm][0,6]))
    csv_out('source.csv',result)
    finish(outputs={k:digest(OUT/k) for k in ('source.csv','sources_by_frame.csv')})
gen()
