"""4.1 freeze checks and native grouping fields derived from existing arrays."""
import math
from collections import Counter,defaultdict
import json
from numba import njit, prange
from inputs import *
from synthetic import setup
from night_refine import wide_table
from night_score import report
from night_media import Review
from paired_common import rays, FC, k_matrix
from surface import native_depth

checked = {}
def check(p,h=None):
    v = digest(p)
    assert h is None or h==v,(p,h,v)
    checked[str(p.relative_to(ROOT))]=v
    return v


def freeze():
    records = ROOT/'reports'
    def load(p):
        check(p)
        return meta(p)
    night = load(records/'phase2/night_resources.json')['routes'][ROUTE]
    dc = load(records/'phase2/depth_controls.json')
    info = dc['follow_8m']['routes'][ROUTE]
    a = load(records/'phase3/native.json')['routes'][ROUTE]
    b = load(records/'phase3/depth_b.json')['routes'][ROUTE]['hashes']
    for name,h in night['files'].items():
        if name.startswith(f'runs/{BASE.name}/') and name.split('/')[2] in ('score','result','motion','joint','wide','refine'):
            check(ROOT/name,h)
    check(RUN/'depthswap/follow_8m.mp4',dc['follow_8m']['file'])
    check(RUN/'slope01/result.json',dc['slope']['results_sha256'])
    check(RUN/'slope01/compare/right_depth.mp4',dc['right_video_sha256'])
    check(BASE/'result/follow.mp4',info['left'])
    check(RUN/f'depthswap/impact/{ROUTE}.json',info['metrics_sha256'])
    check(CAM/'streams.json',info['camera'])
    stream = meta(CAM/'streams.json')
    assert stream['frame_count']==N and stream['fps']==10 and stream.get('start',0)==START
    assert night['stream']==a['stream']==info['camera']
    check(CAM/'rig.npz',stream['rig'])
    reg = meta(BASE/'score/intersection.json')
    check(ROOT/'work/scripts/space/night_measure.py',reg['code'])
    check(BASE/'refine/frozen.json',reg['freeze'])
    assert meta(BASE/'refine/frozen.json')['arms']=='ABCDEJ'
    road = load(PAIR/'study/native5/frozen.json')
    assert road['lookahead']==0 and road['variant']=='pair'
    assert road['sources']==meta(BASE/'refine/frozen.json')['sources']
    for name,folder in [('depth',DEPTH),('joint',BASE/'joint'),('wide',BASE/'wide'),('refine',BASE/'refine')]:
        check(folder/'frozen.json',road['sources'].get(name))
        rec = meta(folder/'frozen.json')
        assert rec['camera']==info['camera'] and rec['lookahead']==0 and len(rec['frames'])==N
        for t,h in enumerate(rec['frames']):
            check(file_at(folder,t),h)
    joint=meta(BASE/'joint/frozen.json')
    assert joint['seed']==0 and joint['age']==6 and joint['weights']==dc['slope']['model']
    check(BASE/'motion/poses.npz',joint['pose'])
    check(PRIOR/'study/native5/pose.npy',b['reference_pose'])
    for path in [PAIR,SWAP]:
        check(path/'study/native5/pose.npy',info['pose'])
        check(path/'lateral/frozen.json',info['source_owners'][str(path.relative_to(ROOT))])
        for t,h in enumerate(meta(path/'lateral/frozen.json')['frames']):
            check(file_at(path/'lateral',t),h)
    for root in (PRIOR,PAIR,SINGLE):
        if root==PRIOR:
            hs=meta(BASE/'score/depth.json')['source']
        else:
            hs=load(root/'study/roadview/frozen.json')['source_range']
        assert len(hs)==N
        for t,h in enumerate(hs):
            check(root/f'distance/{t:03d}.npy',h)
    for t,h in enumerate(stream['frames']):
        check(CAM/f'lenses/{t:03d}.npy',h)
    for k,root in enumerate(AB):
        check(root/'conditions.json',[a['check']['conditions'],b['conditions']][k])
        cond=meta(root/'conditions.json')
        assert len(cond['frames'])==N and cond['camera']==info['camera'] and cond['pose']==info['pose']
        assert cond['replay']==[info['left'],info['right']][k]
        np.testing.assert_array_equal(cond['view'],VIEW)
        for t,frame in enumerate(cond['frames']):
            assert frame['t']==t and frame['pts_ms']==100*t
            check(file_at(root/'provenance',t),frame['record'])
            check(root/f'input/frames_pc/{t:04d}.png',frame['rgb'])
    case=load((RAW if TURN else TRUTH)/'case.json')
    assert case['map']==('Town01' if TURN else 'Town02') and case['rear_m']==8 and case['hz']==10
    sensor=load(TRUTH/'sensors.json')['mid' if TURN else 'rgb']
    assert sensor['wh']==[832,480] and sensor['fov']==110
    np.testing.assert_allclose(VIEW,pose(sensor),atol=2e-6)
    np.testing.assert_array_equal(K,k_matrix(832,480,110))
    def traces(path,offset,raw=True,expected=None):
        p=path/'trace.jsonl'
        check(p,expected)
        v=[json.loads(s) for s in p.read_text().splitlines()][offset:offset+N]
        assert [row['t'] for row in v]==list(range(offset,offset+N))
        np.testing.assert_allclose(np.diff([r['seconds'] for r in v]),.1,atol=1e-6)
        if raw:
            for r in v:
                check(file_at(path,r['t']),r['sha256'])
        return np.array([r['actors'] for r in v])
    tr=traces(TRUTH,START,expected=a['reference_trace'])
    if TURN:
        check(CAM/'rgb/sensors.json',stream['sources'])
        for mod in ['depth','instance_segmentation']:
            np.testing.assert_allclose(tr,traces(RAW/mod,START,expected=b[str((RAW/mod).relative_to(ROOT))]),atol=1e-4,rtol=0)
        ids=load(PRIOR/'review/audit.json')['actors']
    else:
        cap=load(RUN/'paired_study/inputs.json')
        assert cap['frames']==stream['frames'] and cap['order']==list(RIG)
        for d in ['paired_exposure/rgb','paired_02/depth','paired_02/instance_segmentation']:
            np.testing.assert_allclose(tr,traces(RUN/d,0,False,cap['raw_capture'] if d.endswith('rgb') else None),atol=1e-4,rtol=0)
        for t,h in enumerate(load(RUN/'paired_study/labels.json')['frame_hashes']):
            check(file_at(RUN/'paired_study/source_truth',t),h[0])
        pairs=load(PRIOR/'review/visibility_8m/matches.json')
        check(PRIOR/'review/visibility_8m/registration.json',pairs['registration'])
        ids=[int(k) for k,v in sorted(pairs['actors'].items(),key=lambda it:it[1])]
    speed=np.linalg.norm(np.diff(tr[:,:,:3,3],axis=0),axis=-1)*10
    print('inputs',len(checked),'actors',ids,'speed',speed.min(0),speed.max(0))
    save(OUT/'inputs.json',dict(files=checked,code=script_hashes(),scene=case['map'],start=START,
         actor_ids=ids,speed=speed.tolist(),model=joint['weights'],seed=joint['seed'],wrapper=joint['pi3x'],
         view=VIEW.tolist(),intrinsics=K.tolist(),numpy=np.__version__,opencv=cv.__version__))
    return road['counts']


@njit(parallel=True)
def other_lens(idx,vec,m,gt,ids,tag,focal):
    # Same time only. A close, same-ID return is a proxy, never a verified correspondence.
    out=np.zeros(len(idx),np.uint8)
    for i in prange(len(idx)):
        p=idx[i]
        c=p//PIX
        x,y,z=vec[p]
        x=x*gt[p]+m[c,0,3]
        y=y*gt[p]+m[c,1,3]
        z=z*gt[p]+m[c,2,3]
        for j in range(4):
            if j==c:
                continue
            a,b,d=x-m[j,0,3],y-m[j,1,3],z-m[j,2,3]
            u=a*m[j,0,0]+b*m[j,1,0]+d*m[j,2,0]
            v=a*m[j,0,1]+b*m[j,1,1]+d*m[j,2,1]
            w=a*m[j,0,2]+b*m[j,1,2]+d*m[j,2,2]
            s=math.sqrt(u*u+v*v)
            if w<-.088*s:
                continue
            r=focal*math.atan2(s,w)
            if r>=384:
                continue
            px=round(383.5+u*r/max(s,1e-7))
            py=round(383.5+v*r/max(s,1e-7))
            if not (0<=px<768 and 0<=py<768):
                continue
            out[i]=1
            key=j*PIX+py*768+px
            rr=math.sqrt(s*s+w*w)
            if (gt[key]>.25 and gt[key]<=120 and ids[key]==ids[p] and tag[key]==tag[p]
                and abs(gt[key]-rr)<=max(.1,.01*rr)):
                out[i]=2
                break
    return out


def sample_stats(gt,fields,p,tag,edge,totals,counts):
    g=gt[:,::5,::5]
    d=p[:,::5,::5]
    b=fields[0]
    tag=tag[:,::5,::5]
    valid=(g>.25)&(g<=120)
    good=(fields>0).all(axis=0)&(d>0)&valid
    counts.update(valid=int(valid.sum()),common=int(good.sum()))
    masks=dict(common=good,edge=good&edge[:,::5,::5],road=good&(tag==1),cars=good&np.isin(tag,[14,15]),
        green=good&np.isin(tag,[9,23]),building=good&(tag==3),near=good&(g<5),far=good&(g>=20),mid=good&(g>=5)&(g<20))
    for arm,x in list(zip('ABCDEJ',fields))+[('P',d)]:
        err=(x-g)/np.maximum(g,.25)
        for name,mask in dict(masks,all=valid&(x>0),new=valid&(x>0)&(b==0)).items():
            r=err[mask]
            totals[arm+'/'+name].update(n=len(r),ae=float(abs(r).sum()),hit=int((abs(r)<.1).sum()),
                bias=float(r.sum()),mae=float(abs(x[mask]-g[mask]).sum()))
    return good


def evaluate(counts):
    rig=RIG_DATA
    _,idx,fac,_=setup(rig)
    unit,valid=rays()
    m=rig['mounts']
    vec=np.stack([unit@a[:3,:3].T for a in m])
    table=wide_table(rig,vec,valid)
    plane=(m[:,None,None,2,3]-rig['mid'][2,3]+6)/np.maximum(1e-4,-vec[...,2])
    save(OUT/'geometry.json',dict(mounts=m.tolist(),grid='384px radius, 95deg'))
    np.savez(OUT/'tables.npz',index=idx,wide=table[0],factor=fac,vec=vec)
    totals=defaultdict(Counter)
    sample=Counter()
    review=Review(OUT)
    labels=np.zeros((N,4*PIX),'B')
    grid=grid_for(rig).reshape(-1,3)
    poses=np.load(PRIOR/'study/native5/pose.npy')
    impact=meta(RUN/f'depthswap/impact/{ROUTE}.json')
    rows=[]
    last=None
    for t in range(N):
        p=distance(PAIR,t)
        a=distance(SINGLE,t)
        gt=distance(PRIOR,t)
        obj,tag=sources(t)
        labels[t]=tag.ravel()
        edge=np.stack([cv.dilate(f,None)-cv.erode(f,None)>.15+.06*f for f in gt])
        with np.load(file_at(BASE/'refine',t)) as rec:
            fields=rec['samples']
        np.testing.assert_array_equal(a[:,::5,::5],fields[0])
        good=sample_stats(gt,fields,p,tag,edge,totals,sample)
        # Derive provenance by tracing already saved, scale-adjusted arrays. No network call.
        with np.load(file_at(BASE/'joint',t)) as f:
            j,q=native_depth(f['z'],f['confidence'],idx,fac)
            score=np.where(idx>=0,f['confidence'].ravel()[idx],np.float16(-1))
            before=np.where(idx>=0,f['z'].ravel()[idx].astype('f')/np.maximum(fac,1e-6),0)
        np.testing.assert_array_equal(j[:,::5,::5],fields[-1])
        with np.load(file_at(DEPTH,t)) as f:
            np.testing.assert_array_equal(native_depth(f['z'],f['confidence'],idx,fac)[0],a)
        d=np.where(j>0,j,a)
        with np.load(file_at(BASE/'wide',t)) as f:
            more,sc=native_depth(f['z'],f['confidence'],*table)
        for k in range(4):
            support=(q[k]>.2)&(sc[k]>.2)&(d[k]>0)&(more[k]>0)&(abs(d[k]-more[k])<.25*d[k])
            if support.sum()>200:
                more[k]*=np.clip(np.median(d[k][support]/more[k][support]),.8,1.2)
        add=(d==0)&(sc>.14)&(more<120)&(more>.25)
        d[add]=more[add]
        flag=(d>0)&(abs(d-plane)<.15*plane)&(plane<20)
        ground=np.stack([cv.boxFilter(f.astype('f'),-1,(11,11))>.91 for f in flag])&flag
        assert counts[t]==[int(add.sum()),int(ground.sum())]
        np.testing.assert_array_equal(np.where(ground,plane,d),p)
        src=np.select([j>0,a>0,add],[1,2,3],default=0).astype('B')
        assert np.array_equal(src>0,p>0)
        common5=np.zeros_like(ground)
        common5[:,::5,::5]=good
        rgb=common.frame(t)
        shade=np.stack([cv.cvtColor(x,cv.COLOR_BGR2GRAY) for x in rgb]).astype('f')
        sd=np.stack([np.sqrt(np.maximum(0,cv.blur(x*x,(7,7))-cv.blur(x,(7,7))**2)) for x in shade])
        highlight=(shade>=225)&(np.ptp(rgb,axis=3)<30)
        vi=np.flatnonzero((gt>.25)&(gt<=120))
        cov=np.zeros_like(tag)
        cov.flat[vi]=other_lens(vi,vec.reshape(-1,3),m,gt.ravel(),obj.ravel(),tag.ravel(),FC)
        np.savez(file_at(OUT,t),tag=tag,obj=obj,edge=edge,common=common5,src=src,ground=ground,
                 score=score,before=before,cov=cov,texture=(sd>=4).astype('B')+(sd>=16),highlight=highlight)
        truth=target(t)
        links=temporal(t,grid,VIEW[:3,3],poses,VIEW[:3,:3]@K.T,last,truth) if t else None
        last=truth
        review.frames.append({})
        for name,folder in zip(['visual','reference_depth'],AB):
            with np.load(file_at(folder/'provenance',t)) as pr:
                key,age,z=pr['owner'],pr['age'],pr['z']
            assert key.max()<4*PIX and age.max()<=min(t,50)
            im=cv.imread(str(folder/f'input/frames_pc/{t:04d}.png'))
            review.measure(t,name,(im,z,key,age),truth,labels,links)
        assert review.frames[t]==impact['frames'][t],(t,review.frames[t],impact['frames'][t])
        rows.append(dict(t=t,valid=len(vi),common=int(good.sum()),covered=int((p.ravel()[vi]>0).sum()),
                         sha256=digest(file_at(OUT,t))))
    original=meta(BASE/'score/intersection.json')
    assert report(totals)==original['stats'] and sample==original['count']
    assert review.sums==impact['stats']
    save(OUT/'frozen.json',dict(inputs=digest(OUT/'inputs.json'),tables=digest(OUT/'tables.npz'),
        frames=rows,intersection=report(totals),count=sample,follow=review.sums))
    print('PASS',ROUTE,sample,report(totals)['P/common'])


if __name__=='__main__':
    evaluate(freeze())
