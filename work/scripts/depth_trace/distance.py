"""From native ray through tangent sampling and existing Pi3X outputs to the stored P distance."""
from frozen import *
from paired_depth import geometry
from scipy.spatial.distance import pdist

pin(ROOT/'upstream/driverender_161/realityview/preprocessing/pi3x.py',INPUT['wrapper'])
maps,mounts=geometry(RIG_DATA,2)
uvbank=np.stack([m['uv'] for m in maps]).reshape(-1,2)
with np.load(PREV/'audit/tables.npz') as data:
    idx=data['index']
    fac=data['factor']
    vec=data['vec']
visual=np.load(old(BASE/'motion/poses.npz'))['pose']
np.testing.assert_array_equal(visual.astype('f'),np.load(old(PAIR/'study/native5/pose.npy')))
sim=np.load(old(PRIOR/'study/native5/pose.npy'))
def lag_matrix(path,t):
    return np.linalg.inv(path[t].astype('d'))@path[max(0,t-6)].astype('d')


def footprints(q):
    c,y,x=q
    u,v=uvbank[idx[q]].T
    # Use the continuous bilinear footprint. Record OpenCV's actual pixel separately.
    xx=np.floor(u).astype('i4')
    yy=np.floor(v).astype('i4')
    xs=np.stack([xx,xx+1,xx,xx+1],1)
    ys=np.stack([yy,yy,yy+1,yy+1],1)
    assert xs.min()>=0 and ys.min()>=0 and xs.max()<768 and ys.max()<768
    a,b=u-xx,v-yy
    weight=np.stack([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b],1)
    values=gt[c[:,None],ys,xs]
    same=(tag[c[:,None],ys,xs]==tag[q][:,None])&(obj[c[:,None],ys,xs]==obj[q][:,None])
    close=same&(abs(values-gt[q][:,None])<=.05*gt[q][:,None])
    return weight,values,close,xs,ys


def sample(t,c,y,x):
    q=c,y,x
    g=gt[q]
    k=int(idx[q])
    row=dict(t=t,lens=RIG[c],xy=[x,y],truth=g,p=p[q],simultaneous=single[q],source=src[q],plane=ground[q],
        label=tag[q],instance=obj[q],raw_bgr=rgb(t)[q],age_pose=min(6,t),pose_delta_t_m=pose_error,
        pose_delta_angle_deg=angle,stored_pre_gate=before[q],score=score[q])
    if k<0:
        return dict(row,gate='no_primary')
    j,i=divmod(k,294*504)
    v,u=divmod(i,504)
    assert c==maps[j]['c'] and maps[j]['valid'][v,u]
    factor=fac[q]
    z=joint['z'][j,v,u]
    assert z/factor==before[q] and joint['confidence'][j,v,u]==score[q]
    w,values,close,xx,yy=footprints(tuple(np.array([a]) for a in q))
    sub=maps[j]['uv'][v:v+1,u:u+1]
    pix=cv.remap(rgb(t)[c],sub,None,cv.INTER_LINEAR)[0,0]
    blends=(rgb(t)[c,yy[0],xx[0]]*w[0,:,None]).sum(0)
    delta=np.max(abs(blends-pix))
    assert delta<=.51,(t,q,blends,pix)
    row.update(view=j,uv=[u,v],native_uv=sub.ravel(),input_bgr=pix,weight=w[0],footprint_gt=values[0],max_bgr_rounding=delta,
        footprint_match=close[0],axis_factor=factor,expected_axis_z=g*factor,stored_axis_z=z,
        gate='score' if score[q]<=.1 else 'range' if not .25<before[q]<=120 else 'passed')
    if TURN and t==48:
        row.update(raw_axis_z=raw[j,v,u],raw_range=raw[j,v,u]/factor,scale=scale,
                   sim_pose_range=other['z'][j,v,u]/factor,sim_score=other['conf'][j,v,u])
    return row


def probe(name,poses):
    d=RUN/'slope01'/name
    m=meta(pin(d/'manifest.json'))
    r=next(r for r in m['records'] if r['name']=='base')
    assert m['wrapper']==INPUT['wrapper'] and m['model']==INPUT['model'] and m['sources']==digest(CAM/'streams.json')
    with np.load(pin(d/'base.npz',r['sha256'])) as f:
        a=dict(f)
    np.testing.assert_allclose(a['prior'][8:],lag_matrix(poses,48)@mounts,atol=.00002)
    ref,pred=[pdist(a[k][:,:3,3]) for k in ('prior','pred')]
    keep=(ref>=max(.02,np.median(ref)))&(pred>1e-6)
    s=np.median(ref[keep]/pred[keep])
    assert abs(s-a['scale'])<1e-7
    np.testing.assert_array_equal((a['raw']*float(s)).astype('f2'),a['z'])
    return a


results=defaultdict(Counter)
records={}
extra={}
poses=[]
series=[]
for t in range(N):
    pred_pose=lag_matrix(visual,t)
    true_pose=lag_matrix(sim,t)
    pose_error=np.linalg.norm((pred_pose-true_pose)[:3,3])
    angle=np.degrees(np.arccos(np.clip((np.trace(pred_pose[:3,:3].T@true_pose[:3,:3])-1)/2,-1,1)))
    poses.append(dict(t=t,previous=max(0,t-6),visual=pred_pose,reference=true_pose,displacement_error_m=pose_error,angle_deg=angle))
    gt=dist(PRIOR,t)
    p=dist(PAIR,t)
    single=dist(SINGLE,t)
    tag,obj,src,ground,score,before,edge=audit(t,'tag','obj','src','ground','score','before','edge')
    joint=dict(np.load(old(file_at(BASE/'joint',t))))
    if TURN and t==48:
        base=probe('vision',visual)
        other=probe('pose_control',sim)
        np.testing.assert_array_equal(joint['z'],base['z'])
        np.testing.assert_array_equal(joint['confidence'],base['conf'])
        raw=base['raw']
        scale=float(base['scale'])
        for j in (6,7):
            im=cv.remap(rgb(t)[3],maps[j]['uv'],None,cv.INTER_LINEAR)
            im[~maps[j]['valid']]=0
            np.testing.assert_array_equal(im[:,:,::-1],base['images'][j-6])
        extra['scale']=scale
        extra['paired_scale']=other['scale']
        records['prior_slope']=sample(t,3,402,353)
        records['silver_window']=sample(t,2,384,296)
        records['silver_door']=sample(t,2,432,292)
    for n,case in enumerate(CASES['cases']):
        for arm in 'AB':
            a=case[arm+'_owner']
            if a and a['t']==t:
                row=sample(t,RIG.index(a['lens']),a['y'],a['x'])
                assert a['truth_m']==row['truth'] and (a['visual_m'] or 0)==row['p']
                records[f'{n:02d}{arm}']=row
    far=(gt>=20)&(gt<=120)
    short=far&(p>0)&(((gt-p)/np.maximum(.25,gt)).astype('d')>.2)
    main=short&(src==1)
    no_plane=main&~ground
    q=np.where(no_plane)
    g=gt[q]
    k=idx[q]
    np.testing.assert_array_equal(joint['z'].ravel()[k].astype('f')/fac[q],p[q])
    w,values,close,xx,yy=footprints(q)
    exact=(close|(w==0)).all(1)
    near=((values>.25)&(values<g[:,None]*.8)&(w>0)).any(1)
    # For all direct rays sharing a single cached output, GT Z ratios above 1.5
    # preclude a shared Z within 20% of both endpoints.
    direct=(gt>.25)&(gt<=120)&(src==1)&~ground
    low=np.full(len(uvbank),np.inf,'f')
    np.minimum.at(low,idx[direct],gt[direct]*fac[direct])
    conflict=low[k]*1.5<g*fac[q]
    row=dict(t=t,short=short.sum(),direct=len(g),same=exact.sum(),closer=near.sum(),
             shared_conflict=conflict.sum(),no_conflict_same=(~conflict&exact).sum())
    series.append(row)
    for label,mask in [('all',far),('edge',edge),('plain',~edge),('vegetation',tag==9),('building',tag==3),
                        ('bridge',tag==26),('tag23',tag==23),('vehicle',np.isin(tag,[14,15]))]:
        use=mask[q]
        h=results[label]
        bad=short&mask
        h.update(short=int(bad.sum()),single=int((bad&(src==2)).sum()),polar=int((bad&(src==3)).sum()),
             main_plane=int((bad&main&ground).sum()),direct=int(use.sum()),same=int((use&exact).sum()),
             with_closer=int((use&near).sum()),shared_conflict=int((use&conflict).sum()),
             same_no_conflict=int((use&exact&~conflict).sum()),
             score_below_point2=int((use&(score[q].astype('f')<.2)).sum()),
             score_ge_point4=int((use&(score[q].astype('f')>=.4)).sum()),
             single_within10=int((use&(abs(single[q]/g-1)<.1)).sum()))
        if TURN and t==48 and use.any():
            eraw=raw.ravel()[k]/fac[q]/g
            esim=other['z'].ravel()[k]/fac[q]/g
            strong=use&exact&~conflict
            extra[label]=dict(n=use.sum(),already_short=(use&(eraw<.8)).sum(),
                  still_metric_short_with_sim_pose=(use&(esim<.8)).sum(),
                  pass_both=(use&(esim<.8)&(other['conf'].ravel()[k].astype('f')>.1)&(esim*g>.25)).sum(),
                  same_no_conflict=strong.sum(),same_short_raw_and_other=(strong&(eraw<.8)&(esim<.8)).sum())
    if TURN and t==48:
        same_ray=far&direct
        ratio=raw.ravel()[idx[same_ray]]/fac[same_ray]/gt[same_ray]
        extra['raw_far_within10']=int((abs(ratio-1)<.1).sum())
        extra['raw_far_total']=len(ratio)
        for label,flag in [('short_high',exact&~conflict&(score[q].astype('f')>=.4)),
                           ('short_clear',exact&~conflict&(tag[q]==3))]:
            if flag.any():
                m=np.flatnonzero(flag)[0]
                records[label]=sample(t,*[int(col[m]) for col in q])
    if t==41 or (TURN and t==48):
        # Two named confidence counterexamples, away from vehicle and water ambiguity.
        for title,mask in [('low_correct',far&(score>=0)&(score.astype('f')<=.1)&(abs(before-gt)<.1*gt)),
                           ('high_wrong',no_plane&(score.astype('f')>=.4))]:
            m=np.where(mask&~np.isin(tag,[14,15,23]))
            if len(m[0]):
                records[title+str(t)]=sample(t,*[int(col[0]) for col in m])
assert len([k for k in records if k[0].isdigit()])==sum(c[j+'_owner'] is not None for c in CASES['cases'] for j in 'AB')
import csv
with evidence('source.csv').open() as f:
    frozen=next(x for x in csv.DictReader(f) if x['scope']=='native_P' and x['group']=='range/far20')
assert results['all']['short']==int(frozen['near20'])
for a in results.values():
    assert a['short']==sum(a[k] for k in ('single','polar','main_plane','direct'))
finish(groups=results,samples=records,poses=poses,series=series,raw48=extra)
