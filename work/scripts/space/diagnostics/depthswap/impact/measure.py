from night_media import *
from collections import Counter
from pathlib import Path
root=ROOT/'runs/depthswap'
receipt=meta(root/'verified.json')
assert digest(root/'follow_8m.mp4')==receipt['file']
rec=receipt['routes'][ROUTE]
dir=root/'impact'
paths=[PAIR,ROOT/'runs'/('depthswap_'+ROUTE)/'out']
rig=camera()
view=setup_view(rig,8)
grid=grid_for(rig).reshape(-1,3)
intr=view[:3,:3]@rig['mid_k'].T
poses=np.load(PRIOR/'study/native5/pose.npy')
raw=np.stack([frame(t).reshape(-1,3) for t in range(N)])
labels=np.zeros((N,4*PIX),'B')
for path in paths:
    assert digest(path/'study/native5/pose.npy')==rec['pose']
    assert digest(path/'lateral/frozen.json')==rec['source_owners'][str(path.relative_to(ROOT))]
    verify(path/'lateral')
    require(path)
vecs=[np.load(p/'study/env_cal/lut.npz')['vec'] for p in paths]
np.testing.assert_array_equal(*vecs)
report=Review(dir)
last=None
aux=Counter()
for t in range(N):
    labels[t]=source_class(t).ravel()
    truth=target(t)
    gt,z,obj,cat,ego=truth
    zone=(z>.25)&(z<=120)&~ego
    links=temporal(t,grid,view[:3,3],poses,intr,last,truth) if t else None
    last=truth
    report.frames.append({})
    pair=[]
    for path,vec,name in zip(paths,vecs,['visual','reference_depth']):
        with np.load(file_at(path/'lateral',t)) as a:
            _,r=rebuild(path,t,rig,view,vec,raw,a)
        pair.append(r)
        report.measure(t,name,r,truth,labels,links)
    ok=[r[2]>=0 for r in pair]
    both=ok[0]&ok[1]
    aux.update(gain=int((ok[1]&~ok[0]).sum()),loss=int((ok[0]&~ok[1]).sum()),both_blank=int((~ok[0]&~ok[1]).sum()))
    diff=cv.absdiff(pair[0][0],pair[1][0]).sum(axis=2)
    for key,which in [('full',zone),('common',zone&both),('road',zone&both&(cat==1)),('nonroad',zone&both&(cat!=1)),('traffic',zone&both&np.isin(cat,[14,15]))]:
        aux[key+'/count']+=int(which.sum())
        aux[key+'/within10']+=int((which&(diff<=30)).sum())
        for name,r in zip(['visual','reference_depth'],pair):
            aux[key+'/'+name]+=int(cv.absdiff(r[0],gt)[which].sum())
    if t in ([46,47,48,49,80] if TURN else [40,41,42,65]):
        triplet=np.hstack([pair[0][0],pair[1][0],gt])
        cv.imwrite(str(dir/f'{ROUTE}_{t}.jpg'),cv.resize(triplet,(1248,240),interpolation=cv.INTER_AREA))
old=meta(BASE/'result/result.json')['totals']['visual']
for key in ['all','unknown','traffic/road','environment/correct','environment/n','flicker','common','both','change']:
    assert old[key]==report.sums['visual'][key]
assert [s['unknown'] for s in report.sums.values()]==rec['missing']
save(dir/(ROUTE+'.json'),dict(sha256=digest(Path(__file__)),export=receipt['file'],joint=aux,stats=report.sums,frames=report.frames))
for key,s in report.sums.items():
    print(key,'missing, joint class and Z, traffic, road, green, structures, flicker, brightness residual, road beyond other cars, slope, slope ok')
    print(round(100*s['unknown']/s['all'],2),*[round(100*s[p+'/correct']/s[p+'/n'],2) for p in ['environment','traffic','road','green','structures']], round(100*s['flicker']/s['common'],2),round(s['change']/s['both'],2),s['traffic/road'],s.get('matched_slope'),s.get('sample_correct'))
for key in ['full','common','road','nonroad','traffic']:
    print(key, 'n',aux[key+'/count'],'within10 %',round(aux[key+'/within10']/aux[key+'/count']*100,1),'color MAE',[round(aux[key+'/'+name]/aux[key+'/count']/3,2) for name in ['visual','reference_depth']])
print('gain,loss,both blank',*[round(aux[k]/s['all']*100,2) for k in ('gain','loss','both_blank')])
