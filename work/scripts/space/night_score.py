"""Independent source distance and trajectory audit after freezing A through E."""
from collections import defaultdict,Counter
from common import BASE,N,digest,np,meta,verify,file_at,save,cv
from night_data import PRIOR,source_class


def report(data):
    out = {}
    for name,s in data.items():
        d = max(1,s['n'])
        out[name] = dict(n=s['n'],absrel=round(s['ae']/d,6),under10=round(s['hit']/d,6),
                         bias=round(s['bias']/d,6),mae=round(s['mae']/d,5))
    return out


def run():
    info = verify(BASE/'refine')
    poses = []
    totals = defaultdict(Counter)
    counts = Counter()
    truth = []
    for t in range(N):
        path = PRIOR/f'distance/{t:03d}.npy'
        truth.append(digest(path))
        gt = np.load(path)
        with np.load(file_at(BASE/'refine',t)) as r:
            pred = r['samples']
            poses.append(r['pose'])
            state = r['state'][:,::5,::5]
            np.testing.assert_allclose(pred[4],r['depth'][:,::5,::5],atol=.0002)
        tag = source_class(t)[:,::5,::5]
        edge = np.stack([cv.dilate(z,None)-cv.erode(z,None)>.15+.06*z for z in gt])[:,::5,::5]
        g = gt[:,::5,::5]
        valid = (g>.25)&(g<=120)
        common = valid&(pred[:5]>0).all(axis=0)
        masks = dict(common=common,road=common&(tag==1),cars=common&np.isin(tag,[14,15]),
                  veg=common&(tag==9),building=common&(tag==3),near=common&(g<5),
                  middle=common&(g>=5)&(g<20),far=common&(g>=20),edge=common&edge,
                  extra=valid&(pred[0]==0),supported=common&(state&16!=0),weak=common&(state&16==0))
        counts.update(valid=int(valid.sum()),common=int(common.sum()))
        for arm,p in zip(info['arms'],pred):
            flag = valid&(p>0)
            error = (p-g)/np.maximum(.25,g)
            for name,m in dict(masks,all=flag).items():
                use = flag&m
                err = error[use]
                totals[arm+'/'+name].update(n=len(err),ae=float(abs(err).sum()),hit=int((abs(err)<.10).sum()),
                           bias=float(err.sum()),mae=float(abs(p[use]-g[use]).sum()))
    sim = np.load(PRIOR/'study/native5/pose.npy').astype('d')
    vo = dict(np.load(BASE/'motion/poses.npz'))
    def measure(m):
        v = np.linalg.inv(sim)@m
        dist = np.linalg.norm(v[:,:3,3],axis=-1)
        heading = np.degrees(np.arctan2(v[:,1,0],v[:,0,0]))
        return dict(rmse=float(np.mean(dist**2)**.5),end=float(dist[-1]),heading=float(heading[-1]))
    trajectory = {k:measure(m) for k,m in dict(vo,adjusted=np.stack(poses)).items()}
    numbers = report(totals)
    save(BASE/'score/depth.json',dict(count=counts,arms=numbers,trajectory=trajectory,
         source=truth,manifest=digest(BASE/'refine/frozen.json')))
    print({k:numbers[k]['absrel'] for k in numbers if k.endswith('/common')})
    print(trajectory)
if __name__=='__main__':
    run()
