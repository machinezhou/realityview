"""Replace just the input ranges/poses, preserving the output projection code."""
from common import BASE,CAM,N,cv,np,digest,isolate,meta,save,verify,file_at,rays,camera
from synthetic import setup
from night_refine import field,wide_table
from night_legacy import main
import os


def export():
    isolate()
    variant = os.environ['NIGHT_BRANCH']
    assert variant in ('pair','single')
    rig = camera()
    poses = np.load(BASE/'motion/poses.npz')['pose']
    for k in ('depth','joint','wide'):
        verify(BASE/k)
    _,idx,fac,cos = setup(rig)
    nominal,valid = rays()
    vec = np.stack([nominal@m[:3,:3].T for m in rig['mounts']])
    table = wide_table(rig,vec,valid)
    origin = rig['mounts'][:,None,None,2,3]-rig['mid'][2,3]+6
    plane = origin/np.maximum(1e-4,-vec[...,2])
    path = BASE/'distance'
    counts = []
    for t in range(N):
        a,qa = field('depth',t,(idx,fac))
        if variant=='pair':
            d,q = field('joint',t,(idx,fac))
            d[d==0] = a[d==0]
            more,score = field('wide',t,table)
            for j in range(4):
                support = (q[j]>.2)&(score[j]>.2)&(d[j]>0)&(more[j]>0)&(abs(d[j]-more[j])<.25*d[j])
                if support.sum()>200:
                    more[j] *= np.clip(np.median(d[j][support]/more[j][support]),.80,1.20)
            add = (d==0)&(score>.14)&(more<120)&(more>.25)
            d[add] = more[add]
            # A local tangent is admissible on smooth, close, approximately
            # horizontal patches. Never use it to manufacture a missing sample.
            valid = (d>0)&(abs(d-plane)<.15*plane)&(plane<20)
            plane_fit = np.stack([cv.boxFilter(v.astype('f'),-1,(11,11))>.91 for v in valid])&valid
            d[plane_fit] = plane[plane_fit]
            counts.append([int(add.sum()),int(plane_fit.sum())])
        else:
            d = a
        np.save(path/f'{t:03d}.npy',d.astype('f'))
    orig = BASE/'study/native5'
    orig.mkdir()
    np.save(orig/'pose.npy',poses.astype('f'))
    save(orig/'frozen.json',dict(pose=digest(orig/'pose.npy'),variant=variant,
         sources={k:digest(BASE/k/'frozen.json') for k in ('depth','joint','wide')},
         streams=digest(CAM/'streams.json'),lookahead=0,counts=counts))
if __name__=='__main__':
    export()
    main()
