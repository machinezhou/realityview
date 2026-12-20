"""A--E camera-only depth ablations on the same native sample lattice."""
from concurrent.futures import ThreadPoolExecutor
from common import BASE,N,CAM,cv,np,frame,file_at,freeze,verify,camera,isolate,digest,rays,meta,pixels
from synthetic import setup
from surface import native_depth,map_to_native
from night_wide import polar
from night_stereo import rectify,match,correct,solve_pose,PAIRS,fuse_measurements

def wide_table(rig,vec,valid):
    maps,mounts = polar(rig)
    maps = maps[8:]
    ids,fac = map_to_native(vec,[(m['c'],r[:3,:3]) for m,r in zip(maps,mounts[8:])],
                          maps[0]['k'],np.stack([valid]*4),(504,294))
    ids[~np.stack([m['valid'] for m in maps]).ravel()[ids]] = -1
    return ids,fac


def field(folder,t,table):
    with np.load(file_at(BASE/folder,t)) as r:
        return native_depth(r['z'],r['confidence'],*table)


def compatible(d,p):
    return (p>0)&(d>0)&(abs(p-d)<.18+.26*d)


def temporal_guard(d,ref,step,vec,mounts,im,prev):
    # Static point prediction in the earlier cameras. A discrepancy may be
    # occlusion or motion, so only suppress the temporal term, never the RGB.
    bad = np.zeros_like(d,bool)
    for j,m in enumerate(mounts):
        x = (vec[j]*d[j,:,:,None]+m[:3,3])@step[:3,:3].astype('f').T+step[:3,3].astype('f')-m[:3,3]
        uv = pixels(x@m[:3,:3])
        h = cv.remap(ref[j],uv,None,cv.INTER_NEAREST)
        lum = cv.remap(prev[j],uv,None,cv.INTER_LINEAR)
        err = np.abs(lum.astype('f')-im[j])
        diff = np.linalg.norm(x,axis=-1)-h
        b = (h<=0)|(np.abs(diff)>.30+.17*h)|((abs(diff)>.12+.06*h)&(err>24))
        bad[j] = cv.boxFilter(b.astype('f'),-1,(5,5))>.38
    return bad


def run():
    isolate()
    assert not any((BASE/n).exists() for n in ('oracle','study','distance','review'))
    for name in ('depth','joint','wide'):
        verify(BASE/name)
    rig = camera()
    mounts = rig['mounts']
    mo = meta(BASE/'motion/record.json')
    assert mo['poses']==digest(BASE/'motion/poses.npz')
    poses = np.load(BASE/'motion/poses.npz')['pose']
    adjusted = poses.copy()
    _,idx,fac,_ = setup(rig)
    unit,valid = rays()
    vec = np.stack([unit@m[:3,:3].T for m in mounts])
    wide = wide_table(rig,vec,valid)
    height = mounts[:,None,None,2,3]-(rig['mid'][2,3]-6)
    plane = height/np.maximum(-vec[...,2],1e-4)
    stereo = [rectify(mounts[j],mounts[k]) for j,k in PAIRS]
    rows = []
    cache = {}
    cv.setNumThreads(1)
    out = BASE/'refine'
    with ThreadPoolExecutor(max_workers=4) as pool:
        for t in range(N):
            im = np.stack([cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in frame(t)])
            a,qa = field('depth',t,(idx,fac))
            joint,qj = field('joint',t,(idx,fac))
            extra,qx = field('wide',t,wide)
            valid = a>0
            # Keep the polar extension independent of A-D.
            s = [pool.submit(match,re,im,im,j,k,a,a,False) for re,(j,k) in zip(stereo,PAIRS)]
            anchors = fuse_measurements([f.result() for f in s],a,True)
            b = correct(a,anchors)
            c = b.copy()
            dyn = np.zeros_like(valid)
            tm = np.zeros_like(a)
            delta = 0.
            if t:
                k = max(t-3,0)
                old,prior = cache[k]
                step = np.linalg.inv(poses[k])@poses[t]
                def pair(j):
                    rect = rectify(mounts[j],np.linalg.inv(step)@mounts[j])
                    return match(rect,im,old,j,j,b,prior,True)
                tracks = list(pool.map(pair,range(4)))
                tm = fuse_measurements(tracks,b,False)
                c = correct(b,tm)
                improved,delta = solve_pose(step,tracks,c,vec,mounts)
                adjusted[t] = adjusted[k]@improved
                dyn = temporal_guard(c,prior,improved,vec,mounts,im,old)
            cache[t] = im,b
            cache.pop(t-3,None)
            # D couples the metric pose and local distances to the neural pair.
            # Use matching points again on the joint prediction; never use labels.
            source = np.where(compatible(joint,c),joint,c)
            trusted = np.where(compatible(tm,source),tm,np.where(compatible(anchors,source),anchors,0))
            fused = correct(source,trusted,blend=.78)
            d = np.where(valid,.30*c+.70*fused,0)
            # Boundary and temporal guard. A false motion vote only affects the
            # reliance on past observations. Recover same-time depth on conflicts.
            edges = np.stack([cv.dilate(f,None)-cv.erode(f,None)>.07+.12*f for f in b])
            guard = dyn|edges
            e = np.where(guard,b,d)
            other = ~valid
            fill = other&(joint>0)&(qj>.18)&~dyn
            e[fill] = joint[fill]
            # Calibrate new tangents in the overlap only. Read original RGB later.
            for j in range(4):
                mask = (e[j]>.4)&(extra[j]>.4)&(qx[j]>.2)&compatible(extra[j],e[j])
                if mask.sum()>200:
                    extra[j] *= np.clip(np.median(e[j][mask]/extra[j][mask]),.78,1.25)
            add = (e==0)&(extra>.3)&(extra<120)&(qx>.14)
            e[add] = extra[add]
            # Only fit the local ground where vision agrees and a neighbourhood
            # is consistent. Signed height, never a lower cutoff in world Z.
            drop = -vec[...,2]*e
            plausible = (plane<20)&(abs(drop-height)<.19*height+.045)&(e>.25)
            stable = np.stack([cv.boxFilter(v.astype('f'),-1,(13,13))>.86 for v in plausible])
            ground = plausible&stable&(~edges|other)
            e[ground] = plane[ground]
            e[(e>120)|(e<=.25)] = 0
            reliable = (compatible(anchors,e)&(abs(anchors-e)<.08*e)) | (
                ~guard&compatible(tm,e)&(abs(tm-e)<.08*e))
            bits = (anchors>0).astype('B')+2*(tm>0).astype('B')+4*guard.astype('B')+8*ground.astype('B')+16*reliable.astype('B')+32*add.astype('B')
            # Keep A-D samples only; rerasterization reads E at full precision.
            np.savez(file_at(out,t),samples=np.stack([f[:,::5,::5] for f in (a,b,c,d,e,joint)]),
                     depth=e.astype('f'),state=bits,pose=adjusted[t])
            rows.append([int(k.sum()) for k in (valid,anchors>0,tm>0,guard&valid,ground,reliable,add)]+[delta])
    freeze(out,seed=0,lookahead=0,units='metres along each native ray',arms='ABCDEJ',motion=mo['poses'],
           sources={k:digest(BASE/k/'frozen.json') for k in ('depth','joint','wide')},rows=rows)
    print('means [A, stereo, temporal, veto, floor, supported, polar, step correction]',np.mean(rows,0))
if __name__=='__main__':
    run()
