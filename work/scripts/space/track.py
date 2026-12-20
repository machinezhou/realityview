"""Offline motion intervention. No object identities or target frames as inputs."""
from io import BytesIO
import hashlib
from PIL import Image
from common import (BASE,ROOT,sys,np,cv,camera,isolate,verify,meta,save,digest,frame,file_at,
                    freeze,rays,SIZE,N)
from paired_depth import geometry
from surface import native_depth
from synthetic import setup

CACHE = ROOT/'runs/vision01/runs/cache'


def masks(t,maps,index,manifest,jpegs):
    segments = []
    for c,(m,stream) in enumerate(zip(maps,manifest['cameras'])):
        bgr = cv.remap(frame(t)[m['c']],m['uv'],None,cv.INTER_LINEAR)
        bgr[~m['valid']] = 0
        f = BytesIO()
        Image.fromarray(bgr[:,:,::-1]).save(f,format='JPEG',quality=100,subsampling=0)
        assert hashlib.sha256(f.getvalue()).hexdigest()==jpegs[t][c]
        path = CACHE/f"frame/{stream['name']}/{t:05d}.png"
        assert digest(path)==stream['masks'][t]['sha256']
        with Image.open(path) as im:
            segments.append(np.array(im))
    return (np.ravel(segments)[index]>0)&(index>=0)


def volume(points,centers,rig,ground):
    # A finite, untextured thickness hypothesis only. It may remove true background.
    buf = np.full((480,832),1e4,'f')
    valid = (points[:,2]>ground+.12)&(points[:,2]<ground+4)&(np.linalg.norm(points[:,:2],axis=1)<32)
    p = points[valid]
    d = p-centers[valid]
    d[:,2] = 0
    d /= np.maximum(.001,np.linalg.norm(d,axis=1,keepdims=True))
    to_view = np.linalg.inv(rig['mid'])
    r = p@to_view[:3,:3].T+to_view[:3,3]
    step = d@to_view[:3,:3].T
    for s in np.arange(0,1.81,.12,dtype='f'):
        xy = (r+step*s)@rig['mid_k'].T
        z = xy[:,2]
        u,v = np.rint(xy[:,:2]/np.maximum(z[:,None],.1)).astype('i').T
        use = (z>.1)&(u>=0)&(u<832)&(v>=0)&(v<480)
        np.minimum.at(buf,(v[use],u[use]),z[use])
    return cv.erode(buf,np.ones((5,5),'uint8'))


class Tracks:
    def __init__(self):
        self.active = {}
        self.latest = 0

    def associate(self,pts,pose,t):
        # Group occupied ground cells, then gate each track separately in world XY.
        cell = np.floor(pts[:,:2]*5+200).astype(int)
        ok = np.all((cell>0)&(cell<400),1)&(pts[:,2]>.10)&(pts[:,2]<4.)
        grid = np.zeros((400,400),'uint16')
        np.add.at(grid,tuple(cell[ok].T),1)
        _,labels = cv.connectedComponents(cv.dilate((grid>=2).astype('uint8'),np.ones((5,5),'uint8')))
        groups = np.zeros(len(pts),'i')
        groups[ok] = labels[tuple(cell[ok].T)]
        counts = np.bincount(groups)
        used = set()
        out = []
        tid = np.zeros(len(pts),'uint16')
        for label in np.argsort(-counts):
            if not label or counts[label]<45:
                continue
            ix = groups==label
            center = np.median(pts[ix],axis=0)@pose[:3,:3].T+pose[:3,3]
            options = []
            for n,(j,p,speed) in self.active.items():
                if n in used or t-j>3:
                    continue
                guess = p+speed*(t-j)
                err = np.linalg.norm(center[:2]-guess[:2])
                if err<1.7+.45*(t-j):
                    options.append((float(err),n))
            options.sort()
            ambiguous = len(options)>1 and options[1][0]-options[0][0]<.5
            if options and not ambiguous:
                n = options[0][1]
                j,p,speed = self.active[n]
                speed = .6*speed+.4*(center-p)/(t-j)
            else:
                self.latest += 1
                n = self.latest
                speed = np.zeros(3)
            used.add(n)
            tid[ix] = n
            self.active[n] = t,center,speed
            out.append(dict(id=n,world=center.tolist(),mps=(speed*10).tolist(),
                            n=int(counts[label]),ambiguous=ambiguous))
        return tid,out


def run(mode):
    isolate()
    assert mode in ('product','study')
    arm = 'visual' if mode=='product' else 'native'
    if arm=='visual':
        assert not (BASE/'distance').exists() and not (BASE/'study').exists()
    rig = camera()
    data = BASE/mode/(arm+'5')
    raw = BASE/('depth' if arm=='visual' else 'study')/arm
    m = verify(data)
    verify(raw)
    assert digest(data/'pose.npy')==m['pose']
    poses = np.load(data/'pose.npy')
    manifest = meta(CACHE/'mask_info.json')
    jpegs = meta(CACHE/'rgb.json')
    assert (manifest['seed'],manifest['window'],manifest['stride'])==(0,5,1)
    assert manifest['script']==digest(ROOT/'work/scripts/motion_gmos.py')
    maps,_ = geometry(rig,2)
    _,idx,factor,_ = setup(rig)
    origins = rig['mounts'][:,:3,3]
    unit = np.stack([rays()[0]@p[:3,:3].T for p in rig['mounts']])
    out = BASE/mode/'motion'
    out.mkdir()
    log = []
    tracker = Tracks()
    cache = {}
    for t in range(N):
        fg = masks(t,maps,idx,manifest,jpegs).ravel()
        cache.pop(t-6,None)
        cache[t] = fg
        if arm=='native':
            r = np.load(BASE/f'distance/{t:03d}.npy')
        else:
            with np.load(file_at(BASE/'depth',t)) as f:
                r,_ = native_depth(f['z'],f['confidence'],idx,factor)
        sel = np.flatnonzero(fg&(r.ravel()>.25)&(r.ravel()<50))
        origin = origins[sel//SIZE**2]
        pts = origin+unit.reshape(-1,3)[sel]*r.ravel()[sel,None]
        tid,items = tracker.associate(pts,poses[t],t)
        log.append(items)
        occ = volume(pts,origin,rig,rig['mid'][2,3]-6.)
        with np.load(file_at(raw,t)) as a:
            oid,z = a['owner'],a['z']
        with np.load(file_at(data,t)) as b:
            v = b['votes']
            keep = (oid>=0)&((v&1)>0)&((v&4)==0)
            xy = b['flat']
            old = b['age']
            past = b['owner']
            z.flat[xy] = b['z']
        motion = keep&fg[oid]
        blocked = (z>occ+.20+.02*occ)&~motion
        reject = np.zeros(len(xy),bool)
        for age in np.unique(old):
            use = old==age
            reject[use] = cache[t-int(age)][past[use]]
        ids = np.zeros(len(fg),'uint16')
        ids[sel] = tid
        np.savez(file_at(out,t),motion=motion,track=np.where(motion,ids[oid],0),
                 candidate=occ<9999,blocked=blocked,reject=reject,source=sel.astype('i'),tid=tid)
    freeze(out,tracks=log,memory=digest(data/'frozen.json'),arm=arm,
           gmos=digest(CACHE/'mask_info.json'),source=manifest['source'],weights=manifest['weights'],
           lookahead='offline centered 5-frame mask, full clip allowed for cache',dynamic_history=False)


if __name__=='__main__':
    run(sys.argv[1])
