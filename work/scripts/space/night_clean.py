"""Do not let a short run of matching historical colours certify a static track."""
from numba import njit,prange
from common import np,BASE,N,frame,file_at,verify,digest,freeze,camera
from night_scene import ledger,HW,PIX
from environment import STUDY,grid_for,rig_table
from night_policy import sample,diff
from recover_samples import isolated
from roadview import setup_view
from yaw import relative


@njit(cache=True,parallel=True)
def stale(t,f,ids,age,depth,grid,eye,cams,dist,raw,changing,visual):
    reject = np.zeros(len(f),np.uint8)
    for q in prange(len(f)):
        h = age[q]
        if h==0:
            continue
        dx,dy,dz = grid[f[q]]
        r = depth[q]
        x,y,z = eye[0]+dx*r,eye[1]+dy*r,eye[2]+dz*r
        rgb = raw[t-h,ids[q]]
        # Re-express the sample at acquisition time. Old translating supports
        # must not become static geometry when the target camera has moved.
        a,b = x-cams[h,4,0,3],y-cams[h,4,1,3]
        u = round((cams[h,4,0,0]*a+cams[h,4,1,0]*b)*5)+320
        v = round((cams[h,4,0,1]*a+cams[h,4,1,1]*b)*5)+320
        motion = 0<=u<640 and 0<=v<640 and changing[t-h,u,v] and .18<z<4.2
        agrees,empty,changed,span = 0,0,0,0
        for k in (0,2,5,9,14,20,28,38,50):
            if k>t:
                break
            if k==h:
                continue
            hit,conflict,seen = False,False,False
            for j in range(4):
                p,d = sample(cams[k,j],x,y,z,False)
                if p<0:
                    continue
                i,l = p//768,p%768
                tolerance = .08+d*(.055 if visual else .012)
                s = dist[t-k,j,i,l]
                if s>.25 and abs(d-s)<tolerance:
                    seen = True
                    if diff(raw[t-k,j*PIX+p],rgb)<63:
                        hit = True
                        break
                elif s>d+2*tolerance:
                    # Neighbour support protects thin foreground edges.
                    if min(dist[t-k,j,i+1,l],dist[t-k,j,i-1,l],
                           dist[t-k,j,i,l+1],dist[t-k,j,i,l-1])>d+tolerance:
                        conflict = True
            if hit:
                agrees += 1
                span = max(span,abs(h-k))
            elif k<h and conflict:
                empty += 1
                if k==0:
                    reject[q] = 1
                    break
            elif k<h and seen:
                changed += 1
        if reject[q]:
            continue
        if empty>=2 or (changed>=2 and changed>agrees):
            reject[q] = 2
        elif motion and span<8:
            reject[q] = 3
        elif .18<z<4.2 and span<6 and (empty or changed or not agrees):
            reject[q] = 4
    return reject


@njit(cache=True,parallel=True)
def tangent(t,flat,grid,eye,height,cams,d,raw,first,current,visual):
    # The true location is queried in raw views. An analytic plane alone
    # never creates a colour. Require a second corroborating measurement.
    out = np.zeros((len(flat),3),np.float32)
    for l in prange(len(flat)):
        p = flat[l]
        dx,dy,dz = grid[p]
        if dz>=-.10:
            continue
        s = (height-eye[2])/dz
        if s>40 or (first[p]>0 and first[p]+.65+.035*s<s):
            continue
        if current[p]>0 and current[p]+.22+.045*s<s:
            continue
        x,y = eye[0]+dx*s,eye[1]+dy*s
        source = -1
        age = 0
        votes = 0
        conflict = False
        for lag in (0,2,4,7,10,14,18,23,29,36,43,50):
            if lag>t:
                break
            good = False
            for j in range(4):
                i,dist = sample(cams[lag,j],x,y,height,False)
                if i<0:
                    continue
                a,b = i//768,i%768
                r = d[t-lag,j,a,b]
                tol = .09+dist*(.067 if visual else .018)
                if r<=.25 or abs(dist-r)>tol:
                    if lag==0 and r>dist+tol*2:
                        conflict = True
                    continue
                if min(d[t-lag,j,a-1,b],d[t-lag,j,a+1,b],d[t-lag,j,a,b-1],
                       d[t-lag,j,a,b+1])<dist-2*tol:
                    continue
                if source<0:
                    source,age = j*PIX+i,lag
                    good = True
                elif diff(raw[t-age,source],raw[t-lag,j*PIX+i])<51:
                    good = True
                if good:
                    votes += 1
                    break
            if lag==0 and conflict and not good:
                break
            if votes>=2 and age==0:
                out[l,0],out[l,1],out[l,2] = source,age,s
                break
    return out


def run():
    isolated()
    visual = (BASE/'scene').exists()
    path = BASE/('final' if visual else 'control')
    prior = BASE/('scene' if visual else 'oracle')
    output = BASE/('clean' if visual else 'checked')
    spec = verify(path)
    original = verify(prior)
    assert spec['prior']==digest(prior/'frozen.json') and original['visual']==visual
    poses = np.load(STUDY/'native5/pose.npy').astype('d')
    rig = camera()
    view = setup_view(rig,8)
    vec,_ = rig_table(rig)
    grid = grid_for(rig).reshape(-1,3)
    dist = np.stack([np.load(BASE/f'distance/{t:03d}.npy',mmap_mode='r') for t in range(N)])
    raw = np.stack([frame(t).reshape(-1,3) for t in range(N)])
    motion = np.stack([np.load(file_at(STUDY/'shift_guard8',t))['dynamic'] for t in range(N)])
    counts = np.zeros(6,'int64')
    for t in range(N):
        tx = relative(poses,t,np.arange(min(50,t)+1))
        cams = tx[:,None]@np.concatenate([rig['mounts'],np.eye(4)[None]])
        with np.load(file_at(path,t)) as packed,np.load(file_at(prior,t)) as geometry:
            old = dict(packed)
            first,solid = geometry['first'].astype('f'),geometry['envelope'].astype('f')
        z,p,age,_,_,_ = ledger(t,dist[t],vec,rig,view)
        f,i,h,s,status,cur = [old[k] for k in ('added','owner','age','z','status','current')]
        why = stale(t,f,i,h,s,grid,view[:3,3],cams,dist,raw,motion,visual)
        status.flat[f[why!=0]] = 7
        # Only query locations which lacked colour in the original projection.
        # Dynamic envelopes remain occluders even when their tops have no RGB.
        query = (p<0)&(solid==0)&((status==7)|(status==0))
        flat = np.flatnonzero(query).astype('i')
        current = np.zeros(HW,'f')
        k = cur[cur>=0]
        xyz = rig['mounts'][k//PIX,:3,3]+vec.reshape(-1,3)[k]*dist[t].ravel()[k,None]
        current[cur>=0] = (xyz-view[:3,3])@view[:3,2]
        g = tangent(t,flat,grid,view[:3,3],view[2,3]-6,cams,dist,raw,
                    first.ravel(),current.ravel(),visual)
        supported = g[:,2]>0
        bonus = flat[supported]
        a,b,c = g[supported].T
        status.flat[bonus] = 8
        change = {}
        for name,x,y in zip(('added','owner','age','z'),(f,i,h,s),(bonus,a,b,c)):
            change[name] = np.concatenate([x[why==0],y.astype(x.dtype)])
        assert len(np.unique(change['added']))==len(change['added'])
        np.savez(file_at(output,t),**change,removed=old['removed'],status=status,current=cur,why=why)
        counts[:5] += np.bincount(why,minlength=5)
        counts[5] += len(bonus)
    freeze(output,lookahead=0,visual=visual,prior=digest(path/'frozen.json'),counts=counts.tolist())
    print('keep, free, conflicts, moving, weak, same-time ground',counts)

if __name__=='__main__':
    run()
