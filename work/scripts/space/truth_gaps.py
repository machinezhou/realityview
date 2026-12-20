"""Which unresolved pixels fall between samples on a locally supported surface? Evaluation only."""
import math
from pathlib import Path
from numba import njit,prange
from common import N,SIZE,np,camera,digest,meta,save,file_at
from environment import rig_table,setup_view
from paired_common import FC,OUT
from truth_match import REVIEW


@njit(cache=True)
def quad(x,y,z,m,d,tag,ids,vec,who,label,k,pu,pv,depth):
    dx,dy,dz = x-m[0,3],y-m[1,3],z-m[2,3]
    a = dx*m[0,0]+dy*m[1,0]+dz*m[2,0]
    b = dx*m[0,1]+dy*m[1,1]+dz*m[2,1]
    c = dx*m[0,2]+dy*m[1,2]+dz*m[2,2]
    h = math.sqrt(a*a+b*b)
    rho = math.atan2(h,c)*FC
    if rho>=SIZE/2-2:
        return -1
    u = math.floor((SIZE-1)*.5+rho*a/max(h,1.e-9))
    v = math.floor((SIZE-1)*.5+rho*b/max(h,1.e-9))
    r = math.sqrt(dx*dx+dy*dy+dz*dz)
    pts = np.empty((4,3),np.float64)
    for n in range(4):
        i,j = u+n%2,v+n//2
        if ids[j,i]!=who or tag[j,i]!=label or abs(d[j,i]-r)>.03+.018*r:
            return -1
        ax,ay,az = vec[j,i]
        q,w,e = ax*d[j,i]-dx,ay*d[j,i]-dy,az*d[j,i]-dz
        pz = depth+q*k[0,2]+w*k[1,2]+e*k[2,2]
        if pz<.25:
            return -1
        pts[n,0] = (q*k[0,0]+w*k[1,0]+e*k[2,0]-pu*(pz-depth))/pz
        pts[n,1] = (q*k[0,1]+w*k[1,1]+e*k[2,1]-pv*(pz-depth))/pz
        pts[n,2] = pz
        if max(abs(pts[n,0]),abs(pts[n,1]))>2:
            return -1
    # Nondegenerate triangle containing the exact Follow pixel centre.
    # The unused corner must also sit on its plane. Perspective depth
    # is interpolated as reciprocal Z, never by averaging RGB.
    for a,b,c,o in ((0,1,3,2),(0,2,3,1)):
        x0,y0,z0 = pts[a]
        x1,y1,z1 = pts[b]
        x2,y2,z2 = pts[c]
        x3,y3,z3 = pts[o]
        det = (x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
        if abs(det)<.02:
            continue
        l = (x2*y0-y2*x0)/det
        m1 = (x0*y1-y0*x1)/det
        if min(l,m1,1-l-m1)<.01:
            continue
        pred = (1-l-m1)/z0+l/z1+m1/z2
        if abs(1/pred-depth)>.012+.001*depth:
            continue
        l += (x3*(y2-y0)-y3*(x2-x0))/det
        m1 += (y3*(x1-x0)-x3*(y1-y0))/det
        if max(abs(l),abs(m1),abs(1-l-m1))>2 or 1-l-m1>=0 and l>=0 and m1>=0:
            continue
        fourth = (1-l-m1)/z0+l/z1+m1/z2
        if fourth>0 and abs(1/fourth-z3)<.01+.0008*depth:
            return v*SIZE+u
    return -1


@njit(cache=True,parallel=True)
def inspect(pos,times,group,z,sid,labels,mounts,delta,d,cat,ids,vec,f,k):
    witness = np.full(len(times),-1,np.int32)
    count = np.zeros(len(times),np.int32)
    for i in prange(len(times)):
        t = int(times[i])
        for s in range(t,max(-1,t-51),-1):
            p = pos[i]
            r = delta[t,s,group[i]]
            x,y,h = p[0]+r[0],p[1]+r[1],p[2]+r[2]
            for j in range(4):
                corner = quad(x,y,h,mounts[j],d[s,j],cat[s,j],ids[s,j],vec[j],sid[i],labels[i],
                              k,f[i]%832,f[i]//832,z[i])
                if corner>=0:
                    if not count[i]:
                        witness[i] = (s*4+j)*SIZE**2+corner
                    count[i] += 1
                    break
    return witness,count


def run():
    p = dict(np.load(REVIEW/'points.npz'))
    for name,record in [('matches','matches'),('visibility','verification')]:
        path = REVIEW/(name+'.npz')
        assert digest(path)==meta(REVIEW/(record+'.json'))['file']
        p.update(np.load(path))
    take = (~p['blind'])&~p['direct'][:,:3].any(1)&(p['z']<999)&(p['group']<4)&(p['sid']>=0)
    rig = camera()
    vec,_ = rig_table(rig)
    target = setup_view(rig,8)
    k = target[:3,:3].astype('d')@rig['mid_k'].T
    d,cat,ids = [np.empty((N,4,SIZE,SIZE),dt) for dt in ('f','B','H')]
    labels = meta(OUT/'labels.json')['frame_hashes']
    for t in range(N):
        assert digest(file_at(OUT/'source_truth',t))==labels[t][0]
        with np.load(file_at(OUT/'source_truth',t)) as b:
            d[t],cat[t],ids[t] = b['d'],b['category'],b['instance']
    witness,count = inspect(p['pos'][take],p['t'][take].astype('i'),p['group'][take],p['z'][take],
                            p['sid'][take],p['cat'][take],rig['mounts'],p['delta'],d,cat,ids,vec,p['f'][take],k)
    path = REVIEW/'gaps.npz'
    assert not path.exists()
    np.savez_compressed(path,i=np.flatnonzero(take),witness=witness,count=count)
    stats = dict(rows=int(take.sum()),between=int((witness>=0).sum()),repeat=int((count>=2).sum()),
                 code=digest(Path(__file__)),file=digest(path),verification=digest(REVIEW/'verification.json'))
    save(REVIEW/'gaps.json',stats)
    print(stats)


if __name__=='__main__':
    run()
