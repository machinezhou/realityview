"""Re-test planar misses using actual triangles of source samples, at every past instant."""
import math
from yaw import relative,rotate,source_xy
from numba import njit, prange
from common import N, SIZE, np, cv, freeze, verify, digest, file_at
from environment import CAND, STUDY, grid_for
from paired_common import FC
from env_history import HIST
from env_shift import SHIFT
from env_visibility import inspect
from env_recheck import change
from recover_samples import SAMPLES,H,W,HORIZON,isolated,load_rig,inputs
from recover_sight import SIGHT,known_depth,corridor
from recover_volume import level,blocked

FACES = STUDY/'recovery_planes8'


@njit(cache=True)
def footprint(pu,pv,s,x,y,h,cam,vec,ds,k,org,j,transform):
    # Look in the source image around the requested physical point. Accept
    # only a direct hit, or a literal intersection with a measured triangle.
    m = cam[j]
    dx,dy,dz = x-m[0,3],y-m[1,3],h-m[2,3]
    a = dx*m[0,0]+dy*m[1,0]+dz*m[2,0]
    b = dx*m[0,1]+dy*m[1,1]+dz*m[2,1]
    c = dx*m[0,2]+dy*m[1,2]+dz*m[2,2]
    q = math.sqrt(a*a+b*b)
    rho = math.atan2(q,c)*FC
    if rho>SIZE*.5-2:
        return -1,0.,0.,0
    u = math.floor((SIZE-1)*.5+rho*a/max(q,1.e-9))
    v = math.floor((SIZE-1)*.5+rho*b/max(q,1.e-9))
    best = 1.e6
    owner,depth,kind = -1,0.,0
    # Subpixel rounding of cube-face directions can shift the enclosing cell.
    corners = np.empty((4,4),np.float64)
    for offy in (0,-1,1):
        for offx in (0,-1,1):
            x0,y0 = u+offx,v+offy
            if x0<0 or y0<0 or x0>=SIZE-1 or y0>=SIZE-1:
                continue
            usable = True
            for i in range(4):
                uu,vv = x0+i%2,y0+i//2
                d = ds[j,vv,uu]
                if d<.25 or d>65:
                    usable = False
                    break
                ax,ay = rotate(transform,vec[j,vv,uu,0],vec[j,vv,uu,1])
                xx = m[0,3]+d*ax-org[0]
                yy = m[1,3]+d*ay-org[1]
                zz = m[2,3]+d*vec[j,vv,uu,2]
                if abs(zz-h)>.024:
                    usable = False
                    break
                zz -= org[2]
                z = xx*k[0,2]+yy*k[1,2]+zz*k[2,2]
                if z<.25:
                    usable = False
                    break
                du = (xx*k[0,0]+yy*k[1,0]+zz*k[2,0])/z-pu
                dv = (xx*k[0,1]+yy*k[1,1]+zz*k[2,1])/z-pv
                if max(abs(du),abs(dv))>16:
                    usable = False
                    break
                corners[i,0],corners[i,1],corners[i,2],corners[i,3] = du,dv,z,(j*SIZE+vv)*SIZE+uu
            if not usable:
                continue
            for i in (1,2):
                ax,ay,az,ai = corners[0]
                bx,by,bz,bi = corners[i]
                cx,cy,cz,ci = corners[3]
                det = (bx-ax)*(cy-ay)-(cx-ax)*(by-ay)
                if abs(det)<.0001:
                    continue
                wb = (cx*ay-cy*ax)/det
                wc = (ax*by-ay*bx)/det
                wa = 1-wb-wc
                if min(wa,wb,wc)<-1.e-6:
                    continue
                z = 1/(wa/az+wb/bz+wc/cz)
                if abs(z-s)>.025+.004*s:
                    continue
                for l in (0,i,3):
                    du,dv,rz,idx = corners[l]
                    direct = max(abs(du),abs(dv))<=.5 and abs(rz-s)<.025+.003*s
                    rank = math.sqrt(du*du+dv*dv)+.012*abs(det)
                    if not direct:
                        rank += 1
                    if rank<best:
                        best = rank
                        depth,owner,kind = (rz if direct else z),int(idx),(3 if direct else 4)
            if best<1.:
                return owner,depth,best,kind
    return owner,depth,best,kind


@njit(cache=True,parallel=True)
def retest(t,f,z,ref,grid,org,cams,dist,vec,k,raw,guards,limit,priority,transforms):
    result = np.zeros((len(f),8),np.float32)
    for i in prange(len(f)):
        s = z[i]
        g = grid[f[i]]
        if s<=0 or blocked(g,org,s,limit):
            continue
        u,v = f[i]%W,f[i]//W
        x,y,h = org[0]+s*g[0],org[1]+s*g[1],org[2]+s*g[2]
        # A nearer measured obstacle in the immediate target neighbourhood
        # protects thin rails and discontinuities. Test physical height,
        # rather than penalising the depth slope of a flat patch.
        safe = True
        adj = 0
        for dy in range(-1,2):
            for dx in range(-1,2):
                if 0<=u+dx<W and 0<=v+dy<H:
                    other = (v+dy)*W+u+dx
                    if ref[other]>0:
                        dh = org[2]+ref[other]*grid[other,2]-h
                        if dh>.15:
                            safe = False
                        if abs(dh)<.035:
                            adj += 1
        if not safe or adj<4:
            continue
        obs = inspect(x,y,h,cams[0],dist[t],FC,True)
        if obs<0 or (obs&2 and not obs&4):
            continue
        # No unconfirmed foreground: actually re-test the ray through each
        # protected region, not the distance of the intervening low camera.
        gap,total,steps = corridor(t,g,org,s,cams,dist,priority)
        if gap<0 or gap>2.05 or total>2.65:
            continue
        best,last,first = 1.e5,0,51
        key,age,kind,dep = -1,0,0,0.
        votes = 0
        for lag in range(len(cams)):
            # The point has the same world position at capture and query.
            a,b = source_xy(transforms[lag],x,y)
            if change(guards[t-lag],a,b):
                continue
            choice,depth,rank,style = -1,0.,1.e4,0
            for j in range(4):
                sid,zz,cost,opt = footprint(u,v,s,x,y,h,cams[lag],vec,dist[t-lag],k,org,j,transforms[lag])
                if sid>=0 and cost<rank:
                    choice,depth,rank,style = sid,zz,cost,opt
            if choice<0 or rank>5.:
                continue
            if key>=0:
                diff = 0.
                for c in range(3):
                    diff += abs(float(raw[t-lag,choice,c])-float(raw[t-age,key,c]))
                if diff>72:
                    continue
            votes += 1
            last,first = lag,min(first,lag)
            score = rank+.009*lag
            if score<best:
                best,key,age,kind,dep = score,choice,lag,style,depth
            if votes>=7 and last-first>=9 and best<.45:
                break
        if votes<2 or last-first<2 or (gap>1 and votes<4):
            continue
        if first>0 and (votes<3 or last-first<4):
            continue
        if blocked(g,org,dep,limit):
            continue
        result[i,0] = key
        result[i,1] = age
        result[i,2] = dep
        result[i,3] = kind
        result[i,4] = votes
        result[i,5] = gap
        result[i,6] = best
        result[i,7] = adj
    return result


def run():
    isolated()
    assert verify(SIGHT)['prior']==digest(SAMPLES/'frozen.json')
    for path in (SAMPLES,HIST,CAND,SHIFT):
        verify(path)
    rig,poses,view,k,vec,_ = load_rig()
    dist,raw,guard = inputs()
    grid = grid_for(rig).reshape(-1,3)
    history = []
    FACES.mkdir()
    n = np.zeros(5,'int64')
    for t in range(N):
        limit = level(t,dist[t],vec,rig['mounts'],poses,history)
        with np.load(file_at(SAMPLES,t)) as a,np.load(file_at(SIGHT,t)) as b, \
             np.load(file_at(CAND,t)) as c,np.load(file_at(HIST,t)) as hist:
            f,r,mesh = a['f'],a['rows'],a['mesh']
            left = b['decision']<=0
            hfield = np.zeros(H*W,'f')
            hfield[c['f8'][hist['i']]] = hist['z']
            hz = hfield[f]
        ref = known_depth(t,rig,view,vec,dist[t])[1].ravel()
        source = np.stack((mesh,r[:,2],r[:,11],hz))
        z = np.where(source>0,source,1.e4).min(0)
        z[z==1.e4] = 0
        ref[f] = z
        height = view[2,3]+grid[f,2]*z
        take = left&(z>0)&(abs(height)<.23)
        steps = np.arange(min(t,HORIZON)+1)
        transforms = relative(poses,t,steps)
        cams = transforms[:,None]@rig['mounts']
        cams[0] = rig['mounts']
        pref = [v for v in (3,8,14,21,30,40,50) if v<=t]
        priority = np.asarray(pref+[v for v in steps[1:] if v not in pref],'i')
        values = retest(t,f[take],z[take],ref,grid,view[:3,3],cams,dist,vec,k,raw,guard,limit,priority,transforms)
        keep = values[:,3]>0
        out = values[keep]
        n += np.bincount(out[:,3].astype('i'),minlength=5)
        np.savez_compressed(file_at(FACES,t),flat=f[take][keep],owner=out[:,0].astype('i'),age=out[:,1].astype('B'),
                 z=out[:,2],kind=out[:,3].astype('B'),evidence=out[:,4:],limit=limit)
    freeze(FACES,back=8,future=0,horizon=HORIZON,prior=digest(SIGHT/'frozen.json'),
           shift=digest(SHIFT/'frozen.json'),fields=['votes','gap','cost','adjacent'])
    print('Repeated low surface points and faces',n[3:])


if __name__=='__main__':
    run()
