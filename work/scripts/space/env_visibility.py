"""8 m only. Visibility from finite current source samples, no class or target data."""
import math
from numba import njit, prange
from common import (np,N,BASE,camera,file_at,verify,freeze,isolate,digest)
from environment import (CAND,STUDY,GEOM,CHECKED,setup_view,grid_for,check_sources)
from paired_common import FC

VIS = STUDY/'env_visibility8'


@njit(cache=True)
def inspect(x,y,z,mounts,ranges,focal,endpoint):
    # 1: at least one free central ray and another free neighbour.
    # 2: all available samples of at least one footprint certify free space.
    # 4: matched source distance, 8: all available samples are nearer in one view.
    n = ranges.shape[1]
    flags = 0
    seen = False
    for j in range(4):
        m = mounts[j]
        dx,dy,dz = x-m[0,3],y-m[1,3],z-m[2,3]
        a = dx*m[0,0]+dy*m[1,0]+dz*m[2,0]
        b = dx*m[0,1]+dy*m[1,1]+dz*m[2,1]
        c = dx*m[0,2]+dy*m[1,2]+dz*m[2,2]
        h = math.sqrt(a*a+b*b)
        if c<-.09*h:
            continue
        rho = math.atan2(h,c)*focal
        if rho>=n/2:
            continue
        u = (n-1)/2+rho*a/max(h,1.e-9)
        v = (n-1)/2+rho*b/max(h,1.e-9)
        d = math.sqrt(h*h+c*c)
        eps = .09+.014*d if endpoint else .018+.0015*d
        through = valid = 0
        centre = False
        near = 0
        for k in range(4):
            i,g = math.floor(u)+k%2,math.floor(v)+k//2
            if (i-(n-1)/2)**2+(g-(n-1)/2)**2 >= (n/2)**2:
                continue
            seen = True
            valid += 1
            obs = ranges[j,g,i]
            if obs>d+eps:
                through += 1
                if round(u)==i and round(v)==g:
                    centre = True
            elif obs>.25 and obs<d-eps:
                near += 1
            elif obs>.25:
                flags |= 4
        if not valid:
            continue
        if through==valid:
            flags |= 3
            if not endpoint:
                return flags
        elif through>=2 and centre:
            flags |= 1
        if near==valid:
            flags |= 8
    return flags if seen else -1


@njit(cache=True)
def sight(ray,s,org,mounts,ranges,focal):
    # Stop just before the measured surface. A continuously sampled line of
    # sight is never inferred merely from finding RGB at the endpoint.
    px,py,pz = ray
    length = s*math.sqrt(px*px+py*py+pz*pz)
    stop = 1-(.12+.009*length)/length
    steps = max(1,math.ceil(min(length,32.)/.21+max(0.,length-32.)/.55))
    status = 2
    blind = 0
    for n in range(steps,0,-1):
        t = n/steps*s*stop
        x,y,z = org[0]+px*t,org[1]+py*t,org[2]+pz*t
        ego = -2.6<x<2.65 and abs(y)<1.25
        if ego and z<1.85:
            return 0,1
        mask = inspect(x,y,z,mounts,ranges,focal,False)
        if mask<0 and ego and z>=1.85:
            blind = 1
            continue
        if mask<0 or not (mask&1):
            return 0,2
        if not (mask&2):
            status = 1
    return status,blind


@njit(cache=True,parallel=True)
def select(f,z,mode,hz,sky,rays,org,mounts,ranges,focal):
    out = np.zeros((len(f),5),np.int16)
    for i in prange(len(f)):
        ray = rays[f[i]]
        use = int(mode[i])
        s = z[i]
        if not use and hz[i]>0:
            use = 5
            s = hz[i]
        elif not use and sky[i]>=0:
            use = 6
            s = 98/math.sqrt(ray[0]**2+ray[1]**2+ray[2]**2)
        out[i,0] = use
        if not use:
            continue
        x,y,h = org[0]+ray[0]*s,org[1]+ray[1]*s,org[2]+ray[2]*s
        if -2.6<x<2.65 and abs(y)<1.25 and h<1.85:
            out[i,2] = 1
            continue
        # Veto a past surface if a current lens shows free space there.
        if use!=6:
            v = inspect(x,y,h,mounts,ranges,focal,True)
            out[i,3] = v
            if use==5 and (v<0 or v&2):
                out[i,2] = 3
                continue
        status,reason = sight(ray,s,org,mounts,ranges,focal)
        out[i,1],out[i,2] = status,reason
        if z[i]>0 and hz[i]>0 and abs(z[i]-hz[i])<.075+.012*s:
            out[i,4] = 1
    return out


def run():
    isolate()
    rig = camera()
    check_sources()
    ref = verify(CAND)
    assert ref['baseline']==digest(CHECKED/'frozen.json') and ref['geometry']==digest(GEOM/'index.json')
    assert 8 in ref['views'] and ref['future']==0
    grid = grid_for(rig).reshape(-1,3)
    origin = setup_view(rig,8)[:3,3]
    VIS.mkdir()
    for t in range(N):
        d = np.load(BASE/f'distance/{t:03d}.npy')
        with np.load(file_at(CAND,t)) as a:
            f,z,mode,hz,sky = [a[k+'8'] for k in ('f','z','mode','hz','sky')]
        result = select(f,z,mode,hz,sky,grid,origin,rig['mounts'],d,FC)
        np.savez(file_at(VIS,t),decision=result.astype('int8'))
    freeze(VIS,candidates=digest(CAND/'frozen.json'),back=8,future=0)
    print('8 m visibility ready',N)


if __name__=='__main__':
    run()
