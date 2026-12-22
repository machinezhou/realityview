"""Control for the one-sided fallback. All evidence tests are invariant to swapping candidates."""
from numba import njit, prange
from shared import *
from yaw import relative
from evidence import observation, viewpoints


@njit(cache=True)
def head_to_head(t, ages, eye, v, a, b, color, cams, dist, raw):
    p, q = eye+a*v, eye+b*v
    sa = sb = 0.
    na = nb = fa = fb = 0
    first_a = first_b = 100
    last_a = last_b = -1
    for h in ages:
        x,ax,ca = observation(t,h,p,v,color,cams,dist,raw)
        y,ay,cb = observation(t,h,q,v,color,cams,dist,raw)
        if x>=.1 and ax>=.022:
            na += 1
            sa += x
            first_a = min(first_a,h)
            last_a = max(last_a,h)
        if y>=.1 and ay>=.022:
            nb += 1
            sb += y
            first_b = min(first_b,h)
            last_b = max(last_b,h)
        fa += int(ca)
        fb += int(cb)
    return (sa,na,fa,last_a-first_a),(sb,nb,fb,last_b-first_b)


@njit(cache=True)
def advantage(x,y):
    # A model reporting free space can be wrong. Keep it separate from positive votes.
    return (x[1]>=2 and x[3]>=3 and x[0]>=.70 and x[0]>1.25*y[0]+.40 and
            x[1]>=y[1] and x[2]==0)


@njit(cache=True)
def decide(a,b,u,v):
    # +/-1 temporal evidence, +/-2 usable conditioning, +/-3 repeated disproof.
    # Zero: neither alternative earned a change to the input.
    if advantage(a,b):
        return -1
    if advantage(b,a):
        return 1
    reject_a = a[2]>=2 and a[1]==0
    reject_b = b[2]>=2 and b[1]==0
    if reject_a or reject_b:
        if reject_a and not reject_b and b[1]>=1 and b[2]==0:
            return 3
        if reject_b and not reject_a and a[1]>=1 and a[2]==0:
            return -3
        return 0
    # Conditioning is not another vote. Only compare when both original
    # baselines exhibit the surface and neither has stronger contrary evidence.
    if min(u,v)>0:
        if u>1.12*v and a[0]>=b[0] and a[2]==0:
            return -2
        if v>1.12*u and b[0]>=a[0] and b[2]==0:
            return 2
    return 0


@njit(cache=True)
def precision(x,angle,free):
    if free or angle<.022 or x<=.08:
        return 0.
    return angle*x


@njit(cache=True,parallel=True)
def select(t,keys,short,long,vec,eyes,cams,ages,dist,raw):
    reason = np.zeros(len(keys),np.int8)
    for i in prange(len(keys)):
        k = keys[i]
        o,v = eyes[k//PIX],vec[k]
        a,b,c = short[i],long[i],raw[t,k]
        u = precision(*observation(t,6,o+a*v,v,c,cams,dist,raw))
        w = precision(*observation(t,min(t,30),o+b*v,v,c,cams,dist,raw))
        # Very close estimates need no transfer when there is no measurable
        # difference in conditioning. Conflicts use a common set of witnesses.
        x = y = (0.,0,0,-1)
        if abs(a-b)>.07+.065*min(a,b):
            x,y = head_to_head(t,ages,o,v,a,b,c,cams,dist,raw)
        reason[i] = decide(x,y,u,w)
    return reason


def main():
    s = Session("symmetric.py","symmetry_batch.py","evidence.py")
    ref = s.prior("ground")
    old = s.record("raw.json")["source_range"]
    dist = np.empty((N,4*PIX),"f")
    raw = np.empty((N,4*PIX,3),"B")
    eyes = s.rig["mounts"][:,:3,3].astype("d")
    for t in range(N):
        dist[t] = np.load(checked(SRC/"raw"/f"{t:03d}.npy",old[t])).ravel()
        raw[t] = frame(t).reshape(-1,3)
        prior = distance("ground",ref,t)
        with np.load(checked(file_at(SRC/"ground",t),ref[t]["alternatives"])) as f:
            keys, short = f["key"], f["short"]
        d = prior.copy()
        why = np.empty(0,"i1")
        ages = np.empty(0,"i")
        if len(keys):
            assert t>6
            cams = relative(s.poses.astype("d"),t,np.arange(min(50,t)+1))[:,None] @ s.rig["mounts"]
            ages = viewpoints(cams,[h for h in (3,10,15,21,26,35,43,49) if abs(h-min(t,30))>=2])
            why = select(t,keys,short,prior.flat[keys],s.v.reshape(-1,3),eyes,cams,ages,dist,raw)
            d.flat[keys[why<0]] = short[why<0]
        assert np.array_equal(d>0,prior>0)
        path = file_at(OUT,t)
        np.savez_compressed(path,reason=why)
        s.write(t,d,changed=int((d!=prior).sum()),ages=ages.tolist(),trace=digest(path),
                counts=np.bincount(why+3,minlength=7).tolist(),unresolved=int((why==0).sum()))
    s.finish(policy="Symmetric challenges to the inherited ground source. Zero preserves input as unresolved.")


if __name__=="__main__":
    main()
