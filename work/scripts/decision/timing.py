"""Resolve cross-interval differences on evidence, never on lag alone."""
from numba import njit, prange
from yaw import relative
from shared import *
from evidence import observation, compare, supported, viewpoints


@njit(cache=True, parallel=True)
def select(t, keys, short, long, vec, eyes, cams, ages, dist, raw):
    why = np.zeros(len(keys), np.uint8)
    for i in prange(len(keys)):
        k = keys[i]
        o = eyes[k//PIX]
        v = vec[k]
        a, b = short[i], long[i]
        c = raw[t,k]
        gap = abs(a-b)
        # Only use the input poses as conditioning evidence for compatible
        # estimates. They are never extra votes to settle a contradiction.
        if gap <= .07 + .065*min(a,b):
            x, ax, _ = observation(t,6,o+a*v,v,c,cams,dist,raw)
            y, ay, _ = observation(t,min(t,30),o+b*v,v,c,cams,dist,raw)
            # A longer span can be less useful on a bend or behind an occluder.
            if y > .08 and ay >= .022 and ay*y > 1.12*ax*x:
                why[i] = 1
            continue
        evidence = compare(t,ages,o,v,a,b,c,c,cams,dist,raw)
        if supported(*evidence):
            why[i] = 2
        elif evidence[2] >= 2 and evidence[0] > evidence[1] + .4:
            why[i] = 3
        else:
            why[i] = 4
    return why


def main():
    s = Session("timing.py", "evidence.py")
    ref = s.prior("ground")
    old = s.record("raw.json")["source_range"]
    dist = np.empty((N,4*PIX),"f")
    raw = np.empty((N,4*PIX,3),"B")
    eyes = s.rig["mounts"][:,:3,3].astype("d")
    for t in range(N):
        dist[t] = np.load(checked(SRC / "raw" / f"{t:03d}.npy", old[t])).ravel()
        raw[t] = frame(t).reshape(-1,3)
        prior = distance("ground",ref,t)
        with np.load(checked(file_at(SRC/"ground",t), ref[t]["alternatives"])) as f:
            keys, short = f["key"], f["short"]
        d = prior.copy()
        why = np.empty(0,"B")
        ages = np.empty(0,"i")
        if len(keys):
            assert t > 6
            cams = relative(s.poses.astype("d"), t, np.arange(min(50,t)+1))[:,None] @ s.rig["mounts"]
            ages = viewpoints(cams, [h for h in (3,10,15,21,26,35,43,49) if h not in (6,min(t,30))])
            why = select(t,keys,short,prior.flat[keys],s.v.reshape(-1,3),eyes,cams,ages,dist,raw)
            retain = (why != 1) & (why != 2)
            d.flat[keys[retain]] = short[retain]
        assert np.array_equal(d>0,prior>0)
        path = file_at(OUT,t)
        np.savez_compressed(path, reason=why)
        s.write(t,d,changed=int((d!=prior).sum()), ages=ages.tolist(), trace=digest(path),
                counts=np.bincount(why,minlength=5).tolist())
    s.finish()


if __name__ == "__main__":
    main()
