"""Transfer an upper scale only within a supported bearing and depth stratum."""
from numba import njit, prange
from night_refine import wide_table
from common import rays
from yaw import relative
from evidence import compare, viewpoints
from shared import *


def validated_factor(train, hold):
    if len(train) < 32 or len(hold) < 24:
        return 1.
    m = np.median(train)
    scatter = np.median(abs(train-m))
    # Hold out entire cells. The two halves must indicate the same scale
    # independently of the decision to include a given target ray.
    if abs(m) > np.log(1.15) or abs(m) < .008 or scatter > .06:
        return 1.
    if abs(np.median(hold)-m) > .5*abs(m) or np.median(abs(hold-m)) >= .9*np.median(abs(hold)):
        return 1.
    return np.exp(m)


def propose(main, q, wide, score, index, wid, upper, sector, active):
    mask = upper & (main > 0) & (q > .2) & (score > .2) & (wide > 0)
    anchor = np.flatnonzero(mask)
    if not len(anchor) or not len(active):
        return np.ones(len(active), "f"), 0
    # Do not count multiple samples of either tangent pixel. Group by
    # measured range before fitting to avoid transferring near bias to far rays.
    for ids in (index, wid):
        anchor = anchor[np.unique(ids.flat[anchor], return_index=True)[1]]
    tile = wid.flat[anchor] % (504*294)
    group = ((tile//504//12 + tile%504//12) % 2).astype(bool)
    log_bias = np.log(main.flat[anchor]/wide.flat[anchor])
    def code(k):
        return sector.flat[k]*32 + np.floor(2*np.log2(wide.flat[k])).astype("i")
    src, dst = code(anchor), code(active)
    factor = np.ones(len(active), "f")
    groups = 0
    for g in np.intersect1d(src, dst):
        select = src == g
        scale = validated_factor(log_bias[select & ~group], log_bias[select & group])
        if scale != 1:
            factor[dst == g] = scale
            groups += 1
    return factor, groups


@njit(cache=True, parallel=True)
def transfer(t, keys, baseline, trial, alt, score, vec, eye, cams, ages, dist, raw):
    reason = np.zeros(len(keys), np.uint8)
    for i in prange(len(keys)):
        k = keys[i]
        a, b = baseline[i], trial[i]
        if a == b or not .25 < b <= 120:
            continue
        c = raw[t,k]
        sa,sb,na,nb,fa,fb,_ = compare(t,ages,eye[k//PIX],vec[k],a,b,c,c,cams,dist,raw)
        if fb > 0 or (na > 0 and sa > sb+.15):
            reason[i] = 1
            continue
        corroborated = nb >= 2 and sb > sa+.30
        # The alternate estimate shares the same current image. Use it as
        # a consistency check only, never as another independent temporal vote.
        consistent = (score[i] > .14 and .25 < alt[i] <= 120 and
                      abs(alt[i]-b) < min(.10*b,abs(alt[i]-a)))
        if corroborated or (consistent and nb > 0 and sb >= sa):
            reason[i] = 2 if corroborated else 3
        else:
            reason[i] = 4
    return reason


def main():
    s = Session("upper.py","evidence.py")
    ref = s.prior("timing")
    upper_manifest = s.record("sources/manifest.json")
    up_input = s.record("sources/input.json")
    assert upper_manifest["input"] == s.inputs["sources/input.json"]
    for k in ("joint","wide","upper"):
        spec = verify(SRC/k)
        assert spec["lookahead"] == 0 and digest(SRC/k/"frozen.json") == up_input["raw"][k]
        s.record(k+"/frozen.json")
    _, idx, fac, _ = setup(s.rig)
    unit, valid = rays()
    wid, wf = wide_table(s.rig,s.v,valid)
    up = (wid>=0) & ((wid//(504*294))%2==0) & (s.v[...,2]>0)
    mask = up & (idx<0)
    assert np.array_equal(mask, np.load(checked(SRC/"sources/mask.npy",upper_manifest["mask"])))
    other = np.where(up,(wid//(2*504*294))*504*294 + wid%(504*294),-1)
    sector = np.floor((np.arctan2(unit[...,0],unit[...,2])+np.pi)/np.deg2rad(20)).astype("i")
    sector = sector[None] + np.arange(4)[:,None,None]*20
    eyes = s.rig["mounts"][:,:3,3].astype("d")
    dist = np.empty((N,4*PIX),"f")
    raw = np.empty((N,4*PIX,3),"B")
    for t in range(N):
        prior = distance("timing",ref,t)
        d = prior.copy()
        obj = upper_manifest["frames"][t]["arms"]["raw"]
        with np.load(checked(file_at(SRC/"sources/raw",t),obj["sha"])) as f:
            d[mask] = f["d"]
        # Witnesses use the unscaled upper returns, not yesterday's correction.
        dist[t] = d.ravel()
        raw[t] = frame(t).reshape(-1,3)
        main, q = read_field("joint",t,idx,fac)
        wide, score = read_field("wide",t,wid,wf)
        pair, conf = read_field("upper",t,other,wf)
        keys = np.flatnonzero(mask & (d>0) & (d==wide)).astype("i")
        scale, groups = propose(main,q,wide,score,idx,wid,up,sector,keys)
        a = d.flat[keys]
        b = a*scale
        cams = relative(s.poses.astype("d"),t,np.arange(min(50,t)+1))[:,None] @ s.rig["mounts"]
        ages = viewpoints(cams,(3,10,15,21,26,35,43,49))
        why = transfer(t,keys,a,b,pair.flat[keys],conf.flat[keys],s.v.reshape(-1,3),eyes,cams,ages,dist,raw)
        accept = (why==2) | (why==3)
        d.flat[keys[accept]] = b[accept]
        assert np.array_equal(d>0,prior>0) and not ((d!=prior) & ~mask).any()
        p = file_at(OUT,t)
        np.savez_compressed(p, key=keys, reason=why, scale=scale)
        s.write(t,d,changed=int((d!=prior).sum()),groups=groups,trace=digest(p),
                counts=np.bincount(why,minlength=5).tolist())
    s.finish()


if __name__ == "__main__":
    main()
