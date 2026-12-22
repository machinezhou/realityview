"""Local geometry consent: every write has evidence at its own final depth."""
import numpy as np
from numba import njit, prange
from yaw import relative
from night_policy import diff
from evidence import compare, viewpoints
from shared import *


@njit(cache=True)
def accepts(votes):
    a,b,n,m,fa,fb,span = votes
    return (m >= 3 and m >= n and span >= 6 and fb == 0 and
            b > 1.35*a+.48 and b > 1.05)


@njit(cache=True, parallel=True)
def anchors(t, keys, trial, field, vec, eyes, ground, cams, ages, dist, raw):
    out = np.zeros(field.size, np.float32)
    for i in prange(len(keys)):
        k = keys[i]
        d = field[k]
        eye = eyes[k//PIX]
        h = eye[2]+vec[k,2]*d-ground
        if not (4 < d < 68 and .25 < h < 6):
            continue
        shift = trial[i]/d-1
        if not .018 < abs(shift) <= .16:
            continue
        color = raw[t,k]
        test = compare(t,ages,eye,vec[k],d,trial[i],color,color,cams,dist,raw)
        if accepts(test):
            out[k] = shift
    return out


@njit(cache=True)
def similar(k, p, field, im):
    return abs(field[p]-field[k]) < .06+.055*field[k] and diff(im[k],im[p]) <= 66


@njit(cache=True, parallel=True)
def propagate(t, keys, field, delta, proposed, vec, eyes, cams, ages, dist, raw):
    out = field.copy()
    why = np.zeros(len(keys),np.uint8)
    for i in prange(len(keys)):
        k = keys[i]
        d = field[k]
        im = raw[t]
        # Need a coherent path to adjacent support. Do not extrapolate
        # through a missing return, a colour contour or a depth jump.
        num = weight = squared = 0.
        n = 0
        for dy in range(-5,6):
            for dx in range(-5,6):
                p = k+dy*768+dx
                if delta[p] == 0 or p == k:
                    continue
                length = max(abs(dx),abs(dy))
                connected = True
                for step in range(1,length+1):
                    q = k+round(dy*step/length)*768+round(dx*step/length)
                    if not similar(k,q,field,im):
                        connected = False
                        break
                if not connected:
                    continue
                w = 1/(1+.08*(dx*dx+dy*dy))
                n += 1
                num += w*delta[p]
                squared += w*delta[p]**2
                weight += w
        if n < 5 or weight < 2.4:
            continue
        mean = num/weight
        if squared/weight-mean*mean > .00065 or abs(mean) < .022:
            continue
        if proposed[k] > 0 and (proposed[k]-d)*mean < 0:
            why[i] = 1
            continue
        shift = min(.075,max(-.075,mean))
        # Check the exact float32 written, including clipping. No centre
        # evidence means abstention, even when the surroundings agree.
        z = np.float32(d*(1.+shift))
        c = im[k]
        votes = compare(t,ages,eyes[k//PIX],vec[k],d,z,c,c,cams,dist,raw)
        if not accepts(votes):
            why[i] = 2
            continue
        why[i] = 3 if delta[k] != 0 else 4
        out[k] = z
    return out,why


def main():
    s = Session("local.py","evidence.py","../surfaces/protocol.json")
    old = s.prior("upper")
    seed = s.record("search/freeze.json")
    assert seed["inputs"]["camera"] == s.meta["streams"] and seed["lookahead"] == 0
    assert seed["inputs"]["a/native5/pose.npy"] == s.meta["pose"]
    assert seed["code"]["work/scripts/surfaces/protocol.json"] == digest(HERE.parent/"surfaces/protocol.json")
    used = meta(HERE.parent/"surfaces/protocol.json")["lags"]
    reserved = (3,7,11,15,17,21,24,29,33,36,40,44,48)
    assert not set(used).intersection(reserved)
    eyes = s.rig["mounts"][:,:3,3].astype("d")
    ground = float(s.rig["mid"][2,3]-6)
    vec = s.v.reshape(-1,3)
    dist = np.empty((N,4*PIX),"f")
    raw = np.empty((N,4*PIX,3),"B")
    for t in range(N):
        field = distance("upper",old,t)
        raw[t] = frame(t).reshape(-1,3)
        dist[t] = field.ravel()
        cams = relative(s.poses.astype("d"),t,np.arange(min(50,t)+1))[:,None] @ s.rig["mounts"]
        ages = viewpoints(cams,reserved)
        with np.load(checked(file_at(SRC/"search",t),seed["frames"][t]["sha"])) as f:
            pick = f["kind"] == 1
            keys = f["key"][pick]
            alt = f["range"][pick].astype("f")
        delta = anchors(t,keys,alt,dist[t],vec,eyes,ground,cams,ages,dist,raw)
        # Only proposals from the archived search are reused. Previous
        # neighbours, approvals and decisions never enter the test.
        proposed = np.zeros_like(delta)
        proposed[keys] = alt
        candidates = np.stack([cv.dilate(a,np.ones((11,11),"B")) for a in
                               (delta.reshape(field.shape)!=0).astype("B")]).astype(bool)
        candidates[:,:5] = candidates[:,-5:] = False
        candidates[:,:,:5] = candidates[:,:,-5:] = False
        h = eyes[:,None,None,2]+s.v[...,2]*field-ground
        active = np.flatnonzero(candidates & (field>4) & (field<68) & (h>.25) & (h<6)).astype("i")
        result, why = propagate(t,active,dist[t],delta,proposed,vec,eyes,cams,ages,dist,raw)
        d = result.reshape(field.shape)
        assert (d!=field).sum() == (why>=3).sum() and np.array_equal(d>0,field>0)
        path = file_at(OUT,t)
        np.savez_compressed(path, key=active, reason=why, anchors=np.flatnonzero(delta).astype("i"))
        s.write(t,d,changed=int((d!=field).sum()), anchors=int((delta!=0).sum()),
                ages=ages.tolist(), trace=digest(path), counts=np.bincount(why,minlength=5).tolist())
    s.finish()


if __name__ == "__main__":
    main()
