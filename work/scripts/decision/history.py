"""Bidirectional challenges to occupied pixels. Compare both on the same witnesses."""
from numba import njit, prange
from environment import grid_for
from env_recheck import change
from night_policy import diff, sample
from night_clean import stale
from recover_samples import project
from yaw import relative
from shared import *
from evidence import compare, viewpoints, observation

SEARCH = (1,5,10,15,20,25,30,35,40,45,50)
CHECK = (3,8,13,18,23,28,33,38,43,48)
assert min(abs(x-y) for x in SEARCH for y in CHECK) >= 2


@njit(cache=True)
def vehicle_zone(x, motion, ground):
    return .18 < x[2]-ground < 4.2 and change(motion,x[0],x[1])


@njit(cache=True)
def clear_front(x, source, cams, depths):
    """A separate unobstructed current lens must see beyond the old point."""
    clear = False
    for j in range(4):
        if j == source:
            continue
        p, r = sample(cams[j],x[0],x[1],x[2],False)
        if p < 0 or not .25 < r < 120:
            continue
        k = p + j*PIX
        tol = .075+.03*r
        a = depths[k]
        if a > .25 and abs(a-r) < 1.8*tol:
            return False
        if a > r+3*tol and min(depths[k-1],depths[k+1],depths[k-768],depths[k+768]) > r+tol:
            clear = True
    return clear


@njit(cache=True)
def winner(old, new, votes, sight, confirmed, near_traffic):
    a,b,n,m,fa,fb,span = votes
    if fb or m < 3 or span < 6 or b < 1.35 or b < 1.25*a+.65:
        return False
    if n >= 3 and a > .54*b:
        return False
    if near_traffic and (span < 10 or m < 4):
        return False
    # Seeing a farther object from the side does not license looking through
    # an opaque foreground. Demand a refutation on the foreground ray itself.
    if new > old and not (sight and confirmed and fa >= 2 and n == 0):
        return False
    return True


@njit(cache=True, parallel=True)
def shortlist(t, pos, past, zs, keys, errors, depth, front, grid, eye, ground, motion, raw):
    # Leave all competing clusters in play. No winner is fixed before vetoes.
    out = np.zeros(zs.shape,np.uint8)
    for i in prange(len(pos)):
        f = pos[i]
        ray = grid[f]
        old = depth[f]
        if vehicle_zone(eye+old*ray,motion,ground):
            continue
        for j in range(len(past)):
            s, k = zs[i,j], keys[i,j]
            if k < 0 or not .25 < s < 120 or abs(s-old) <= .085+.031*min(s,old):
                continue
            pt = eye + s*ray
            if abs(pt[2]-ground) < .48 or vehicle_zone(pt,motion,ground):
                continue
            # An unrelated closer occupied layer vetoes either challenger.
            if front[f] > 0 and front[f]+.50+.05*min(s,old) < min(s,old):
                continue
            rgb = raw[t-past[j],k]
            n = 0
            first, last = 100, -1
            for l in range(len(past)):
                other = keys[i,l]
                if other < 0 or abs(zs[i,l]-s) > .08+.025*s:
                    continue
                if diff(raw[t-past[l],other],rgb) > 66:
                    continue
                first = min(first,past[l])
                last = max(last,past[l])
                n += 1
            if n >= 3 and last-first >= 6 and errors[i,j] < .42:
                out[i,j] = 1
    return out


@njit(cache=True, parallel=True)
def assess(t, f, h, s, k, old, old_age, old_key, image, grid, eye, ground,
           cams, ages, check, raw):
    scores = np.zeros(len(f),np.float32)
    for i in prange(len(f)):
        p = f[i]
        v = grid[p]
        norm = np.sqrt(v[0]**2+v[1]**2+v[2]**2)
        ray = v/norm
        a,b = old[p], s[i]
        c = raw[t-h[i],k[i]]
        votes = compare(t,ages,eye,ray,a*norm,b*norm,image[p],c,cams,check,raw,
                        int(old_age[p]),int(h[i]))
        height = eye[2]+b*v[2]-ground
        visible = clear = False
        if b > a:
            src = old_key[p]//PIX if old_age[p] == 0 else -1
            clear = clear_front(eye+a*v,src,cams[0],check[t])
            support, _, _ = observation(t,0,eye+b*v,ray,c,cams,check,raw)
            visible = support >= .12
        if winner(a,b,votes,clear,visible,.18 < height < 4.2 and b < 16):
            scores[i] = votes[1]-votes[0]
    return scores


@njit(cache=True)
def resolve(f, scores, depth, err, size):
    best = np.full(size,-1,np.int32)
    second = np.zeros(size,np.float32)
    for i in range(len(f)):
        p = f[i]
        if scores[i] <= 0:
            continue
        j = best[p]
        if j < 0:
            best[p] = i
            continue
        same = abs(depth[i]-depth[j]) <= .08+.025*min(depth[i],depth[j])
        if scores[i] > scores[j] or (scores[i] == scores[j] and err[i] < err[j]):
            best[p] = i
            if not same:
                second[p] = max(second[p],scores[j])
        elif not same:
            second[p] = max(second[p],scores[i])
    for p in range(size):
        if best[p] >= 0 and second[p] > .85*scores[best[p]]:
            best[p] = -1
    return best


def revoke(t, pos, key, age, depth, grid, eye, cams, ages, check, raw, motion, img):
    # Recheck a retained *historical* source independently of replacement.
    # No single photometric mismatch or lack of support clears an occupied pixel.
    ids = pos[age[pos]>0]
    if not len(ids):
        return ids
    why = stale(t,ids,key[ids],age[ids],depth[ids],grid,eye,cams,
                check.reshape(N,4,768,768),raw,motion,True)
    invalid = []
    for p in ids[why==1]:
        v = grid[p]
        ray = v/np.linalg.norm(v)
        x = eye + depth[p]*v
        if not clear_front(x,-1,cams[0],check[t]):
            continue
        views = [observation(t,h,x,ray,img[p],cams,check,raw)
                 for h in ages if h+1 < int(age[p])]
        if sum(item[2] for item in views) >= 2 and not any(item[0] >= .10 for item in views):
            invalid.append(p)
    return np.asarray(invalid,dtype=np.int32)


def main():
    s = Session("history.py","evidence.py")
    rec = s.prior("projection")
    local, upper = s.prior("local"),s.prior("upper")
    root = SRC/"projection/data"
    layers = meta(SRC/"projection/freeze.json")["layers"]
    def layer(name):
        spec = meta(checked(root/name/"frozen.json",layers[name+"/frozen.json"]))
        assert spec["frames"] == [digest(file_at(root/name,t)) for t in range(N)]
    for name in ("study/shift_guard8","scene"):
        layer(name)
    view = setup_view(s.rig,8)
    eye = view[:3,3].astype("d")
    grid = grid_for(s.rig).reshape(-1,3).astype("d")
    basis = view[:3,:3].astype("d") @ s.rig["mid_k"].T
    ground = eye[2]-6
    poses = s.poses.astype("d")
    mounts = np.concatenate([s.rig["mounts"],np.eye(4)[None]])
    d = np.stack([distance("local",local,t) for t in range(N)])
    # Withhold the directly preceding local correction when voting on a cluster.
    check = np.stack([distance("upper",upper,t).ravel() for t in range(N)])
    raw = np.stack([frame(t).reshape(-1,3) for t in range(N)])
    motion = np.stack([np.load(file_at(root/"study/shift_guard8",t))["dynamic"] for t in range(N)])
    for t in range(N):
        with np.load(checked(file_at(SRC/"projection",t),rec[t]["sha"])) as proj:
            key, age, depth, state = [proj[q].ravel() for q in ("owner","age","depth","status")]
            img = proj["color"].reshape(-1,3)
        with np.load(file_at(root/"scene",t)) as scene:
            front = scene["first"].astype("f").ravel()
            protected = (scene["envelope"].ravel()>0) | (scene["status"].ravel()==2)
        allowed = ((state==0) | (state==5)) & (key>=0) & (depth>.25) & ~protected
        allowed &= abs(eye[2]+depth*grid[:,2]-ground) >= .48
        pos = np.flatnonzero(allowed).astype("i")
        tx = relative(poses,t,np.arange(min(50,t)+1))
        cams = tx[:,None] @ mounts
        past, ages = viewpoints(cams,SEARCH),viewpoints(cams,CHECK)
        remove = revoke(t,pos,key,age,depth,grid,eye,cams,ages,check,raw,motion,img)
        f = k = np.empty(0,"i")
        h = np.empty(0,"B")
        z = scores = np.empty(0,"f")
        near = far = 0
        if len(past) >= 3 and len(ages) >= 3:
            lookup = np.full((480,832),-1,"i")
            lookup.flat[pos] = np.arange(len(pos))
            off = (cams[past,:4,:3,3]-eye) @ basis
            # project() consumes the array from newest to oldest.
            zs, ks, errors = project(len(past)-1,d[t-past[::-1]],s.v,off,lookup,len(pos),
                                      tx[past,:3,:3].transpose(0,2,1) @ basis)
            pick = shortlist(t,pos,past,zs,ks,errors,depth,front,grid,eye,ground,motion[t],raw)
            ii,jj = np.nonzero(pick)
            f,k,h,z,err = pos[ii],ks[ii,jj],past[jj].astype("B"),zs[ii,jj],errors[ii,jj]
            near,far = int((z<depth[f]).sum()),int((z>depth[f]).sum())
            valid = stale(t,f,k,h,z,grid,eye,cams,d,raw,motion,True)==0
            f,k,h,z,err = [q[valid] for q in (f,k,h,z,err)]
            scores = assess(t,f,h,z,k,depth,age,key,img,grid,eye,ground,cams,ages,check,raw)
            best = resolve(f,scores,z,err,len(key))
            win = best[best>=0]
            f,k,h,z,scores = [q[win] for q in (f,k,h,z,scores)]
        remove = np.setdiff1d(remove,f,assume_unique=True)
        assert np.all(allowed[f]) and (h>0).all() and (h<=t).all()
        assert np.all(allowed[remove]) and np.all(age[remove]>0)
        path = file_at(OUT,t)
        np.savez_compressed(path, f=f, k=k, h=h, z=z, score=scores, removed=remove,
                            color=raw[t-h.astype("i"),k])
        s.rows.append(dict(t=t,sha=digest(path),near_offers=near,far_offers=far,
                      near=int((z<depth[f]).sum()),far=int((z>depth[f]).sum()),
                      removed=len(remove),search=past.tolist(),check=ages.tolist()))
    s.finish()


if __name__ == "__main__":
    main()
