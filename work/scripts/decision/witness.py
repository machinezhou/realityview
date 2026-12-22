"""Fixed candidates and photos, change only the withheld distance field in the vote."""
from numba import njit, prange
from shared import *
from yaw import relative
from symmetric import advantage, head_to_head


@njit(cache=True,parallel=True)
def resolve(t,keys,short,long,vec,eyes,cams,ages,dist,raw):
    why = np.zeros(len(keys),np.int8)
    for i in prange(len(keys)):
        k = keys[i]
        x,y = head_to_head(t,ages,eyes[k//PIX],vec[k],short[i],long[i],raw[t,k],cams,dist,raw)
        why[i] = int(advantage(y,x))-int(advantage(x,y))
    return why


def main():
    s = Session("witness.py","symmetric.py","evidence.py","witness_batch.py")
    ref = s.prior("ground")
    timing = s.prior("timing")
    spec = s.record("ground/freeze.json")
    assert spec["inputs"]["longflat/road.json"]==digest(SRC/"longflat/road.json")
    assert spec["inputs"]["flat/road.json"]==digest(SRC/"raw.json")
    old,new = [s.record(k)["source_range"] for k in ("raw.json","longflat/road.json")]
    eyes = s.rig["mounts"][:,:3,3].astype("d")
    dist = np.empty((2,N,4*PIX),"f")
    raw = np.empty((N,4*PIX,3),"B")
    for t in range(N):
        raw[t] = frame(t).reshape(-1,3)
        for i,(folder,sha) in enumerate((("raw",old[t]),("longflat/distance",new[t]))):
            dist[i,t] = np.load(checked(SRC/folder/f"{t:03d}.npy",sha)).ravel()
        d = distance("ground",ref,t)
        with np.load(checked(file_at(SRC/"ground",t),ref[t]["alternatives"])) as trial:
            key,short = trial["key"],trial["short"]
        with np.load(checked(file_at(SRC/"timing",t),timing[t]["trace"])) as f:
            prior = f["reason"]
        long = d.flat[key]
        # Match the scalar computation in symmetric.select at the threshold.
        conflict = np.abs(np.subtract(short,long)).astype("d")>.07+.065*np.minimum(short,long).astype("d")
        idx,a,b = key[conflict],short[conflict],long[conflict]
        cams = relative(s.poses.astype("d"),t,np.arange(min(50,t)+1))[:,None] @ s.rig["mounts"]
        ages = np.asarray(timing[t]["ages"],"i")
        x,y = [resolve(t,idx,a,b,s.v.reshape(-1,3),eyes,cams,ages,p,raw) for p in dist]
        assert np.array_equal(x,np.where(abs(prior[conflict])==1,prior[conflict],0))
        assert not (abs(prior[~conflict])==1).any()
        path = file_at(OUT,t)
        np.savez_compressed(path,key=idx,short=a,long=b,first=x,second=y)
        s.rows.append(dict(t=t,sha=digest(path),n=len(idx),changed=int((x!=y).sum())))
    s.finish(interpretation="conflicts only, temporal vote before fallback; -1 short, 0 abstain, +1 long")


if __name__=="__main__":
    main()
