from shared import *
from height import refine

s = Session("ground.py", "height.py")
_, idx, fac, _ = setup(s.rig)
height = s.rig["mounts"][:,2,3] - s.rig["mid"][2,3] + 6
plane = height[:,None,None] / np.maximum(1e-4, -s.v[...,2])
joint = verify(SRC / "joint")
long = verify(SRC / "long")
for k in ("joint", "long"):
    s.record(k + "/frozen.json")
assert long["lag"] == 30 and joint["age"] == 6 and long["weights"] == joint["weights"]
assert long["base"] == s.meta["sources"]["joint"] == s.inputs["joint/frozen.json"]
raw = {}
for k in ("flat", "longflat"):
    m = s.record(k + "/native.json")
    assert m["arm"] == k and m["baseline"] == s.inputs["native/frozen.json"]
    assert m["pose"] == s.meta["pose"] and m["lookahead"] == 0
    if k == "longflat":
        assert m["inputs"]["long"] == s.inputs["long/frozen.json"]
    raw[k] = s.record(k + "/road.json")["source_range"]
up = s.record("sources/manifest.json")
mask = np.load(checked(SRC / "sources/mask.npy", up["mask"]))
ref = s.record("reference.json")["frames"]


def old(d):
    valid = (d > 0) & (abs(d-plane) < .15*plane) & (plane < 20)
    apply = valid & np.stack([cv.boxFilter(x.astype("f"), -1, (11,11)) > .91 for x in valid])
    return np.where(apply, plane, d)


for t in range(N):
    data = [np.load(checked(SRC / k / "distance" / f"{t:03d}.npy", raw[k][t])) for k in raw]
    x, _ = read_field("joint", t, idx, fac)
    y, _ = read_field("long", t, idx, fac)
    both = (x > 0) & (y > 0)
    take = both | ((data[0] == 0) & (y > 0))
    assert not take[mask].any()
    prior = np.where(take, old(data[1]), old(data[0]))
    p = checked(file_at(SRC / "sources/local", t), up["frames"][t]["arms"]["local"]["sha"])
    with np.load(p) as f:
        prior[mask] = f["d"]
    assert sha(prior) == ref[t]["raw"], t
    # The pooled reference is verified before replacing the ground rule.
    a, sa = refine(data[0], s.v, height)
    b, sb = refine(data[1], s.v, height)
    d = np.where(take, b, a)
    d[mask] = prior[mask]
    assert np.array_equal(d > 0, prior > 0)
    keys = np.flatnonzero(both & (a != b)).astype("i")
    path = file_at(OUT, t)
    np.savez(path, key=keys, short=a.flat[keys], short_state=sa.flat[keys], long_state=sb.flat[keys])
    s.write(t, d, alternatives=digest(path), changed=int((d != prior).sum()),
            states=np.bincount(np.where(take, sb, sa).ravel(), minlength=4).tolist())
s.finish(weights=joint["weights"], model=joint["pi3x"])
