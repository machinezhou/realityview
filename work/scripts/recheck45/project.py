"""Recompute all downstream visibility and source layers without any reference pixels."""
from shared import *
from night_scene import ledger, recolor
import replay

s = Session("project.py")
source = ARM.removeprefix("project_")
ref = s.prior(source)
for k in ("legacy", "refine", "scene", "final", "clean", "lateral", "study/native5"):
    (BASE / k).mkdir(parents=True)
for t in range(N):
    checked(BASE / f"distance/{t:03d}.npy", ref[t]["distance"])
np.save(BASE / "study/native5/pose.npy", s.poses)
save(BASE / "study/native5/frozen.json", dict(pose=digest(BASE / "study/native5/pose.npy"),
     source=s.inputs[source + "/freeze.json"], lookahead=0))
np.savez = replay.compressed
replay.legacy.main()
for op in (replay.scene.run, replay.policy.run, replay.clean.run, replay.only_lateral):
    print("starting", op.__module__, flush=True)
    op()
assert verify(BASE / "lateral")["compact"] == 2
view = setup_view(s.rig, 8)
images = np.stack([frame(t).reshape(-1,3) for t in range(N)])
for t in range(N):
    d = distance(source, ref, t)
    z, key, age, i, ids, w = ledger(t, d, s.v, s.rig, view)
    im = recolor(t, key, age, images, i, ids, w)
    with np.load(file_at(BASE / "lateral", t)) as f:
        drop, add, k, h, depth, status = [f[n] for n in ("removed","added","owner","age","z","status")]
    assert (key.flat[drop] >= 0).all()
    key.flat[drop], age.flat[drop], z.flat[drop] = -1, 0, 0
    im.reshape(-1,3)[drop] = 0
    assert (key.flat[add] < 0).all() and len(np.unique(add)) == len(add)
    key.flat[add], age.flat[add], z.flat[add] = k, h, depth
    im.reshape(-1,3)[add] = images[t-h.astype(int), k]
    assert not im[key < 0].any() and age.max() <= min(50,t)
    path = file_at(OUT,t)
    np.savez(path, color=im, owner=key, age=age, depth=z, status=status)
    s.rows.append(dict(t=t, sha=digest(path), raw=sha(d)))
s.finish(layers={str(f.relative_to(BASE)):digest(f) for f in BASE.rglob("frozen.json")})
