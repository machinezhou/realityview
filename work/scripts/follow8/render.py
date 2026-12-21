"""Run the unchanged 8 m projection on the accepted source distances."""
from pathlib import Path

import numpy as np

from common import BASE, CAM, N, ROOT, Video, camera, digest, file_at, frame, isolate, meta, save, verify, version
from night_scene import ledger, recolor
from roadview import samples, setup_view
import replay


def render_frame(t, rig, vec, view, images):
    d = np.load(BASE / "distance" / f"{t:03d}.npy")
    z, owner, age, index, ids, weights = ledger(t, d, vec, rig, view)
    rgb = recolor(t, owner, age, images, index, ids, weights)
    with np.load(file_at(BASE / "lateral", t)) as f:
        drop, add, key, lag, depths = (f[k] for k in ("removed", "added", "owner", "age", "z"))
        assert np.all(owner.flat[drop] >= 0)
        owner.flat[drop], z.flat[drop], age.flat[drop] = -1, 0, 0
        rgb.reshape(-1, 3)[drop] = 0
        assert np.all(owner.flat[add] < 0) and len(np.unique(add)) == len(add)
        owner.flat[add], z.flat[add], age.flat[add] = key, depths, lag
        rgb.reshape(-1, 3)[add] = images[t - lag.astype(int), key]
        assert not rgb[owner < 0].any() and age.max() <= min(t, 50)
        # Keep the same lossless packing as the sealed two-change projection.
        path = file_at(BASE / "frames", t)
        replay.compressed(path, color=rgb, age=age, status=f["status"],
                          owner=owner.astype("i").view("B").reshape(-1, 4).T.copy(),
                          depth=z.view("B").reshape(-1, 4).T.copy())
    return rgb, digest(path)


def main():
    isolate()
    assert __debug__ and not (ROOT / "reports").exists()
    rig = camera()
    source = meta(BASE / "source.json")
    assert source["policy"] == "mixlocal" and source["space"] == version()
    native = BASE / "study/native5"
    assert source["native"] == digest(native / "frozen.json")
    assert meta(native / "frozen.json")["streams"] == digest(CAM / "streams.json")
    assert meta(native / "frozen.json")["pose"] == digest(native / "pose.npy")
    here = Path(__file__).resolve().parent
    for name, sha in source["code"].items():
        assert digest(here / name) == sha
    assert len(source["frames"]) == N
    for t, row in enumerate(source["frames"]):
        assert row["t"] == t and row["file"] == digest(BASE / "distance" / f"{t:03d}.npy")
    for folder in ("legacy", "refine", "scene", "final", "clean", "lateral", "frames"):
        (BASE / folder).mkdir()
    np.savez = replay.compressed
    for op in (replay.legacy.main, replay.scene.run, replay.policy.run, replay.clean.run, replay.only_lateral):
        print("starting", op.__module__, flush=True)
        op()
    result = verify(BASE / "lateral")
    assert result["visual"] and result["compact"] == 2
    vec = samples(rig)[0]
    view = setup_view(rig, 8)
    images = np.stack([frame(t).reshape(-1, 3) for t in range(N)])
    video = Video(BASE / "follow_8m.mp4", 832, 480)
    hashes = []
    for t in range(N):
        image, sha = render_frame(t, rig, vec, view, images)
        video.write(image)
        hashes.append(sha)
    save(BASE / "result.json", dict(frames=hashes, video=video.finish(), lookahead=0,
         source=digest(BASE / "source.json"), render=digest(Path(__file__)),
         replay=digest(Path(replay.__file__)), lateral=digest(BASE / "lateral/frozen.json")))
    print("PASS", N, "Follow frames", digest(BASE / "result.json"))


if __name__ == "__main__":
    main()
