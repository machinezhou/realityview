"""Visual inputs and provenance for the five decisions; no reference data."""
import hashlib
import os
from pathlib import Path
from common import (np, cv, ROOT, BASE, CAM, N, digest, meta, save, camera, isolate,
                    verify, frame, file_at, version)
from roadview import samples, setup_view
from surface import native_depth
from synthetic import setup

HERE = Path(__file__).parent
SRC = ROOT / "runs/input"
OUT = ROOT / "runs/results"
ARM = os.environ["ARM"]
PIX = 768**2
cv.setNumThreads(1)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def checked(path, key):
    if digest(path) != key:
        raise ValueError(f"fingerprint changed: {path}")
    return path


def read_field(name, t, indices, factors):
    with np.load(file_at(SRC / name, t)) as f:
        return native_depth(f["z"], f["confidence"], indices, factors)


class Session:
    def __init__(self, *dependencies):
        isolate()
        assert not any((ROOT / p).exists() for p in
                       ("reports", "runs/phase4_1", "runs/space01", "runs/transfer01/raw"))
        paths = [HERE / n for n in ("plan.json", "run.sh", "shared.py", *dependencies)]
        paths += [HERE.parent / n for n in ("bounded_run.py", "paired_common.py", "paired_depth.py",
                                           "paired_lenses.py", "controls/replay.py")]
        paths.append(ROOT / "work/configs/resource_limits.json")
        self.pins = {str(p.relative_to(ROOT)): digest(p) for p in paths}
        self.rig = camera()
        self.v = samples(self.rig)[0]
        self.meta = meta(SRC / "native/frozen.json")
        assert self.meta["streams"] == digest(CAM / "streams.json")
        self.poses = np.load(checked(SRC / "native/pose.npy", self.meta["pose"]))
        self.inputs = {"native/frozen.json": digest(SRC / "native/frozen.json")}
        self.space = version()
        self.rows = []

    def record(self, name):
        p = SRC / name
        self.inputs[name] = digest(p)
        return meta(p)

    def prior(self, name):
        spec = self.record(name + "/freeze.json")
        assert spec["pose"] == self.meta["pose"] and spec["camera"] == self.meta["streams"]
        assert spec["space"] == self.space and spec["lookahead"] == 0
        return spec["frames"]

    def write(self, t, d, **counts):
        assert d.shape == self.v.shape[:-1] and d.dtype == np.float32
        assert np.isfinite(d).all() and ((d == 0) | ((d > .25) & (d <= 120))).all()
        p = OUT / f"{t:03d}.npy"
        with p.open("xb") as f:
            np.save(f, d)
        self.rows.append(dict(t=t, distance=digest(p), raw=sha(d), **counts))

    def finish(self, **extra):
        assert len(self.rows) == N and version() == self.space
        for name, key in self.pins.items():
            checked(ROOT / name, key)
        for name, key in self.inputs.items():
            checked(SRC / name, key)
        save(OUT / "freeze.json", dict(arm=ARM, frames=self.rows, code=self.pins,
             inputs=self.inputs, camera=self.meta["streams"], pose=self.meta["pose"],
             space=self.space, seed=0, lookahead=0, **extra))
        print("PASS", ARM, digest(OUT / "freeze.json"), flush=True)


def distance(name, spec, t):
    return np.load(checked(SRC / name / f"{t:03d}.npy", spec[t]["distance"]), mmap_mode="r")


def approved(s):
    info = s.record("original/source.json")
    assert info["native"] == s.inputs["native/frozen.json"]
    assert info["lookahead"] == 0 and info["policy"] == "mixlocal"
    assert info["space"] == s.space and len(info["frames"]) == N
    return [{"distance":x["file"],"raw":x["mixlocal"]} for x in info["frames"]]


def guard(s, folder="original"):
    rec = s.record(folder+"/study/shift_guard8/frozen.json")
    assert rec["camera"] == s.meta["streams"] and not rec["future"]
    return np.stack([np.load(checked(file_at(SRC/folder/"study/shift_guard8",t),h))["dynamic"]
                     for t,h in enumerate(rec["frames"])])
