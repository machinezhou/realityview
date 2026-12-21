"""Accepted 10 Hz Follow source policy. Inputs are camera-only Pi3X predictions."""
import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np

from common import BASE, CAM, ROOT, N, camera, digest, file_at, isolate, meta, rays, save, verify, version
from night_refine import wide_table
from roadview import samples
from surface import native_depth
from synthetic import setup


def prefer(short, long, short_primary, long_primary):
    """Keep existing fallback returns. A missing range may use the long primary."""
    use = (long_primary > 0) & ((short_primary > 0) | (short == 0))
    return np.where(use, long, short)


def upper_scale(bearing, overlap, ratios, active):
    """Fit on upper overlap only. Shrink sparse or dispersed scales towards one."""
    x = bearing[overlap]
    coefficients = np.ones(13, dtype=np.float32)
    for i in range(len(coefficients)):
        local = ratios[abs(x - i) < 1.5]
        if len(local) < 100:
            continue
        median = np.median(local)
        deviation = np.median(abs(local - median))
        weight = min(1., len(local) / 800) * max(0., 1. - deviation / .10)
        coefficients[i] = 1. + weight * np.clip(median - 1., -.15, .15)
    low = np.minimum(bearing[active].astype("i"), 11)
    fraction = bearing[active] - low
    return coefficients[low] * (1 - fraction) + coefficients[low + 1] * fraction


def assemble(primary, confidence, single, wide, quality, plane):
    """Preserve the original fallback, lens-wide scale and near-ground rule."""
    d = np.where(primary > 0, primary, single)
    more = wide.copy()
    for j in range(len(d)):
        ok = ((confidence[j] > .2) & (quality[j] > .2) & (d[j] > 0) &
              (more[j] > 0) & (abs(d[j] - more[j]) < .25 * d[j]))
        if ok.sum() > 200:
            more[j] *= np.clip(np.median(d[j][ok] / more[j][ok]), .80, 1.20)
    add = (d == 0) & (quality > .14) & (more < 120) & (more > .25)
    d[add] = more[add]
    near = (d > 0) & (abs(d - plane) < .15 * plane) & (plane < 20)
    smooth = np.stack([cv.boxFilter(v.astype("f"), -1, (11, 11)) > .91 for v in near])
    return np.where(near & smooth, plane, d).astype("f")


def apply_upper(d, main, confidence, wide, quality, above, outside, bearing):
    """Only update existing upper-only returns. Use the original short overlap."""
    for j in range(len(d)):
        a, b = main[j], wide[j]
        ok = (above[j] & (confidence[j] > .2) & (quality[j] > .2) &
              (a > 0) & (b > 0) & (abs(a - b) < .25 * a))
        active = above[j] & outside[j] & (d[j] > 0)
        scale = upper_scale(bearing, ok, a[ok] / b[ok], active)
        corrected = (b[active] * scale).astype("f")
        valid = (corrected > .25) & (corrected <= 120)
        d[j][active] = np.where(valid, corrected, d[j][active])


def read_field(name, t, table):
    with np.load(file_at(BASE / name, t)) as raw:
        return native_depth(raw["z"], raw["confidence"], *table)


def check_inputs():
    hashes = {k: digest(BASE / k / "frozen.json") for k in ("depth", "joint", "long", "wide")}
    data = {k: verify(BASE / k) for k in hashes}
    short, long = data["joint"], data["long"]
    motion = meta(BASE / "motion/record.json")
    assert motion["stream"] == digest(CAM / "streams.json")
    assert motion["poses"] == digest(BASE / "motion/poses.npz") == short["pose"] == long["pose"]
    assert motion["lookahead"] == 0 and short["age"] == 6
    assert long["arm"] == "long" and long["lag"] == 30 and long["base"] == hashes["joint"]
    for spec in data.values():
        assert spec["lookahead"] == 0 and spec["seed"] == 0
        assert spec["pi3x"] == short["pi3x"] and spec["weights"] == short["weights"]
    assert len(long["frames_used"]) == N
    for t, (now, then, _, sha) in enumerate(long["frames_used"]):
        assert now == t and then == max(0, t - 30) and sha == long["frames"][t]
        if t <= 6:
            assert sha == short["frames"][t]
    return hashes


def checksum(d):
    return hashlib.sha256(np.ascontiguousarray(d)).hexdigest()


def build():
    isolate()
    assert __debug__ and not (ROOT / "reports").exists()
    rig = camera()
    sources = check_inputs()
    _, index, factor, _ = setup(rig)
    main_table = index, factor
    vec = samples(rig)[0]
    unit, valid = rays()
    wide_map = wide_table(rig, vec, valid)
    wid = wide_map[0]
    above = (wid >= 0) & ((wid // (504 * 294)) % 2 == 0) & (vec[..., 2] > 0)
    bearing = np.clip((np.arctan2(unit[..., 0], unit[..., 2]) / (np.pi / 2) + 1) * 6, 0, 12)
    height = rig["mounts"][:, None, None, 2, 3] - rig["mid"][2, 3] + 6
    plane = height / np.maximum(1.e-4, -vec[..., 2])
    original = BASE / "study/native5"
    original.mkdir(parents=True)
    (BASE / "distance").mkdir()
    with np.load(BASE / "motion/poses.npz") as motion:
        np.save(original / "pose.npy", motion["pose"].astype("f"))
    save(original / "frozen.json", dict(variant="mixlocal", sources=sources, lookahead=0,
         streams=digest(CAM / "streams.json"), pose=digest(original / "pose.npy")))
    records = []
    for t in range(N):
        solo = read_field("depth", t, main_table)[0]
        wide, quality = read_field("wide", t, wide_map)
        x, q = read_field("joint", t, main_table)
        y, r = read_field("long", t, main_table)
        a = assemble(x, q, solo, wide, quality, plane)
        b = assemble(y, r, solo, wide, quality, plane)
        d = prefer(a, b, x, y)
        assert not ((a > 0) & (d <= 0)).any()
        assert t > 6 or np.array_equal(a, d)
        selected = checksum(d)
        support = d > 0
        apply_upper(d, x, q, wide, quality, above, index < 0, bearing)
        assert np.array_equal(support, d > 0)
        assert np.all((d == 0) | ((d > .25) & (d <= 120)))
        path = BASE / "distance" / f"{t:03d}.npy"
        with path.open("xb") as out:
            np.save(out, d)
        records.append(dict(t=t, prefer=selected, mixlocal=checksum(d), file=digest(path)))
    here = Path(__file__).resolve().parent
    code = {p.name: digest(p) for p in (here / "depth.py", here / "run.sh")}
    save(BASE / "source.json", dict(policy="mixlocal", lookahead=0, seed=0,
         code=code, space=version(), native=digest(original / "frozen.json"), frames=records))
    print("PASS", N, "camera-only source frames", digest(BASE / "source.json"))


if __name__ == "__main__":
    build()
