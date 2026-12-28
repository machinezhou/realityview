"""Offline correspondence probes at the actual C4 and D4 sampling centres.

The reference surface is a diagnostic proxy. No replay module imports this file.
"""
from pathlib import Path
import sys

import cv2
import numpy as np

from collect24 import digest, read, write
from diagnostics.echo31_score import check
from diagnostics.path36_score import context, targets
from diagnostics.trail30_score import load_frame
from rebuild.codec import decode_rgb


def cameras(rig):
    sensors = rig["sensors"]
    target = np.array(sensors["target"][0])
    np.testing.assert_allclose(target, sensors["depth"][0], atol=1e-5)
    return np.stack([np.linalg.inv(sensors[name+"forward"][0]) @ target
                     for name, *_ in rig["rig"]])


def project(cams, x, y, depth):
    f = 640/np.tan(np.deg2rad(55))
    pts = np.stack([depth, (x+.5-640)*depth/f, (360-y-.5)*depth/f, np.ones_like(depth)])
    a = (cams @ pts)[:, :3]
    d, u, h = a.transpose(1, 0, 2)
    radius = np.maximum(np.hypot(u, h), 1e-7)
    scale = (640/np.pi)*np.arctan2(radius, d)/radius
    return np.stack([u*scale, -h*scale], -1)+319.5, d > 0, np.linalg.norm(a, axis=1)


def first(source, uv):
    x, y = np.rint(uv).astype(int).T
    inside = (x >= 0) & (x < 640) & (y >= 0) & (y < 640)
    cam = np.arange(len(source))[:, None]
    hit = source[cam, y.T.clip(0, 639), x.T.clip(0, 639)]
    return np.where(inside.T, hit[:, :, 0], 0), np.where(inside.T, hit[:, :, 1], -1)


def samples(fish, uv):
    return np.stack([cv2.remap(im, p[None].astype("f4"), None, cv2.INTER_LINEAR)[0]
                     for im, p in zip(fish, uv, strict=True)]).mean(-1)


def edges(x, y, step, support, mass, arrays):
    """One camera per pair, selected by original mass, independent of contrast."""
    table = np.full((720//step, 1280//step), -1)
    table[y//step, x//step] = np.arange(len(x))
    out = np.zeros((2, 2+len(arrays)*2), dtype="i8")
    for axis in (0, 1):
        grid = np.moveaxis(table, axis, 0)
        i, j = grid[:-1].ravel(), grid[1:].ravel()
        inside = (i >= 0) & (j >= 0)
        i, j = i[inside], j[inside]
        weight = np.minimum(mass[:, i], mass[:, j])*(support[:, i] & support[:, j])
        cam = weight.argmax(0)
        for row, keep in zip(out, [weight.max(0) > 0, weight.max(0) >= .25], strict=True):
            p, q, c = i[keep], j[keep], cam[keep]
            grad = np.stack([v[c, q]-v[c, p] if v.ndim == 2 else v[q]-v[p] for v in arrays])
            take = abs(grad[0]) > 20
            rel = 2*grad[:, take]*np.sign(grad[0, take])
            row[:2] += [len(p), take.sum()]
            row[2::2] += (rel >= abs(grad[0, take])).sum(1)
            row[3::2] += (rel <= -abs(grad[0, take])).sum(1)
    return out


def trace(g, cams, gt, ids, depth, fish, source, outputs, stride, actor):
    sl = slice(stride//2, None, stride)
    use = (ids == actor) & (g["k"] == actor) & (g["z"] > 0) & (depth > 0) & (depth < 65535)
    iy, ix = np.where(use[sl, sl])
    if not len(iy):
        return
    y, x = iy*stride+stride//2, ix*stride+stride//2
    z = g["z"][y, x]
    ref, front, distance = project(cams, x, y, depth[y, x]*.001)
    nominal, forward, _ = project(cams, x, y, z)
    dep, owner = first(source, ref)
    match = front & (dep > 0) & (owner == actor) & (abs(dep-distance) <= np.maximum(.15, .03*distance))
    if stride == 4:
        uv = g["nominal"][:, iy, ix]
        agree = g["agree"][:, iy, ix]
        grid = g["grid"][:, None, iy, ix]
        w = g["mass"][:, None, iy, ix]
    else:
        uv = g["nominal8"][:, iy, ix]
        agree = g["agree8"][:, iy, ix]
        grid = g["coarse"][:, :, iy, ix]
        w = g["weights"].reshape(4, 4, 90, 160)[:, :, iy, ix]
    grid = grid*320+319.5
    deviation = np.linalg.norm(uv*320+319.5-nominal, axis=-1)[forward]
    assert deviation.max(initial=0) < .002
    _, selected = first(source, grid.reshape(4, -1, 2))
    dist = np.linalg.norm(grid-ref[:, None], axis=-1)
    unshifted = np.linalg.norm(nominal-ref, axis=-1)
    support = match & agree
    result = dict(n=len(x), visible=match.any(0).sum(), white=agree.any(0).sum(),
                  both=support.any(0).sum(), active=(w.sum((0, 1)) > 0).sum(),
                  views=(w.sum(1) > .1).sum(0), mass=w.sum(),
                  owner=w[selected.reshape(w.shape) == actor].sum(),
                  supported=(w*support[:, None]).sum(), reference=(w*match[:, None]).sum(),
                  dz=abs(z-depth[y, x]*.001).sum(), projected=deviation.max(initial=0))
    result["multi"] = (result.pop("views") > 1).sum()
    for r in (2, 4, 8, 16):
        result[f"at{r}"] = (w*support[:, None]*(dist <= r)).sum()
        result[f"nom{r}"] = (w.sum(1)*support*(unshifted <= r)).sum()
    result = {k: float(v) for k, v in result.items()}
    if stride == 4:
        mass = w[:, 0]
        result["gate"] = float(g["gate"][iy, ix].sum())
        result["dominant"] = int((support & (mass >= .5)).any(0).sum())
        proposal = samples(fish, nominal)
        current = samples(fish, grid[:, 0])
        snapped = np.where(agree, proposal, current)
        total = mass.sum(0).clip(min=1e-10)
        arrays = [gt[y, x].mean(-1), samples(fish, ref), proposal, current,
                  (current*mass).sum(0)/total, (snapped*mass).sum(0)/total,
                  *[img[y, x].mean(-1) for img in outputs]]
        result["edge"] = edges(x, y, stride, support, mass, arrays).tolist()
    return result


def evaluate(out, root):
    cv2.setNumThreads(1)
    ctx = context(root)
    audit, src, _, labels, inputs = ctx
    rig = read(src/"rig.json")
    views = Path(audit["views"])
    sources = read(check(views/"sources.json", audit["sources"]))
    raw = read(src/"raw.json")
    assert raw["rig"] == inputs["rig"]
    cams = cameras(rig)
    rows = []
    keys = ["raw", "snapD", "snapBoth", "noD6", "smoothD", "smoothE"]
    for t in range(100):
        gt, ids, sem, path = targets(root, ctx, t)
        with np.load(path) as data:
            g = {k: data[k] for k in data.files if k not in ("m", "valid")}
        frame = raw["frames"][t]
        assert frame["raw"]["gt"] == labels[t]["gt"]
        assert frame["raw"]["fish"] == inputs["frames"][t]["fish"]
        fish = decode_rgb((src/f"{t:03}_fish.png").read_bytes(), (4, 640, 640, 3), frame["raw"]["fish"])
        source = np.load(check(views/f"{t:03}.npy", sources["frames"][t]["sha"]))
        with np.load(check(src/f"{t:03}_seg.npz", frame["seg"])) as seg:
            depth = seg["depth"]
            for code, actor in labels[t]["codes"].items():
                assert (seg["code"][ids == actor] == int(code)).all()
        outputs = [load_frame(root, k, t, audit) for k in keys]
        row = {}
        for stride in [4, 8]:
            for actor in [2, 3]:
                values = trace(g, cams, gt, ids, depth, fish, source, outputs, stride, actor)
                if values:
                    row[f"{stride}_{actor}"] = values
        rows.append(row)
    totals = {}
    for tag in sorted(set().union(*rows)):
        data = [r[tag] for r in rows if tag in r]
        totals[tag] = {k: np.sum([r[k] for r in data], 0).tolist() for k in data[0]}
        totals[tag]["projected"] = max(r["projected"] for r in data)
    write(out/"rays.json", dict(root=str(root), audit=digest(root/"audit.json"),
          raw=digest(src/"raw.json"), source=digest(Path(__file__)), score=digest(Path("white/diagnostics/path36_score.py")),
          names=["target", "reference", "nominal", "current", "blend", "snapBlend", *keys],
          summary=totals, rows=rows))
    print({k: v["n"] for k, v in totals.items()})


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
