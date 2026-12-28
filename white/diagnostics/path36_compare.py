"""Post-seal checks for the two independent 2.16 follow-ups."""
from pathlib import Path
import sys

import cv2
import numpy as np

from collect24 import digest, read, write
from diagnostics.corr32_score import l1, means
from diagnostics.detail27 import detail
from diagnostics.echo31_score import check
from diagnostics.path36_rays import cameras, trace
from diagnostics.path36_score import context, regions, targets, X, Y
from diagnostics.trail30_appearance import blue
from diagnostics.trail30_score import load_frame, summarize
from rebuild.codec import decode_rgb


def magnitude(images, mask):
    """Count strong adjacent differences regardless of alignment and sign."""
    y, x = np.where(mask)
    box = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    values = np.stack([im[box].sum(-1, dtype="i2") for im in images])
    counts = np.zeros(len(images), dtype="i8")
    for dim in (0, 1):
        a = np.moveaxis(mask[box], dim, 0)
        diff = np.diff(np.moveaxis(values, dim+1, 1), axis=1)
        counts += ((abs(diff) > 60) & a[:-1] & a[1:]).sum((1, 2))
    return counts.tolist()


def depth(out, root, control):
    ctx = context(root)
    audit, src, _, _, _ = ctx
    c = read(control/"audit.json")
    assert c["baseline"] == digest(root/"audit.json")
    assert c["reference"] == "diagnostic_only_CARLA_depth"
    raw = read(check(src/"raw.json", c["raw"]))
    views = Path(audit["views"])
    sources = read(check(views/"sources.json", audit["sources"]))
    cams = cameras(read(src/"rig.json"))
    rows = []
    for t in range(100):
        gt, ids, _, path = targets(root, ctx, t)
        with np.load(path) as data:
            g = {k: data[k] for k in ("k", "z", "grid", "mass", "nominal", "agree", "gate")}
        frame = raw["frames"][t]
        fish = decode_rgb((src/f"{t:03}_fish.png").read_bytes(), (4, 640, 640, 3), frame["raw"]["fish"])
        source = np.load(check(views/f"{t:03}.npy", sources["frames"][t]["sha"]))
        with np.load(check(src/f"{t:03}_seg.npz", frame["seg"])) as seg:
            dep = seg["depth"]
        images = {k: load_frame(root, k, t, audit) for k in ("raw", "snapD", "noD6")}
        images.update({k: load_frame(control, k, t, c) for k in c["frames"][t]["png"]})
        row = dict(t=t, score={}, edge={}, amplitude={}, selected={})
        for i in (2, 3):
            keep = (ids == i) & (g["k"] == i)
            if not keep.any():
                continue
            rgb = [gt, *images.values()]
            row["score"][str(i)] = [int(keep.sum()), *[float(cv2.absdiff(im, gt)[keep].sum()/3)
                                                        for im in images.values()]]
            row["edge"][str(i)] = detail(rgb, keep)
            row["amplitude"][str(i)] = magnitude(rgb, keep)
            result = trace(g, cams, gt, ids, dep, fish, source, list(images.values()), 4, i)
            if result:
                row["selected"][str(i)] = result["edge"][1]
        rows.append(row)
    summary = dict(score=summarize(rows, "score"))
    for field in ("selected", "edge", "amplitude"):
        summary[field] = {k: np.sum([r[field][k] for r in rows if k in r[field]], 0).tolist()
                          for k in ("2", "3")}
    return dict(names=list(images), summary=summary, rows=rows)


def temporal(out, root, control, base, pulse):
    ctx = context(root)
    audit = ctx[0]
    c = read(control/"audit.json")
    b, p = [read(check(folder/"audit.json", c[key])) for key, folder in (("base", base), ("pulse", pulse))]
    assert all(audit[k] == c[k] for k in ("spec", "sources", "weights"))
    yy, xx = np.indices((720, 1280), dtype="f4")
    rows = []
    for t in range(100):
        gt, ids, sem, path = targets(root, ctx, t)
        with np.load(path) as data:
            k, z, valid, m = [data[key] for key in ("k", "z", "valid", "m")]
        _, masks = regions(ids, sem, k, z, True)
        road = (sem == 1) & (X >= 760) & (X < 1050) & (Y >= 520)
        y = gt.sum(2)
        masks["dark"] = road & (y < .7*np.median(y[road]))
        masks["lit"] = road & ~masks["dark"]
        masks["near"] = masks["band2"] | masks["band3"]
        masks["rock"] = (X >= 364) & (X < 474) & (Y >= 166) & (Y < 243)
        idx = {k: np.flatnonzero(mask) for k, mask in masks.items()}
        ref = load_frame(base, "boundary", t, b)
        change = load_frame(pulse, "boundary", t, p)
        past, obs, reset = [load_frame(control, k, t, c) for k in ("past", "observations", "reset")]
        versions = [ref, reset]
        err = [im.astype("f4")-gt for im in versions]
        delta = [cv2.absdiff(im, ref) for im in (change, past, obs)]
        row = dict(t=t, score=means(map(l1, err), idx),
                   tint=means([abs(blue(e)) for e in err], {"shot": idx["shot"]}),
                   pulse=means([d.sum(2, dtype="f4")/3 for d in delta], idx), time={})
        if t:
            diffs = [l1(e-cv2.remap(o, xx+m[0], yy+m[1], cv2.INTER_LINEAR))
                     for e, o in zip(err, old, strict=True)]
            row["time"] = means(diffs, {k: np.flatnonzero(mask & valid) for k, mask in masks.items()})
        old = err
        rows.append(row)
    summary = {key: summarize(rows, key) for key in ("score", "time", "tint")}
    summary["pulse"] = [summarize(rows[i::10], "pulse") for i in range(10)]
    return dict(names=["boundary", "reset"], pulse=["both", "E5", "obs"], summary=summary, rows=rows)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    mode = sys.argv[2]
    out, paths = Path(sys.argv[1]), list(map(Path, sys.argv[3:]))
    assert all(read(p/"execution.json")["exit_code"] == 0 for p in paths)
    result = {"depth": depth, "time": temporal}[mode](out, *paths)
    result["source"] = {str(p): digest(p) for p in map(Path, [
        __file__, "white/diagnostics/path36_score.py", "white/diagnostics/path36_rays.py"])}
    result["audits"] = {str(p): digest(p/"audit.json") for p in paths}
    write(out/"result.json", result)
    print(mode, result["names"])
