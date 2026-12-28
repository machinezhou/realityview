"""Offline scoring only, after frozen replay is sealed. GT never enters path36."""
from pathlib import Path
import sys

import cv2
import numpy as np

from collect24 import digest, read, write
from diagnostics.corr32_score import l1, means
from diagnostics.detail27 import detail
from diagnostics.echo31_score import check
from diagnostics.trail30 import CLIP, archive
from diagnostics.trail30_appearance import blue
from diagnostics.trail30_score import load_frame, summarize
from rebuild.codec import decode_rgb

Y, X = np.ogrid[:720, :1280]


def regions(ids, sem, k, z, fixed):
    paint = (sem == 24)
    rim = cv2.dilate(paint.astype("u1"), np.ones((5, 5), "u1")) > 0
    masks = dict(paint=rim & (paint | (sem == 1)), trees=sem == 9,
                 all=np.ones_like(ids, bool), others=ids > 1)
    static = (z > 0) & ((k == 0) | (k >= 1024))
    for i in (1, 2, 3):
        car = ids == i
        masks[str(i)] = car
        masks[f"common{i}"] = car & (k == i)
        if i != 1:
            masks[f"miss{i}"] = car & static
            near = cv2.dilate(car.astype("u1"), np.ones((49, 49), "u1")) > 0
            masks[f"band{i}"] = near & (ids == 0)
    if fixed:
        masks.update(shot=(X >= 455) & (X < 550) & (Y >= 175) & (Y < 225),
                     trail=(X >= 920) & (X < 1060) & (Y >= 410) & (Y < 504) & (sem == 1),
                     wall=(sem == 4) & (X >= 1050), rail=(sem == 28) & (X < 640) & (k != 2))
    return static, {k: v for k, v in masks.items() if v.any()}


def context(root):
    assert read(root/"execution.json")["exit_code"] == 0
    audit = read(root/"audit.json")
    spec = audit["spec"]
    src, dst = Path(spec["src"]), Path(spec["dst"])
    for p, sha in audit["source"].items():
        check(Path(p), sha)
    labels = read(check(dst/"supervision.json", spec["labels"]))
    inputs = read(check(dst/"inputs.json", spec["input_sha"]))
    check(src/"rig.json", inputs["rig"])
    return audit, src, dst, labels, inputs


def targets(root, ctx, t):
    audit, src, dst, labels, inputs = ctx
    ns = audit["spec"]["times"][t]
    entry = inputs["frames"][t]
    assert [entry["frame"], entry["ns"]] == ns and ns[1] == audit["frames"][t]["ns"]
    gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(), (720, 1280, 3), labels[t]["gt"])
    with np.load(check(dst/f"{t:03}.npz", labels[t]["mask"])) as data:
        ids, sem = data["target"], data["semantic"]
    path = check(root/f"{t:03}.npz", audit["frames"][t]["trace"])
    return gt, ids, sem, path


def wins(rows, field, mult=1):
    result = {}
    for key in set().union(*(r[field] for r in rows)):
        value = np.array([r[field][key][1:] for r in rows if key in r[field]])
        diff = (value-value[:, :1])*mult
        result[key] = [len(value), (diff < 0).sum(0).tolist(), (diff > 0).sum(0).tolist()]
    return result


def evaluate(out, root, extra):
    cv2.setNumThreads(1)
    ctx = context(root)
    audit = ctx[0]
    cand = read(extra/"audit.json")
    assert read(extra/"execution.json")["exit_code"] == 0
    assert all(audit[k] == cand[k] for k in ("spec", "weights", "config", "sources", "seed"))
    fixed = audit["spec"]["name"] == CLIP
    yy, xx = np.indices((720, 1280), dtype="f4")
    rows = []
    for t in range(100):
        gt, ids, sem, path = targets(root, ctx, t)
        with np.load(path) as trace:
            k, z, m, valid = [trace[key] for key in ("k", "z", "m", "valid")]
        static, masks = regions(ids, sem, k, z, fixed)
        idx = {key: np.flatnonzero(v) for key, v in masks.items()}
        imgs = {key: load_frame(root, key, t, audit) for key in audit["frames"][t]["png"]}
        if fixed:
            imgs["occ"] = archive(t, 1)
        for key in ("verified", "boundary"):
            imgs[key] = load_frame(extra, key, t, cand)
        changed = (imgs["verified"] != imgs["boundary"]).any(2)
        assert not (changed & ~static).any()
        err = [im.astype("f4")-gt for im in imgs.values()]
        entry = dict(t=t, score=means(map(l1, err), idx), time={}, edge={}, tint={},
                     changed=means([changed], idx))
        focus = {s: idx[s] for s in ("common1", "common2", "common3", "paint", "shot", "trail")
                 if s in idx}
        entry["delta"] = means([l1(e-err[0]) for e in err], focus)
        for key in ("common1", "common2", "common3", "paint", "trees"):
            if key in masks:
                entry["edge"][key] = detail([gt, *imgs.values()], masks[key])
        if fixed:
            entry["tint"] = means([abs(blue(e)) for e in err], {"shot": idx["shot"]})
        if t:
            u, v = xx+m[0], yy+m[1]
            diffs = [l1(e-cv2.remap(o, u, v, cv2.INTER_LINEAR)) for e, o in zip(err, old, strict=True)]
            entry["time"] = means(diffs, {key: np.flatnonzero(mask & valid) for key, mask in masks.items()})
        old = err
        rows.append(entry)
    totals = {k: summarize(rows, k) for k in ("score", "time", "delta", "tint", "changed")}
    totals["edge"] = {k: np.sum([a["edge"][k] for a in rows if k in a["edge"]], 0).tolist()
                      for k in set().union(*(r["edge"] for r in rows))}
    totals["wins"] = wins(rows, "score")
    write(out/"scores.json", dict(names=list(imgs), source=digest(Path(__file__)),
          audits={str(p): digest(p/"audit.json") for p in (root, extra)}, summary=totals, rows=rows))
    print(list(imgs), totals["edge"])


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
