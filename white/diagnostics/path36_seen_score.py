"""Score the exact matched consecutive observations, after all RGB is sealed."""
from pathlib import Path
import sys

import cv2
import numpy as np

from collect24 import digest, read, write
from diagnostics.detail27 import detail
from diagnostics.echo31_score import check
from diagnostics.trail30_score import load_frame
from rebuild.codec import decode_rgb


def selected(rows, blue):
    t, _, x, y, yaw, gt, drawn, common = rows.T
    ok = (common > 500) & (3*common >= gt+drawn)
    ok &= abs((yaw-(135 if blue else 0)+180)%360-180) < 22.5
    if blue:
        ok &= (x > 0) & (x <= 25) & (abs(y) <= 4)
        motion = (np.diff(x) < -.1) & (np.diff(y) > .03)
    else:
        ok &= (abs(x) < 2) & (y < -2) & (y > -5)
        motion = np.hypot(np.diff(x), np.diff(y)) < .05
    pair = (np.diff(t) == 1) & ok[1:] & ok[:-1] & motion
    return t[1:][pair].astype(int)


def evaluate(out, root, coverage):
    cv2.setNumThreads(1)
    audit = read(root/"audit.json")
    assert read(root/"execution.json")["exit_code"] == 0
    matches = read(check(coverage/"coverage.json", audit["coverage"]))
    config = read(check(Path("runs/m27train01/config.json"), audit["config"]))
    catalog = read(check(Path(config["catalog"]), audit["catalog"]))
    results = []
    for key in ("2Moving", "3Moving"):
        for j, actor, group, count in matches["groups"][key]:
            spec = catalog[j]
            name = spec["name"]
            entry = audit["clips"][name]
            assert entry["spec"] == spec and spec["split"] == "train"
            dst, src = Path(spec["dst"]), Path(spec["src"])
            meta = read(check(dst/"audit.json", spec["audit"]))
            labels = read(check(dst/"supervision.json", spec["labels"]))
            with np.load(check(dst/"coverage.npz", meta["coverage"])) as data:
                obs = data["observations"]
            times = selected(obs[obs[:, 1] == actor], key == "2Moving")
            assert len(times) == count
            rows = []
            for t in times:
                assert entry["frames"][t]["ns"] == spec["times"][t][1]
                with np.load(check(root/name/f"{t:03}.npz", entry["frames"][t]["geometry"])) as d:
                    mask = d["k"] == actor
                with np.load(check(dst/f"{t:03}.npz", labels[t]["mask"])) as d:
                    mask &= d["target"] == actor
                gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(), (720, 1280, 3), labels[t]["gt"])
                imgs = [load_frame(root/name, k, t, entry) for k in ("full", "short")]
                edge = detail([gt, *imgs], mask)
                assert edge[0] == obs[(obs[:, 1] == actor) & (obs[:, 0] == t), 7].item()
                rows.append([int(t), int(not entry["frames"][t]["start"]), *edge,
                             *[float(cv2.absdiff(gt, im)[mask].sum()/3) for im in imgs]])
            totals = np.sum(rows, 0)
            results.append(dict(name=name, group=group, match=key, actor=actor, pairs=count,
                                within=int(totals[1]), edge=totals[2:6].astype(int).tolist(),
                                mae=(totals[6:]/totals[2]).tolist(), rows=rows))
    write(out/"seen.json", dict(results=results, source=digest(Path(__file__)),
          audit=digest(root/"audit.json"), names=["full", "short"]))
    print(len(results), "matched tracks")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
