"""Measure the destination-specific E5 interventions against the normal candidate."""
from pathlib import Path
import sys

import cv2
import numpy as np

from collect24 import digest, read, write
from diagnostics.corr32_score import l1, means
from diagnostics.echo31_score import check
from diagnostics.path36_score import context, regions, targets
from diagnostics.trail30_score import load_frame, summarize


def evaluate(out, root, base, previous, split):
    cv2.setNumThreads(1)
    ctx = context(root)
    r = read(split/"audit.json")
    p = read(check(previous/"audit.json", r["previous"]))
    b = read(check(base/"audit.json", p["base"]))
    assert all(read(f/"execution.json")["exit_code"] == 0 for f in (base, previous, split))
    assert all(r[k] == b[k] == p[k] == ctx[0][k] for k in ("spec", "sources", "weights"))
    rows = []
    for t in range(100):
        gt, ids, sem, path = targets(root, ctx, t)
        with np.load(path) as g:
            _, masks = regions(ids, sem, g["k"], g["z"], True)
        masks["near"] = masks["band2"] | masks["band3"]
        idx = {k: np.flatnonzero(mask) for k, mask in masks.items()}
        normal = load_frame(base, "boundary", t, b)
        e5 = load_frame(previous, "past", t, p)
        own, other, no_own, no_other = [load_frame(split, k, t, r)
                                       for k in ("own", "other", "resetOwn", "resetOther")]
        changes = [cv2.absdiff(normal, a) for a in (e5, own, other)]
        # Also compare each isolation to the combined response pixel by pixel.
        changes.extend(cv2.absdiff(e5, a) for a in (own, other))
        rows.append(dict(t=t, pulse=means([v.sum(-1, dtype="f4")/3 for v in changes], idx),
                         score=means([l1(v.astype("f4")-gt) for v in (normal, no_own, no_other)], idx)))
    summary = dict(score=summarize(rows, "score"),
                   pulse=[summarize(rows[i::10], "pulse") for i in range(10)])
    write(out/"split.json", dict(summary=summary, rows=rows, source=digest(Path(__file__)),
          audits={str(f): digest(f/"audit.json") for f in (root, base, previous, split)},
          pulse=["all", "own", "other", "remaining_after_own", "remaining_after_other"],
          score=["normal", "noOwn", "noOther"]))


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
