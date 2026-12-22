"""Assess the sealed disagreement test only after both routes have completed."""
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
import csv
import numpy as np


def read(p):
    return json.loads(p.read_text())


def checked(p, sha):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sha,p
    return p


run = Path("runs/phase4_5d_symmetric")
refs = {r:read(run/r/"witness/freeze.json") for r in ("straight","turn")}
out = defaultdict(Counter)
for r,spec in refs.items():
    assert len(spec["frames"])==101
    audit = Path("runs/phase4_1")/r/"audit"
    inputs = read(audit/"inputs.json")["files"]
    prior = Path("runs")/("space01" if r=="straight" else "transfer01_turn")
    labels = read(audit/"frozen.json")["frames"]
    for t,meta in enumerate(spec["frames"]):
        path = prior/"distance"/f"{t:03d}.npy"
        gt = np.load(checked(path,inputs[str(path)])).ravel()
        with np.load(checked(audit/f"{t:03d}.npz",labels[t]["sha256"])) as f:
            tag = f["tag"].ravel()
        with np.load(checked(run/r/f"witness/{t:03d}.npz",meta["sha"])) as f:
            k,a,b,x,y = (f[q] for q in ("key","short","long","first","second"))
        valid = (gt[k]>.25)&(gt[k]<=120)
        target = gt[k].astype("d")
        first = abs(a-target)
        second = abs(b-target)
        for u in (-1,0,1):
            for v in (-1,0,1):
                mask = valid & (x==u) & (y==v)
                for g in ("all",1,2,3,9,26):
                    select = mask if g=="all" else mask & (tag[k]==g)
                    m,n,d = first[select],second[select],target[select]
                    counts = dict(n=len(m),short_better=int((m<n).sum()),long_better=int((n<m).sum()),
                        short_error=float((m/d).sum()),long_error=float((n/d).sum()),
                        short_severe=int((m>.2*d).sum()),long_severe=int((n>.2*d).sum()))
                    for section in (r,"all"):
                        out[section,g,u,v].update(counts)
rows = [dict(route=r,tag=g,short_witness=u,long_witness=v,**x) for (r,g,u,v),x in out.items()]
with (run/"witness.csv").open("x") as f:
    writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    if row["route"]==row["tag"]=="all":
        print(*row.values())
