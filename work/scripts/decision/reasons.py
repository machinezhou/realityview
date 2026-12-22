"""Post-freeze diagnostic of decisions. Counterfactuals are *not* scoring inputs."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import csv
import json
import sys

import numpy as np

root = Path.cwd()
run = root/"runs"/sys.argv[1]
sym = run.name.endswith("_symmetric")
table = defaultdict(Counter)


def read(p):
    return json.loads(p.read_text())


def checked(p, sha):
    with p.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==sha,p
    return p


def record(arm, groups, key, old, new):
    y = gt[key]
    lab = tag[key]
    valid = (y>.25) & (y<=120)
    assert ((old>0)&(new>0)).all() and len(old)==len(groups)
    ix = np.flatnonzero(valid)
    r = y[ix].astype("d")
    a = abs(old[ix]/r-1)
    b = abs(new[ix]/r-1)
    kind = (groups[ix].astype("i")+3)*32 + lab[ix].astype("i")
    assert (lab[ix]<32).all()
    counters = dict(n=None,better=b<a,worse=b>a,fixed10=(a>=.1)&(b<.1),broken10=(a<.1)&(b>=.1),
        fixed20=(a>.2)&(b<=.2),broken20=(a<=.2)&(b>.2),error_before=a,error_after=b)
    for metric, values in counters.items():
        buckets = np.bincount(kind,weights=values)
        for j in np.flatnonzero(buckets):
            v = float(buckets[j]) if metric.startswith("error_") else int(buckets[j])
            for section in [route,"all"]:
                for label in [j%32,"all"]:
                    table[section,arm,j//32-3,label][metric] += v


for route in ("straight","turn"):
    home = run/route
    audit = root/"runs/phase4_1"/route/"audit"
    meta = read(audit/"frozen.json")
    prior = root/"runs"/("space01" if route=="straight" else "transfer01_turn")
    pins = read(audit/"inputs.json")["files"]
    stages = ["ground","timing","upper","local"] + ([] if sym else ["contact"])
    specs = {k:read(home/k/"freeze.json")["frames"] for k in stages}
    for t in range(101):
        def trace(k):
            spec = specs[k][t]
            return np.load(checked(home/k/f"{t:03d}.npz",spec["alternatives" if k=="ground" else "trace"]))
        with np.load(checked(audit/f"{t:03d}.npz",meta["frames"][t]["sha256"])) as f:
            tag = f["tag"].ravel()
        path = prior/"distance"/f"{t:03d}.npy"
        gt = np.load(checked(path,pins[str(path.relative_to(root))])).ravel()
        d = {k:np.load(checked(home/k/f"{t:03d}.npy",v[t]["distance"]),mmap_mode="r").ravel() for k,v in specs.items()}
        with trace("ground") as alt, trace("timing") as vote:
            idx, why, short = alt["key"],vote["reason"],alt["short"]
            long = d["ground"][idx]
            use_short = (why<0) if sym else (why!=1)&(why!=2)
            output = d["timing"][idx]
            assert np.array_equal(np.where(use_short,short,long),output)
            # Compare the selected (or preserved) interval to the alternative.
            record("timing",why,idx,np.where(use_short,long,short),output)
        for arm, before in zip(stages[2:],stages[1:]):
            with trace(arm) as f:
                if arm == "contact":
                    idx, why = f["keys"],f["why"]
                else:
                    idx, why = f["key"],f["reason"]
                    keep = d[before][idx]!=d[arm][idx]
                    idx, why = idx[keep],why[keep]
            assert len(idx)==np.count_nonzero(d[before]!=d[arm]),(arm,t,len(idx),np.count_nonzero(d[before]!=d[arm]))
            record(arm,why,idx,d[before][idx],d[arm][idx])
rows = []
for (r,k,j,g),counts in table.items():
    rows.append(dict(route=r,arm=k,reason=j,tag=g,**{key:counts[key] for key in "n better worse fixed10 broken10 fixed20 broken20 error_before error_after".split()}))
    if r=="all" and g=="all":
        print(k,j,dict(counts),flush=True)
with (run/"reasons.csv").open("x") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
