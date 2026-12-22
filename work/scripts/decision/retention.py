"""After source freeze, follow the exact rays identified in the preceding audit."""
import json
import hashlib
import csv
import sys
from pathlib import Path

import numpy as np

root = Path.cwd()
run = root/"runs"/sys.argv[1]
baseline = json.loads((root/"reports/phase4/logic.json").read_text())
assert sys.argv[2:] in ([], ["--contact"])
control = "--contact" in sys.argv
arms = ("contact",) if control else ("ground","timing","upper","local")


def checked(p, sha):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
    return p


def read(p):
    return json.loads(p.read_text())


rows = []
for ri, route in enumerate(("straight","turn")):
    home = run/route
    audit = root/"runs/phase4_1"/route/"audit"
    meta = read(audit/"frozen.json")
    prior = root/"runs"/("space01" if not ri else "transfer01_turn")
    pair = root/"runs"/("night_pair_"+route)
    flat = root/"runs/phase4_4a"/route/"flat/data"
    pins = read(audit/"inputs.json")["files"]
    inputs = {arm: read(home/arm/"freeze.json") for arm in arms}
    for arm in arms:
        assert inputs[arm]["arm"]==arm and len(inputs[arm]["frames"])==101
    base = {p:read(p/"study/roadview/frozen.json")["source_range"] for p in (pair,flat)}
    for t in range(101):
        name = f"{t:03d}.npy"
        with np.load(checked(audit/f"{t:03d}.npz",meta["frames"][t]["sha256"])) as f:
            ground, label = f["ground"], f["tag"]
        file = prior/"distance"/name
        gt = np.load(checked(file,pins[str(file.relative_to(root))]))
        a, raw = [np.load(checked(p/"distance"/name,base[p][t])) for p in (pair,flat)]
        new = {k: np.load(checked(home/k/name,inputs[k]["frames"][t]["distance"]),mmap_mode="r") for k in arms}
        for group,tag in (("road",1),("sidewalk",2)):
            select = ground & (label==tag) & (gt>.25) & (gt<=120)
            true = gt[select].astype("d")
            bad = abs(a[select]/true-1) >= .10
            before = abs(raw[select]/true-1) >= .10
            harm, benefit = bad & ~before, ~bad & before
            for k,d in new.items():
                assert np.all(d[select]>.25)
                err = abs(d[select]/true-1)
                rows.append(dict(route=route,t=t,group=group,arm=k,n=len(true),
                    old_harm=int(harm.sum()),old_benefit=int(benefit.sum()),
                    recovered=int((harm&(err<.10)).sum()),lost=int((benefit&(err>=.10)).sum()),
                    fixed10=int((bad&(err<.10)).sum()),broken10=int((~bad&(err>=.10)).sum())))
    for group in ("road","sidewalk"):
        for k in arms:
            total = {key:sum(r[key] for r in rows if r["route"]==route and r["arm"]==k and r["group"]==group)
                     for key in list(rows[0])[4:]}
            assert total["old_harm"]==baseline[group+"_worse10"][ri]
            assert total["old_benefit"]==baseline[group+"_better10"][ri]
            print(route,group,k,total,flush=True)
with (run/("contact_retention.csv" if control else "retention.csv")).open("x") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
