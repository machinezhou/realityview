"""Decompose source-to-Follow regressions, preserving the denominator of the sealed scorer."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from paired_common import decode_z, decode_id


def read(p):
    return json.loads(p.read_text())


def checked(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
    return p


def truth(i):
    def layer(p):
        return np.load(checked(p,pins[str(p)]))
    if route=="turn":
        base = Path("runs/transfer01/raw")
        with layer(base/f"depth/{100+i:03d}.npz") as a,layer(base/f"instance_segmentation/{100+i:03d}.npz") as b:
            z = decode_z(a["mid"])
            who,tag = decode_id(b["mid"])
        ego = read(Path("runs/transfer01_turn/review/audit.json"))["actors"][0]
    else:
        with layer(Path(f"runs/space01/truth_8m/{i:03d}.npz")) as a:
            z = decode_z(a["depth"])
            who,tag = decode_id(a["instance_segmentation"])
        ego = np.bincount(who[270:320,410:421].ravel()).argmax()
    return z,tag,(z>.25)&(z<=120)&~((tag==14)&(who==ego))


def classify(folder,t,h,old=False):
    with np.load(checked(folder/f"{t:03d}.npz",h)) as f:
        z,k,a = f["depth"],f["owner"],f["age"]
        if old:
            k = k.T.copy().view("i").reshape(480,832)
            z = z.T.copy().view("f").reshape(480,832)
    tag = labels[t-a.astype("i"),k]
    # Order matters: count missing, mismatched surface, depth then success.
    return np.where(k<0,0,np.where(tag!=category,1,np.where((z<=0)|(abs(z-gt)>tol),2,3)))


base = Path("runs")/sys.argv[1]
rows = defaultdict(Counter)
groups = {"environment":None,"road":1,"sidewalk":2,"vegetation":9,"buildings":3,"bridge":26,"markings":24}
for route in ("straight","turn"):
    root = base/route
    source = Path("runs/phase4_1")/route/"audit"
    frames = read(source/"frozen.json")["frames"]
    pins = read(source/"inputs.json")["files"]
    old = Path("runs/phase4_5b")/route/"mixlocal"
    audit = read(root/"score/freeze.json")
    inputs = read(checked(root/"score/inputs.json",audit["files"]["inputs.json"]))
    current = read(checked(old/"freeze.json",inputs[str(old/"freeze.json")]))["frames"]
    with checked(root/"score/frames.csv",audit["files"]["frames.csv"]).open() as f:
        match = {(int(r["t"]),r["arm"],r["group"]):r for r in csv.DictReader(f)}
    plans = ["ground","timing","upper","local"]
    proj = {k:read(checked(root/("project_"+k)/"freeze.json",inputs[f"runs/input/project_{k}/freeze.json"]))["frames"] for k in plans}
    labels = np.empty((101,4*768*768),"B")
    for t in range(101):
        with np.load(checked(source/f"{t:03d}.npz",frames[t]["sha256"])) as f:
            labels[t] = f["tag"].ravel()
        gt,category,valid = truth(t)
        tol = np.maximum(.20,.02*gt)
        before = classify(old,t,current[t],True)
        for arm in plans:
            after = classify(root/("project_"+arm),t,proj[arm][t]["sha"])
            for g,tag in groups.items():
                mask = valid if tag is None else valid&(category==tag)
                switches = np.bincount((4*before+after)[mask],minlength=16).reshape(4,4)
                a = match[t,arm,g]
                assert switches[:,3].sum()==int(a["correct"])
                assert switches[3,:3].sum()==int(a["loss"])
                assert switches[:3,3].sum()==int(a["gain"])
                q = dict(gain_hole=switches[0,3],gain_class=switches[1,3],gain_depth=switches[2,3],
                         loss_hole=switches[3,0],loss_class=switches[3,1],loss_depth=switches[3,2])
                for r in ("all",route):
                    rows[r,arm,g].update(q)
            before = after
records = [dict(route=r,arm=k,group=g,**v) for (r,k,g),v in rows.items()]
with (base/"transitions.csv").open("x") as f:
    writer = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
for r in records:
    if r["route"]=="all" and r["group"] in ("road","sidewalk","environment"):
        print(*r.values())
