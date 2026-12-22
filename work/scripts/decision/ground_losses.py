"""Where did a previously correct road or sidewalk pixel lose its source?"""
from collections import Counter
import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"phase4"))
from logic_audit import checked, read, target_vehicle, np


run = Path("runs/phase4_5d")
tally = Counter()
with (run/"transitions.csv").open() as f:
    control = {(q["route"],q["group"]):int(q["loss_hole"]) for q in csv.DictReader(f) if q["arm"]=="ground"}
for r in ("straight","turn"):
    home = run/r
    before = Path("runs/phase4_5b")/r/"mixlocal"
    after = home/"project_ground"
    visual = after/"data"
    spec = read(after/"freeze.json")
    score = read(home/"score/freeze.json")
    pins = read(checked(home/"score/inputs.json",score["files"]["inputs.json"]))
    current = read(checked(before/"freeze.json",pins[str(before/"freeze.json")]))["frames"]
    actor = read(Path("runs/transfer01_turn/review/audit.json"))["actors"][0] if r=="turn" else None
    layer_names = ("study/roadview","study/road_checked","study/env_texture8","study/env_columns8",
                   "study/body_added8","study/shift_added8","study/recovery_result8","final","clean","lateral")
    hashes = {k:read(checked(visual/k/"frozen.json",spec["layers"][k+"/frozen.json"]))["frames"] for k in layer_names}
    labels = np.empty((101,4*768*768),"B")
    for t in range(101):
        def layer(name):
            return np.load(checked(visual/name/f"{t:03d}.npz",hashes[name][t]))
        file = Path("runs/phase4_1")/r/"audit"/f"{t:03d}.npz"
        with np.load(checked(file,pins[str(file)])) as f:
            labels[t] = f["tag"].ravel()
        _,z,tag = target_vehicle(r,t,pins,actor)
        with np.load(checked(before/f"{t:03d}.npz",current[t])) as f:
            key = f["owner"].T.copy().view("i").reshape(z.shape)
            depth = f["depth"].T.copy().view("f").reshape(z.shape)
            age = f["age"].astype("i")
        good = (key>=0)&(depth>0)&(z>.25)&(z<=120)&(abs(z-depth)<=np.maximum(.20,.02*z))
        good &= labels[t-age,key]==tag
        with np.load(checked(after/f"{t:03d}.npz",spec["frames"][t]["sha"])) as f:
            missing = f["owner"]<0
            state = f["status"]
        with layer("study/roadview") as a,layer("study/road_checked") as b:
            present = a["base8"]>=0
            present.flat[a["i8"][b["8"]]] = True
        initial = present.copy()
        for name in layer_names[2:7]:
            with layer(name) as f:
                present.flat[f["flat"]] = True

        def apply(name):
            result = present.copy()
            with layer(name) as f:
                result.flat[f["removed"]] = False
                result.flat[f["added"]] = True
            return result

        policy = apply("final")
        clean = apply("clean")
        assert np.array_equal(apply("lateral"),~missing)
        for g,code in (("road",1),("sidewalk",2)):
            mask = (tag==code)&good&missing
            # First stage after which this location stays empty.
            layer_id = np.where(clean,4,np.where(policy,3,np.where(present,2,np.where(initial,1,0))))
            packed = 100*layer_id + 10*(age>0) + state
            for kind,n in zip(*np.unique(packed[mask],return_counts=True)):
                for name in (r,"all"):
                    tally[name,g,int(kind//100),int((kind//10)%10),int(kind%10)] += int(n)
    for g in ("road","sidewalk"):
        assert sum(v for k,v in tally.items() if k[:2]==(r,g))==control[r,g]
rows = [dict(route=r,group=g,last_stage=s,previous_history=h,status=x,n=n) for (r,g,s,h,x),n in sorted(tally.items())]
with (run/"ground_losses.csv").open("x") as f:
    writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
for g in ("road","sidewalk"):
    print(g,[sum(v for k,v in tally.items() if k[:3]==("all",g,s)) for s in range(5)])
