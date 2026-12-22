"""Seal supplementary tables, environment and immutable local execution records."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
from summary import *

def merge(folder,name,cols):
    totals=defaultdict(Counter)
    for r in routes:
        where=job/r/folder
        path=where/(name+".csv")
        assert read(where/"trace.json")["results"][path.name]==sha(path)
        with path.open() as f:
            for row in csv.DictReader(f):
                for route in (r,"all"):
                    totals[route,*[row[k] for k in cols]].update({k:int(v) for k,v in row.items() if v and k not in ["t",*cols]})
    records=[{"route":r,**dict(zip(cols,x)),**c} for (r,*x),c in totals.items()]
    with (out/(name+".csv")).open("x") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in records for k in row)),lineterminator="\n")
        w.writeheader()
        w.writerows(records)

merge("audit","pairs",["condition","group"])
merge("audit","removed",["group"])
merge("footprint","footprint",["condition","group"])
merge("current","current",["arm","group"])

stats={}
proof={}
for r in routes:
    folder=job/r
    for arm in ("measure","range","project_range","history","both","fresh"):
        path=folder/arm/"freeze.json"
        spec=read(path)
        for file,h in spec["code"].items():
            assert sha(ROOT/file)==h
        for file,h in spec["space"].items():
            assert sha(HERE.parent/"space"/file)==h
        for t,rec in enumerate(spec["frames"]):
            ext,key=("npy","distance") if arm=="range" else ("npz","sha")
            assert sha(folder/arm/f"{t:03d}.{ext}")==rec[key]
        proof[arm+"_"+r]=sha(path)
    for arm in ("score","audit","footprint","current"):
        path=folder/arm/"trace.json"
        spec=read(path)
        assert spec["status"]=="PASS" and spec["manifest"]==sha(folder/arm/"inputs.json")
        if arm=="score":
            assert all(sha(folder/arm/(name+".mp4"))==h for name,h in
                zip(["comparison","review","both"],spec["videos"]))
            score=folder/arm/"scorer.py" if r=="turn" else HERE/"score.py"
            assert sha(score)==read(folder/arm/"inputs.json")["work/scripts/parallax/score.py"]
        proof[arm+"_"+r]=sha(path)
for log in sorted((job/"logs").iterdir()):
    info=read(log/"execution.json")
    if log.name=="checks_straight":
        assert info["exit_code"]!=0
        continue
    assert info["exit_code"]==0 and info["stop_reason"] is None
    with (log/"resources.csv").open() as f:
        rows=list(csv.DictReader(f))
    stats[log.name]=dict(seconds=round(info["elapsed_s"],2),
        peak_device_mib=max(int(t["gpu_used_mib"]) for t in rows if t["gpu_used_mib"]),
        min_system_available_kib=min(int(t["system_available_kib"]) for t in rows if t["system_available_kib"]),
        execution=sha(log/"execution.json"),resources=sha(log/"resources.csv"))
receipt=dict(scope="CARLA 8m, paired 2 x 101, development only",official="c2d7c09",
    seed=0,lookahead=0,engineering="PASS",quality="FAIL",independent="NOT_RUN",
    run=job.name,config=sha(ROOT/"work/configs/resource_limits.json"),
    checks=read(job/"straight/checks_precision/checks.json"),
    retained=["straight/checks","failed_rotation","failed_encoder","failed_title"],
    turn_scoring_source=sha(job/"turn/score/scorer.py"),proof=proof,stats=stats,
    code={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.is_file()},
    files={p.name:sha(p) for p in sorted(out.glob("*.csv"))})
with (out/"receipt.json").open("x") as f:
    json.dump(receipt,f,indent=2)
    f.write("\n")
print("PASS",len(proof),len(stats),len(receipt["files"]))
