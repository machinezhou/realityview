"""Roll up the sealed factorial experiment. No mutations to the frame records."""
from pathlib import Path
import csv,json,hashlib
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[3]
job=ROOT/"runs/phase4_5f"
out=ROOT/"reports/phase4/recheck45"
routes=("straight","turn")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def export(name,records):
    with (out/(name+".csv")).open("x") as f:
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def aggregate(name,cols):
    stats=defaultdict(Counter)
    for r in routes:
        d=job/r/"score"
        path=d/(name+".csv")
        if not path.exists():
            assert r=="straight" and name=="slope"
            continue
        assert read(d/"trace.json")["csv"][path.name]==sha(path)
        with path.open() as f:
            for row in csv.DictReader(f):
                items={k:(float(v) if k=="abs_sum" else int(v)) for k,v in row.items() if k not in [*cols,"t"]}
                if name=="frames":
                    items["positive"]=int(items["gain"]>items["loss"])
                    items["negative"]=int(items["gain"]<items["loss"])
                for route in (r,"all"):
                    stats[route,*[row[c] for c in cols]].update(items)
    records=[]
    for (route,*ids),v in stats.items():
        keys=dict(zip(cols,ids))
        if name=="frames":
            v["net"]=v["gain"]-v["loss"]
            v["strict_net"]=v["strict_gain"]-v["strict_loss"]
        if name=="source":
            v["relative_error"]=round(v["abs_sum"]/max(1,v["covered"]),9)
        records.append(dict(route=route,**keys,**v))
    export("targets" if name=="frames" else name,records)
    return records


if __name__=="__main__":
    out.mkdir(exist_ok=False)
    totals=aggregate("frames",["arm","reference","group"])
    baseline=read(ROOT/"reports/phase4/follow8.json")["references"]["mixlocal"]
    assert all(next(q for q in totals if q["group"]=="environment" and q["route"]=="all" and
                   q["arm"]=="mixlocal")[k]==n for k,n in baseline.items())
    for name,cols in (("decisions",["arm","group"]),("temporal",["arm"]),("source",["arm","group"]),
                      ("slope",[]),("rays",["group"])):
        aggregate(name,cols)
    selections=[]
    for route in routes:
        for arm in ("history","both"):
            rows=read(job/route/arm/"freeze.json")["frames"]
            selections.append(dict(route=route,arm=arm,**{k:sum(row[k] for row in rows) for k in rows[0] if k not in ("t","sha")}))
    export("selection",selections)
    print("PASS",len(totals))
