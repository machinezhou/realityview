"""Read sealed results, verify paired deltas and export a local review and lightweight evidence."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from collections import defaultdict, Counter

here = Path(__file__).resolve().parent
root = here.parents[2]
run = root/"runs"/"phase4_5d"
sym = root/"runs"/"phase4_5d_symmetric"
dest = root/"reports/phase4/decision"
routes = ("straight","turn")
partial = "--partial" in sys.argv
check = "--check" in sys.argv
scores = ["score"] if partial else ["score","contact_score","symmetric"]
if "--with-contact" in sys.argv and partial:
    scores.append("contact_score")
files = {}
proof = {}
activity = []


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def put(path, data):
    if check:
        assert path.read_bytes() == data,path
    else:
        with path.open("xb") as output:
            output.write(data)
    if path.parent==dest:
        files[path.name] = sha(path)


def table(name,rows):
    buffer = io.StringIO()
    w = csv.DictWriter(buffer,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    put(dest/name,buffer.getvalue().encode())


def counts(row,exclude):
    return {k:(float(v) if k in ("abs_sum","error_sum") else int(v))
            for k,v in row.items() if k not in exclude}


views = {}
parents = {}
target = defaultdict(Counter)
source = defaultdict(Counter)
ground = defaultdict(Counter)
temporal = defaultdict(Counter)
per_frame = []
direct = defaultdict(Counter)
old = root/"runs/phase4_5c_checked"
archive = read(root/"reports/phase4/surfaces/receipt.json")
metric_fields = ("n","correct","strict","same","holes","history","leak")


def rename(arm):
    if stage=="symmetric" and arm in ("timing","upper","local","history"):
        return "sym_"+arm
    return arm


for r in routes:
    previous = old/r/"score"
    assert sha(previous/"freeze.json")==archive["proof"]["score_"+r]
    assert sha(previous/"frames.csv")==read(previous/"freeze.json")["files"]["frames.csv"]
    expected = {(q["arm"],int(q["t"]),q["group"]):q for q in csv_rows(previous/"frames.csv")}
    views[r] = defaultdict(list)
    for stage in scores:
        folder = sym/r/"score" if stage=="symmetric" else run/r/stage
        info = read(folder/"freeze.json")
        assert info["status"]=="PASS" and info["route"]==r
        for f,k in info["files"].items():
            assert sha(folder/f)==k,f
        version = read(folder/"inputs.json")["work/scripts/decision/score.py"]
        original = run/"failures/second_score/score.py"
        assert version==sha(here/"score.py") or (stage=="score" and r=="turn" and version==sha(original))
        for row in csv_rows(folder/"images.csv"):
            assert sha(folder/row["arm"]/f'{int(row["t"]):03d}.png') == row["sha"]
        take = lambda a: stage=="score" or (a.startswith("sym_") if stage=="symmetric" else a.startswith("contact"))
        for a,p in info["parent"].items():
            a,p = rename(a),rename(p)
            if take(a):
                assert parents.setdefault(a,p)==p
        for row in csv_rows(folder/"frames.csv"):
            a,g,t = rename(row["arm"]),row["group"],int(row["t"])
            row["arm"] = a
            if a in ("A","mixlocal","patch_guard") and int(row["n"]):
                prev = expected["base" if a=="mixlocal" else a,t,g]
                assert all(int(row[k])==int(prev[k]) for k in metric_fields),(r,t,a,g)
            if not take(a):
                if g=="environment":
                    assert views[r][a][t]==[int(row[k]) for k in ("correct","strict","holes")]
                continue
            x = counts(row,("arm","t","group"))
            if g=="environment":
                assert t==len(views[r][a])
                views[r][a].append([x[k] for k in ("correct","strict","holes")])
                per_frame.append(dict(route=r,**row))
            q=x["gain"]-x["loss"]
            x.update(positive=int(q>0),negative=int(q<0))
            for route in (r,"all"):
                target[route,a,g].update(x)
        for row in csv_rows(folder/"source.csv"):
            a,g=rename(row["arm"]),row["group"]
            if take(a):
                for route in (r,"all"):
                    source[route,a,g].update(counts(row,("arm","group")))
        for fname, bucket in [("temporal.csv",temporal),("ground.csv",ground)]:
            for row in csv_rows(folder/fname):
                a = rename(row["arm"])
                if take(a):
                    for route in (r,"all"):
                        bucket[route,a,row.get("tag","")].update(counts(row,("arm","t","tag")))
    assert all(len(q)==101 for q in views[r].values())
    assert len(views[r]) == len(parents)

for stage, path in [("score",run/"retention.csv"),("contact_score",run/"contact_retention.csv"),("symmetric",sym/"retention.csv")]:
    if stage not in scores:
        continue
    for row in csv_rows(path):
        if stage=="symmetric" and row["arm"]=="ground":
            continue
        for route in (row["route"],"all"):
            direct[route,rename(row["arm"]),row["group"]].update(counts(row,("arm","route","group","t")))
summary = []
groups = []
for (r,a,g),x in target.items():
    for label,ref in [("",parents[a]),("A","A"),("S","patch_guard")]:
        other = target[r,ref,g]
        assert x["n"]==other["n"]
        assert x["gain"+label]-x["loss"+label]==x["correct"]-other["correct"]
        assert x["strict_gain"+label]-x["strict_loss"+label]==x["strict"]-other["strict"]
    m = target[r,parents[a],g]
    assert x["holes"]-m["holes"] == x["coverage_minus"]-x["coverage_plus"]
    row = dict(route=r,arm=a,previous=parents[a],group=g,net=x["correct"]-m["correct"],
               strict_net=x["strict"]-m["strict"],hole_change=x["holes"]-m["holes"],
               vs_A=x["correct"]-target[r,"A",g]["correct"],
               vs_patch_guard=x["correct"]-target[r,"patch_guard",g]["correct"],**x)
    groups.append(row)
    if g != "environment":
        continue
    y = temporal[r,a,""]
    field = parents[a] if a.endswith("history") else a
    common = source[r,field,"common"]
    full = source[r,field,"all"]
    moving = source[r,field,"moving"]
    assert full["lost"]==0 and common["covered"]==common["n"]
    if a!="A":
        assert full["covered"]==source[r,"mixlocal","all"]["covered"]
    summary.append(dict(**row,geometry=x["correct"]/x["n"],strict_rate=x["strict"]/x["n"],
          fixed_error=common["abs_sum"]/common["covered"],severe=full["over20"],extreme=full["over50"],
          moving_severe=moving["over20"],moving_error=moving["abs_sum"]/moving["covered"],
          flip=y["flip"]/y["pairs"],cover_flip=y["cover_flip"]/y["pairs"],mae=y["color"]/(3*y["n"])))
    print(r,a,"net",row["net"],row["strict_net"],"holes",row["hole_change"],"vs old",row["vs_patch_guard"],
          "fixed",round(summary[-1]["fixed_error"]*100,3),full["over20"],"moving",moving["over20"])
assert target["all","A","environment"]["n"]==68_814_380
assert target["all","patch_guard","environment"]["correct"]==35_795_530
if partial:
    sys.exit()
for p in sorted((run/"logs").iterdir())+sorted((sym/"logs").iterdir())+sorted((run/"failures").glob("*/log_*")):
    record = read(p/"execution.json")
    failed = "failures" in p.parts
    assert bool(record["exit_code"])==failed and record["stop_reason"] is None
    samples = csv_rows(p/"resources.csv")
    activity.append(dict(name=str(p.relative_to(root/"runs")),status="FAIL" if failed else "PASS",
          elapsed_s=record["elapsed_s"],disk=record["last_project_disk_bytes"],
          gpu_mib=max(int(i["gpu_used_mib"]) for i in samples if i["gpu_used_mib"]),
          available_kib=min(int(i["system_available_kib"]) for i in samples if i["system_available_kib"]),
          execution=sha(p/"execution.json"),log=sha(p/"stdout.log"),resources=sha(p/"resources.csv")))
for base,r in [(b,r) for b in (run,sym) for r in routes]:
    for p in sorted((base/r).glob("*/freeze.json")):
        proof[str(p.relative_to(root/"runs"))] = sha(p)
        spec = read(p)
        for n,k in spec.get("code",{}).items():
            assert sha(root/n)==k,n
        if "frames" in spec:
            assert len(spec["frames"])==101
            for t,row in enumerate(spec["frames"]):
                assert row["t"]==t
                if "distance" in row:
                    assert row["distance"]==sha(p.parent/f"{t:03d}.npy")
                for key in ("sha","trace","alternatives"):
                    if key in row:
                        assert row[key]==sha(p.parent/f"{t:03d}.npz")
for base,names in [(run,["control.json","start.json","retention.csv","retention.original.py","contact_retention.csv",
                          "reasons.csv","reasons.original.py","transitions.csv","ground_losses.csv","failures/first_score/score.py",
                          "failures/second_score/score.py","failures/second_score/reasons.py"]),
                   (sym,["start.json","witness.json","witness.csv","retention.csv","reasons.csv"])]:
    for p in names:
        proof[base.name+"/"+p] = sha(base/p)
for p in sorted((run/"inspection").glob("*.png")):
    proof["inspection/"+p.name] = sha(p)
for info in (read(run/"control.json"),read(sym/"start.json"),read(sym/"witness.json")):
    for n,k in info["code"].items():
        assert sha(here/n)==k,n
assert read(run/"start.json")["pins"]["limits"]==read(sym/"start.json")["limits"]==sha(root/"work/configs/resource_limits.json")
reasons = csv_rows(run/"reasons.csv")
for row in csv_rows(sym/"reasons.csv"):
    row["arm"] = "sym_"+row["arm"]
    reasons.append(row)
selection = []
for base,stem,arm in [(run,"history","history"),(run,"contact_history","contact_history"),(sym,"history","sym_history")]:
    total = Counter()
    for r in routes:
        frame_log = read(base/r/stem/"freeze.json")["frames"]
        count = {k:sum(q[k] for q in frame_log) for k in ("near_offers","far_offers","near","far","removed")}
        assert count["removed"]>=target[r,arm,"environment"]["coverage_minus"]
        selection.append(dict(route=r,arm=arm,**count))
        total.update(count)
    selection.append(dict(route="all",arm=arm,**total))
for r in routes:
    for f in (run/r/"score",run/r/"contact_score",sym/r/"score"):
        assert read(f/"freeze.json")["video"]==sha(f/"comparison.mp4")
if not check:
    dest.mkdir()
script = {p.name:sha(p) for p in sorted(here.iterdir()) if p.is_file()}
table("overview.csv",summary)
table("targets.csv",groups)
table("frames.csv",per_frame)
table("source.csv",[dict(route=r,arm=a,group=g,mean=x["abs_sum"]/max(1,x["covered"]),**x)
                    for (r,a,g),x in source.items()])
table("ground.csv",[dict(route=r,arm=a,tag=g,**x) for (r,a,g),x in ground.items()])
table("retention.csv",[dict(route=r,arm=a,group=g,**x) for (r,a,g),x in direct.items()])
table("executions.csv",activity)
table("reasons.csv",reasons)
table("selection.csv",selection)
table("witness.csv",csv_rows(sym/"witness.csv"))
table("transitions.csv",csv_rows(run/"transitions.csv"))
table("ground_losses.csv",csv_rows(run/"ground_losses.csv"))
page = (here/"review.html").read_text().replace("__DATA__",json.dumps(views,separators=(",",":")))
put(run/"index.html",page.encode())
receipt = dict(plan=read(run/"start.json"),source=script,artifacts=proof,files=files,viewer=sha(run/"index.html"),
               config=sha(root/"work/configs/resource_limits.json"),baseline=sha(root/"reports/phase4/surfaces/receipt.json"),
               status="PASS",holdout="NOT_RUN")
put(dest/"receipt.json",(json.dumps(receipt,indent=2)+"\n").encode())
print("PASS",len(activity),"jobs",len(groups),"target groups")
