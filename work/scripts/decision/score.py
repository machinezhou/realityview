"""Post-freeze paired assessment only. No imports from the new visual decisions."""
from frozen import *
from numba import njit
from night_media import row as panel, Video
import csv
import hashlib
import os

here = Path(__file__).parent
extra = os.environ["ARM"] == "contact_score"
final = "contact_history" if extra else "history"
if extra:
    pin(here / "contact_score.py")
src = RUN / "input"
old_run = RUN / "phase4_5c_checked" / ROUTE
old_mid = RUN / "phase4_5b" / ROUTE
old_a = RUN / "phase4_5a" / ROUTE
report = ROOT / "reports/phase4/surfaces"
receipt = meta(pin(report / "receipt.json"))
pin(here / "score.py")
plan = meta(pin(here / "plan.json"))
control = ("A","mixlocal","patch_guard")
arms = ["local","contact"] if extra else plan["stages"][1:-1]
names = (*control,*arms,"history") + (("contact_history",) if extra else ())
parent = dict(A="A", mixlocal="A", patch_guard="mixlocal", ground="mixlocal",
              timing="ground", upper="timing", local="upper", history="local")
if extra:
    parent.update(local="mixlocal",contact="local",contact_history="contact")
parent = {k:parent[k] for k in names}
# Compile the exact previously sealed source metrics, target tally and ID mapping.
previous = pin(here.parent / "surfaces/score.py", receipt["code"]["score.py"])
body = previous.read_text()
exec(compile(body[body.index("source_names="):body.index("frozen_csv=")], str(previous), "exec"))
with pin(report/"frames.csv",receipt["files"]["frames.csv"]).open() as f:
    expected_rows = {(int(r["t"]),r["arm"],r["group"]):r for r in csv.DictReader(f) if r["route"]==ROUTE}
with pin(report/"targets.csv",receipt["files"]["targets.csv"]).open() as f:
    expected_groups = {(r["arm"],r["group"]):r for r in csv.DictReader(f) if r["route"]==ROUTE}
with pin(report/"source.csv",receipt["files"]["source.csv"]).open() as f:
    expected_src = {(r["arm"],r["group"]):r for r in csv.DictReader(f) if r["route"]==ROUTE}
trace = {}
for name in [*arms,*("project_"+a for a in arms),"history"] + (["contact_history"] if extra else []):
    spec = meta(pin(src/name/"freeze.json"))
    assert spec["arm"] == name and spec["lookahead"]==0 and len(spec["frames"]) == N
    for p,h in spec["code"].items():
        pin(ROOT/p,h)
    for p,h in spec["space"].items():
        pin(here.parent/"space"/p,h)
    for p,h in spec["inputs"].items():
        if p.endswith("/freeze.json") and p != "search/freeze.json":
            actual = p.replace("projection/","project_local/")
            if name == "contact_history":
                actual = {"project_local/freeze.json":"project_contact/freeze.json",
                          "local/freeze.json":"contact/freeze.json"}.get(actual,actual)
            pin(src/actual,h)
    trace[name] = spec["frames"]
archives = {k:meta(pin(old_run/k/"freeze.json",receipt["proof"][k+"_"+ROUTE])) for k in ("patch","sweep","votes")}
refs = archives["sweep"]["inputs"]
mix = meta(pin(old_mid/"mixlocal/freeze.json",refs["mixlocal/freeze.json"]))
mix_ranges = meta(pin(old_mid/"mixlocal/ranges.json",refs["mixlocal/ranges.json"]))["frames"]
polar = meta(pin(old_mid/"sources/manifest.json",refs["sources/manifest.json"]))
mask = np.load(pin(old_mid/"sources/mask.npy",polar["mask"]))
long = meta(pin(old_a/"prefer/ranges.json",refs["prior/ranges.json"]))["frames"]


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def old_ranges(t):
    a = dist(PAIR,t)
    with np.load(pin(old_a/"prefer"/f"d{t:03d}.npz",long[t]["digest"])) as r:
        b = (a.view("u4") ^ r["xor"]).view("f")
    with np.load(pin(file_at(old_mid/"sources/local",t),polar["frames"][t]["arms"]["local"]["sha"])) as r:
        b[mask] = r["d"]
    assert sha(b) == mix_ranges[t]["raw"]
    c = b.copy()
    with np.load(pin(file_at(old_run/"sweep",t),archives["sweep"]["frames"][t]["sha"])) as r:
        use = r["kind"]==1
        c.flat[r["key"][use]] = r["range"][use]
    assert sha(c) == archives["patch"]["frames"][t]["raw"]
    return {"A":a,"mixlocal":b,"patch_guard":c}


def unpack(t, path, digest):
    with np.load(pin(file_at(path,t),digest)) as r:
        return (r["color"],r["depth"].T.copy().view("f").reshape(480,832),
                r["owner"].T.copy().view("i").reshape(480,832),r["age"])


def products(t):
    k,h,z = provenance(0,t)
    a = cv.imread(str(old(AB[0]/f"input/frames_pc/{t:04d}.png")))
    b = unpack(t,old_mid/"mixlocal",mix["frames"][t])
    im,z1,k1,h1 = unpack(t,old_run/"patch",archives["patch"]["frames"][t]["sha"])
    with np.load(pin(old_run/"votes"/f"patch_{t:03d}.npz",archives["votes"]["records"]["patch"][t]["sha"])) as r:
        ok = r["policy"]>0
    with np.load(file_at(old_run/"patch",t)) as r:
        f, owners, ages, values, rgb = [r[q][ok] for q in ("f","k","h","s","rgb")]
    im.reshape(-1,3)[f] = rgb
    z1.flat[f],k1.flat[f],h1.flat[f] = values, owners, ages
    out = {"A":(a,z,k,h),"mixlocal":b,"patch_guard":(im,z1,k1,h1)}
    for name in arms:
        arm = "project_"+name
        with np.load(pin(file_at(src/arm,t),trace[arm][t]["sha"])) as r:
            out[name] = tuple(r[q] for q in ("color","depth","owner","age"))
    out["history"] = apply_history(t,out["local"],"history")
    if extra:
        out["contact_history"] = apply_history(t,out["contact"],"contact_history")
    return out


def apply_history(t, base, name):
    im,z,k,h = (q.copy() for q in base)
    with np.load(pin(file_at(src/name,t),trace[name][t]["sha"])) as r:
        drop, f, owners, ages, values, rgb = [r[q] for q in ("removed","f","k","h","z","color")]
    assert np.all(k.flat[f] >= 0) and np.all(k.flat[drop] >= 0)
    z.flat[drop],k.flat[drop],h.flat[drop] = 0,-1,0
    im.reshape(-1,3)[drop] = 0
    z.flat[f],k.flat[f],h.flat[f] = values, owners, ages
    im.reshape(-1,3)[f] = rgb
    return im,z,k,h


def video_frame(images, truth_image, t):
    if extra:
        return np.vstack((panel(t,images["patch_guard"][0],images["history"][0],"审计前四项","五项修正"),
                          panel(t,images[final][0],truth_image,"五项修正与地面复核","模拟器参考 · 仅评估")))
    return np.vstack((panel(t,images["A"][0],images["patch_guard"][0],"原基线","审计前四项"),
                      panel(t,images["history"][0],truth_image,"五项修正","模拟器参考 · 仅评估")))


totals = {a: np.zeros((len(source_names),len(source_cols))) for a in names if not a.endswith("history")}
marks, path_rows, sidewalk, history = [], [], [], []
prior, track = None, {}
video = Video(OUT/"comparison.mp4",1664,1048)
saved = ("contact","contact_history") if extra else (*names,"truth")
for name in saved:
    (OUT/name).mkdir()
for t in range(N):
    lab,obj,edge,fix = audit(t,"tag","obj","edge","common")
    cats[t],objs[t] = lab.ravel(),obj.ravel()
    motion = np.isin(obj,[q for q in REF["source_actors"][1:] if q is not None]) & np.isin(lab,[14,15])
    gt = dist(PRIOR,t)
    distances = old_ranges(t)
    for a in arms:
        d = np.load(pin(src/a/f"{t:03d}.npy",trace[a][t]["distance"]),mmap_mode="r")
        assert sha(d) == trace[a][t]["raw"] == trace["project_"+a][t]["raw"]
        assert np.array_equal(d>0,distances["mixlocal"]>0)
        distances[a] = d
    for a,d in distances.items():
        totals[a] += source_stats(*[x.ravel() for x in (gt,d,distances[parent[a]],lab,obj,edge,fix,motion)],TURN)
    for cat in (1,2):
        use = (lab==cat) & (gt>.25) & (gt<=120) & (distances["mixlocal"]>0)
        true = gt[use].astype("d")
        errors = {a:abs(d[use]/true-1.) for a,d in distances.items() if a!="A"}
        for a,err in errors.items():
            base = errors["mixlocal"]
            sidewalk.append(dict(t=t,arm=a,tag=cat,n=len(true),bad10=int((err>=.10).sum()),
                fixed10=int(((err<.10)&(base>=.10)).sum()),broken10=int(((err>=.10)&(base<.10)).sum())))
    current = truth(t)
    gt_rgb,z0,who,tag,ego = current
    valid = (z0>.25)&(z0<=120)&~ego
    expected = lookup[tag,who]
    cls = idx[tag]
    sub = np.full_like(cls,-1)
    roi = np.full_like(cls,-1)
    if TURN:
        sub[(who==49834)&(tag==23)] = 13
        sub[(who==49836)&(tag==23)] = 14
    if prior is not None:
        i,j = temporal(t,grid,VIEW[:3,3],poses,VIEW[:3,:3]@K.T,prior,current)
    images = products(t)
    results = {}
    for a,(im,z,k,h) in images.items():
        assert -1<=k.min() and k.max()<4*PIX and h.min()>=0 and h.max()<=min(t,50)
        has = k>=0
        dt = t-h.astype("i")
        src_tag = cats[dt,k]
        good = valid & has & (z>0) & (src_tag==tag) & (abs(z-z0)<=np.maximum(.20,.02*z0))
        same = good & (expected==objs[dt,k])
        error = cv.absdiff(im,gt_rgb).sum(-1,dtype=np.int32)
        strict = same & (error<=45)
        hist = valid & has & (h>0)
        leak = hist & np.isin(src_tag,[14,15]) & ~np.isin(tag,[14,15])
        results[a] = (has,good,strict,same,hist,leak,error)
        if t:
            old_has, old_good, old_color = track[a]
            both = old_has.flat[i] & has.flat[j]
            history.append(dict(t=t,arm=a,pairs=len(i),flip=int((old_good.flat[i]!=good.flat[j]).sum()),
                cover_flip=int((old_has.flat[i]!=has.flat[j]).sum()),n=len(i[both]),
                color=int(cv.absdiff(old_color.reshape(-1,3)[i[both]],im.reshape(-1,3)[j[both]]).sum())))
        track[a] = has,good,im
    for a,metrics in results.items():
        base = results[parent[a]]
        changed = cv.absdiff(images[a][0],images[parent[a]][0]).sum(-1,dtype=np.int32)
        counts = tally(*[x.ravel() for x in (cls,sub,roi,valid,*metrics,*base[:3],base[-1],
                          *results["A"][1:3],*results["patch_guard"][1:3],changed)])
        for g,values in zip(group_names[:15],counts):
            q = dict(zip(fields,values))
            assert q["correct"]+q["holes"]+q["wrong"]==q["n"]
            if a in control and g=="environment":
                prev = expected_rows[t, "base" if a=="mixlocal" else a,g]
                assert all(q[m]==int(prev[m]) for m in ("n","correct","strict","same","holes","history","leak")), (t,a,g,q,prev)
            marks.append(dict(t=t,arm=a,group=g,**q))
    for a,im in [(n,x[0]) for n,x in images.items()] + [("truth",gt_rgb)]:
        if a not in saved:
            continue
        path = OUT/a/f"{t:03d}.png"
        assert cv.imwrite(str(path),im,[cv.IMWRITE_PNG_COMPRESSION,1])
        path_rows.append(dict(t=t,arm=a,sha=digest(path)))
    video.write(video_frame(images,gt_rgb,t))
    prior = current
movie = video.finish()
for a in control:
    for g in group_names[:15]:
        rows = [m for m in marks if m["arm"]==a and m["group"]==g]
        if not sum(m["n"] for m in rows):
            continue
        prev = expected_groups["base" if a=="mixlocal" else a,g]
        for field in ("n","correct","strict","same","holes","history","leak"):
            assert sum(m[field] for m in rows)==int(prev[field]),(a,g,field)
sources = []
for a,values in totals.items():
    for g,row0 in zip(source_names,values):
        q = {k:float(v) if k=="abs_sum" else int(v) for k,v in zip(source_cols,row0)}
        if a in ("mixlocal","patch_guard"):
            orig = expected_src["base" if a=="mixlocal" else "patch",g]
            assert all(abs(q[k]-float(orig[k]))<1e-4 for k in ("n","covered","abs_sum","over20","over50"))
        sources.append(dict(arm=a,group=g,**q))
for file, rows in (("frames.csv",marks),("temporal.csv",history),("source.csv",sources),
                   ("ground.csv",sidewalk),("images.csv",path_rows)):
    csv_out(file,rows)
save(OUT/"inputs.json",FILES)
save(OUT/"freeze.json",dict(route=ROUTE,reference=receipt["run"],status="PASS",parent=parent,
     files={p.name:digest(p) for p in OUT.iterdir() if p.is_file()},video=movie))
print("PASS",ROUTE,movie)
