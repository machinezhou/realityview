"""Post-seal evaluator for motion, empty observations and causal input changes."""
from pathlib import Path
import sys

import cv2
import numpy as np

from collect24 import digest, guard, read, write
from diagnostics.detail27 import detail
from diagnostics.trail30 import CLIP, archive
from rebuild.codec import decode_rgb


def backproject(y,x,z,transform):
    f = 640/np.tan(np.deg2rad(55))
    pts = np.column_stack([z,(x+.5-640)*z/f,(360-y-.5)*z/f])
    d,u,v = (pts@transform[:3,:3].T+transform[:3,3]).T
    return np.column_stack([640+u*f/d-.5,360-v*f/d-.5])


def check_rt4(cur,old,cam,z,k,m,valid,previous):
    now,last = [np.array(a["poses"]) for a in (cur,old)]
    y,x = np.mgrid[4:720:8,4:1280:8].reshape(2,-1)
    keep = valid[y,x]
    x,y = x[keep],y[keep]
    ids = k[y,x]
    prev_view = np.linalg.inv(last[0]@cam)
    transform = prev_view@now[0]@cam
    coords = backproject(y,x,z[y,x],transform)
    assert old["ids"]==cur["ids"]
    for actor in range(len(now)):
        take = ids==actor+1
        mat = prev_view@last[actor]@np.linalg.inv(now[actor])@now[0]@cam
        coords[take] = backproject(y[take],x[take],z[y[take],x[take]],mat)
    residual = np.linalg.norm(coords-np.column_stack([x,y])-m[y,x],axis=1)
    u,v = np.rint(np.column_stack([x,y])+m[y,x]).astype(int).T
    prior = previous[v.clip(0,719),u.clip(0,1279)]
    return {key:[int(t.sum()),int(np.sum((prior!=ids)&t)),float(residual[t].max(initial=0)),
                 int(np.sum((residual>.05)&t))] for key,t in
            (("all",ids>=0),("front",ids==2),("side",ids==3),("road",ids==0))}


def expanded(a):
    return a.repeat(8,0).repeat(8,1)


def regions(ids,sem,k,c,geom,recent):
    x = np.arange(1280)
    road = ((sem==1)|(sem==24))&(c==1)
    wall = (sem==4)&(x>=1050)
    rail = (sem==28)&(x<640)&(k!=2)
    areas = dict(all=np.ones_like(road),road=sem==1,paint=sem==24,wall=wall,rail=rail,
                 nearwall=(sem==4)&(x>=900)&(x<1050),trees=sem==9,ego=ids==1)
    for idx,name in ((2,"blue"),(3,"right")):
        car = ids==idx
        near = cv2.dilate(car.astype("u1"),np.ones((49,49),"u1"))>0
        risk = expanded(geom[f"b{idx}_8"])
        areas[name] = car
        areas[name+"Band"] = near&(ids==0)
        areas[name+"Road"] = risk&road
        areas[name+"Back"] = risk&(rail if idx==2 else wall)
        if recent:
            areas[name+"Wake"] = (ids==0)&np.logical_or.reduce([a==idx for a in recent])
    return areas


def stats(a,mask):
    return [int(mask.sum()),*[float(v[mask].sum(dtype="f8")) for v in a]]


def summarize(rows,field):
    totals = {}
    for row in rows:
        for key,line in row[field].items():
            totals[key] = totals.get(key,0)+np.array(line)
    return {k:[int(v[0]),*(v[1:]/max(1,v[0])).tolist()] for k,v in totals.items()}


def load_frame(folder,key,t,receipt):
    path = folder/key/f"{t:03}.png"
    if digest(path)!=receipt["frames"][t]["png"][key]:
        raise ValueError(path)
    return cv2.imread(str(path))[:,:,::-1]


def evaluate(out,root,*extras):
    guard(1_000_000_000)
    cv2.setNumThreads(2)
    receipt = read(root/"audit.json")
    spec = receipt["spec"]
    src,dst = Path(spec["src"]),Path(spec["dst"])
    main = spec["name"]==CLIP
    assert spec["labels"]==digest(dst/"supervision.json")
    labels = read(dst/"supervision.json")
    cam = np.array(read(src/"rig.json")["sensors"]["target"][0])
    versions = [(extra,read(extra/"audit.json")) for extra in extras]
    for extra,other in versions:
        assert all(other[key]==receipt[key] for key in ("sources","weights","spec"))
    recent,rows = [],[]
    yy,xx = np.indices((720,1280),dtype="f4")
    for t in range(100):
        path = root/f"{t:03}.npz"
        assert digest(path)==receipt["frames"][t]["geom"]
        with np.load(path) as p:
            g = {k:p[k] for k in p.files}
        z,c,k,m,valid = [g[key] for key in ("z","c","k","m","valid")]
        m = m.transpose(1,2,0).astype("f4")
        shots = {key:load_frame(root,key,t,receipt) for key in receipt["frames"][t]["png"]}
        if main:
            shots["raw"] = archive(t,0)
        for extra,other in versions:
            shots.update({key:load_frame(extra,key,t,other) for key in other["frames"][t]["png"]})
        keys = [key for key in shots if not key.startswith("car")]
        probes = [key for key in shots if key.startswith("car")]
        raw = read(src/f"{t:03}.json")
        assert [raw["frame"],raw["ns"]]==spec["times"][t]
        assert all(abs(v-raw["ns"])<1000 for v in raw["exposure_ns"])
        gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])
        mask = dst/f"{t:03}.npz"
        assert digest(mask)==labels[t]["mask"]
        with np.load(mask) as p:
            ids,sem = p["target"],p["semantic"]
        areas = regions(ids,sem,k,c,g,recent)
        missing = z[4::8,4::8]<=0
        no_geometry = expanded(missing)&(ids==0)
        areas["empty"] = no_geometry
        for i in (2,3):
            areas[f"leak{i}"] = expanded(g[f"hit{i}_8"]>.1)&no_geometry
        if main:
            areas["shot"] = (xx>=455)&(xx<550)&(yy>=175)&(yy<225)
            areas["far"] = (xx>=210)&(xx<830)&(yy>=70)&(yy<237)
            areas["trail"] = (xx>=920)&(xx<1060)&(yy>=410)&(yy<504)&(sem==1)
        rt4 = {}
        if t:
            rt4 = check_rt4(raw,old,cam,z,k,m,valid,prev_k)
            # Evaluate newly revealed static road with the *unmasked* world transform.
            # RT4 itself is cleared there, so cannot be used to select these points.
            y,x = np.where((c==1)&((sem==1)|(sem==24))&(ids==0)&(xx>150)&(xx<1100))
            mat = np.linalg.inv(old["poses"][0]@cam)@raw["poses"][0]@cam
            u,v = np.rint(backproject(y,x,z[y,x],mat)).astype(int).T
            inside = (u>=0)&(v>=0)&(u<1280)&(v<720)
            prev = recent[-1][v.clip(0,719),u.clip(0,1279)]
            for i,name in ((2,"blueReveal"),(3,"rightReveal")):
                area = np.zeros_like(valid)
                area[y,x] = inside&(prev==i)
                areas[name] = area
        recent = (recent+[ids])[-4:]
        err = {key:shots[key].astype("f4")-gt for key in keys}
        errors = [np.abs(a).mean(2) for a in err.values()]
        def delta(key):
            ref = next((name for name in keys if key.startswith("car") and key[4:]==name),"base")
            return np.abs(shots[key].astype("i2")-shots[ref]).mean(2,dtype="f4")
        delta_maps = [delta(key) for key in keys+probes]
        motion = []
        if t:
            for key in keys:
                warped = cv2.remap(previous[key],xx+m[:,:,0],yy+m[:,:,1],cv2.INTER_LINEAR)
                motion.append(np.abs(err[key]-warped).mean(2))
        # Interior detail uses the same images as the MAEs.
        edges = {str(i):detail([gt,*[shots[key] for key in keys]],(k==i)&(ids==i)) for i in (1,2,3)}
        score,change,timing,coverage,probe = {},{},{},{},{}
        exposure,screen = {},{}
        for key,area in areas.items():
            if not area.any():
                continue
            score[key] = stats(errors,area)
            sel = area[4::8,4::8]
            exposure[key] = stats([missing,g["hit2_8"]*missing,g["hit3_8"]*missing,
                                   (g["hit2_8"]>.1)&missing,(g["hit3_8"]>.1)&missing],sel)
            if t and key in last_areas and key in {"far","shot","trail","wall","rail","blueBand","rightBand","empty"}:
                same = area&last_areas[key]
                screen[key] = [int(same.sum()),*[float(np.abs(err[a][same]-previous[a][same]).sum(dtype="f8")/3)
                                                 for a in keys]]
            change[key] = stats(delta_maps[:len(keys)],area)
            if t:
                timing[key] = stats(motion,area&valid)
            if probes and key not in ("all","trees","road"):
                probe[key] = stats(delta_maps[len(keys):],area)
            for step in (8,4):
                sub = slice(step//2,None,step)
                cg = area[sub,sub]&(z[sub,sub]>0)
                if not cg.any():
                    continue
                mass = g[f"m{step}"]
                values = [g[f"seen{step}"],g[f"blocked{step}"],mass,mass==0,
                          g[f"seen{step}"]&(mass==0),g[f"conflict{step}"],g[f"cross{step}"],
                          g[f"hit2_{step}"],g[f"hit3_{step}"]]
                if step==8:
                    values += [valid[sub,sub],g["mixed"]>.001,g["mixed"],g["keep"]]
                else:
                    values += [g["gate"]]
                coverage[f"{key}{step}"] = stats(values,cg)
        rows.append(dict(t=t,score=score,change=change,timing=timing,coverage=coverage,probe=probe,
                         edges=edges,rt4=rt4,exposure=exposure,screen=screen))
        last_areas = areas
        previous,old,prev_k = err,raw,k
    summary = {field:summarize(rows,field) for field in ("score","timing","change","coverage","probe","exposure","screen")}
    summary["edges"] = {key:np.sum([row["edges"][key] for row in rows],0).tolist() for key in edges}
    summary["rt4"] = {}
    for name in rt4:
        a = np.array([r["rt4"][name] for r in rows[1:]])
        summary["rt4"][name] = [int(a[:,0].sum()),int(a[:,1].sum()),a[:,2].max(),int(a[:,3].sum())]
    for field in ("score","probe"):
        print(field,keys if field=="score" else probes)
        for key,a in summary[field].items():
            print(key,a[0],np.round(a[1:],3))
    write(out/"scores.json",dict(root=digest(root/"audit.json"),extra={str(p):digest(p/"audit.json") for p in extras},
          source=digest(Path(__file__)),keys=keys,probes=probes,summary=summary,rows=rows))


if __name__=="__main__":
    evaluate(*map(Path,sys.argv[1:]))
