"""Validate the selected experiment chain. Export scalar evidence without predictions."""
from pathlib import Path
import sys

import numpy as np

from collect24 import digest,read,write
from diagnostics.trail30 import CLIP
from diagnostics.trail30_evidence import selected


def totals(rows,field,key):
    values = [r[field][key] for r in rows if key in r[field] and r[field][key][0]]
    if not values:
        return {}
    x = np.asarray(values)
    n = int(x[:,0].sum())
    earlier = x[:,2]
    final = x[:,-1]
    return dict(n=n,valid=len(x),better=int((final<earlier).sum()),worse=int((final>earlier).sum()),
                means=(x[:,1:].sum(0)/n).round(6).tolist())


def outcomes(rows,fields,keys):
    return {f:{k:v for k in keys if (v:=totals(rows,f,k))} for f in fields}


def decisions(root,audit):
    counts = np.zeros(5,dtype="i8")
    samples = []
    for t,row in enumerate(audit["frames"]):
        path = root/f"sensor{t:03}.npz"
        assert digest(path)==row["sensor"]
        with np.load(path) as d:
            count,blocked = d["count"],d["blocked"]
            counts += [len(blocked),*(int((count==i).sum()) for i in range(3)),int(blocked.sum())]
            if audit["spec"]["name"]==CLIP and t==85:
                for tap in ((3,301,316),(3,299,310),(2,312,558)):
                    index, = np.where((d["cyx"].T==tap).all(1))[0]
                    samples.append([*tap,int(count[index]),*[float(d[k][index]) for k in ("score","patch")],
                                    bool(blocked[index])])
    return dict(risk_count0_count1_count2_blocked=counts.tolist(),samples=samples)


def export(out,mode="choice"):
    assert mode in ("choice","strict")
    choice = mode=="choice"
    receipts = {}
    def item(name,key="audit"):
        path = Path("runs")/("corr32"+name)/(key+".json")
        receipts[str(path)] = selected(path)
        return read(path)
    fixed = None
    dev = []
    compact = {}
    for i in range(4):
        collection = item(("ev" if choice else "compare")+str(i),"scores")
        assert collection["source"]==digest(Path("white/diagnostics/corr32_score.py"))
        for clip in collection["clips"]:
            assert len(clip["rows"])==100
            assert all(digest(Path(p)/"audit.json")==sha for p,sha in zip(clip["paths"],clip["audits"],strict=True))
            name = clip["name"]
            suffix = "" if name==CLIP else "_"+name
            a,b = [item(k+suffix) for k in ("safe","pick" if choice else "late")]
            assert b["base"]==clip["audits"][2]==digest(Path(clip["paths"][2])/"audit.json")
            assert all(a[k]==b[k] for k in ("spec","weights","sources","config","seed","torch"))
            assert all(digest(Path(p))==sha for p,sha in b["source"].items())
            spec = b["spec"]
            fields = {k:spec[k] for k in ("map","group","kind","split","input_sha","labels")}
            fields.update(sources=b["sources"],ns=[s for f,s in spec["times"]][::99],audits=list(dict.fromkeys(clip["audits"])),
                          peak_mib=round(b["peak_mib"],1),decisions=decisions(Path(clip["paths"][-1]),b))
            if name==CLIP:
                fixed = clip
                keys = set(clip["summary"]["score"])
                fields.update(outcomes(clip["rows"],["score","time","screen","colour"],sorted(keys)))
                fields["edge"] = clip["summary"]["edge"]
                fields["probe"] = {k:round(v[1],6) for k,v in clip["summary"]["probe"].items()}
                fields["opening"] = totals(clip["rows"][:20],"score","wall")
                fields["later"] = totals(clip["rows"][20:],"score","wall")
                fields["shot85"] = totals(clip["rows"][85:86],"colour","pole")
                fields["event"] = totals(clip["rows"][82:90],"score","rock")
                profile = {k:b[k] for k in ("config","seed","torch","weights","entry")}
                profile["times"] = spec["times"]
                profile["source"] = {str(Path(p).resolve().relative_to(Path.cwd())):v for p,v in b["source"].items()}
            else:
                assert spec["split"]=="dev"
                dev.append(clip)
                fields.update(outcomes(clip["rows"],["score","time"],["all","near","others","building","road"]))
            compact[name] = fields
    assert fixed and len(dev)==10 and len(compact)==11
    assert all(c["versions"]==fixed["versions"] for c in dev)
    pooled = outcomes([r for c in dev for r in c["rows"]],["score","time"],
                      ["all","near","others","building","wall","rail","paint","road","ego"])
    for field,entries in pooled.items():
        for k,values in entries.items():
            means = np.array([c["summary"][field][k][1:] for c in dev if k in c["summary"][field]])
            values.update(clips=len(means),vs_volume=int((means[:,-1]<means[:,1]).sum()),
                          vs_contact=int((means[:,-1]<means[:,0]).sum()),macro=means.mean(0).round(6).tolist())
    studies = {}
    for key in ("ab","control","d","e","rim","hard","prefer","spread","head"):
        score = item(key+"Score","scores")
        results = []
        for c in score["clips"]:
            assert all(digest(Path(p)/"audit.json")==sha for p,sha in zip(c["paths"],c["audits"],strict=True))
            data = c["summary"]
            part = dict(name=c["name"],order=c["versions"])
            for field in ("score","time"):
                part[field] = {k:np.round(v[1:],5).tolist() for k,v in data[field].items()
                               if k in ("wall","crown","rock","building","near","others","sideReveal","leadReveal")}
            if key=="spread":
                part["probe"] = {k:round(v[1],6) for k,v in data["probe"].items()
                                 if k.endswith(("_trail","_leadReveal","_sideReveal"))}
            results.append(part)
        studies[key] = results
    auxiliary = item("auxScore","aux")
    rays = item("fixedLockScore" if choice else "lockScore","result")
    region = item("area" if choice else "regions","regions")
    check = item("pickVerify" if choice else "lateVerify","verify")
    assert check["audit"]==fixed["audits"][-1]
    for src,expected in (("aux",auxiliary["base"]),("fixedLock" if choice else "lock",rays["probe"])):
        item(src)
        assert digest(Path("runs")/("corr32"+src)/"audit.json")==expected
    dependency = {}
    for row in item("depScore","result")["clips"]:
        speeds = [v for r in row["rows"] for v in r["speeds"] if v is not None]
        dependency[row["name"]] = dict(counts=row["counts"],measured=len(speeds),min=min(speeds),max=max(speeds))
    recovery = {k:{c["name"]:c["summary"] for c in item(k,"support")["clips"]}
                for k in (["support","verifiedSupport","pickSupport"] if choice else ["support","verifiedSupport"])}
    for key in ("sensorMain","sensorTown","s1","s2"):
        item(key,"sensor")
    if choice:
        for sensor in ("p1","p2"):
            item(sensor,"sensor")
        control = item("strict","evidence")
        studies["strict"] = dict(dev=control["dev"],main=control["clips"][CLIP]["score"],
                                 shots=control["locked"],town=control["clips"]["e27dev01b0a1"]["score"])
    videos = {}
    for key in (("video","windows") if choice else ("review","townReview")):
        r = item(key,"review")
        assert r["versions"]["boundary"]==compact[r["clip"]]["audits"][-1]
        for name,rec in r["videos"].items():
            path = Path("runs")/("corr32"+key)/(name+".mp4")
            assert digest(path)==rec["sha256"] and len(rec["pts_s"])==100
            videos[str(path)] = {k:v for k,v in rec.items() if k!="pts_s"}
        if r["red_delta"]:
            profile["red_delta"] = r["red_delta"]
    if choice:
        classes = item("classesFull","classes")
        assert classes["final"]==fixed["audits"][-1]
        file = Path("runs/corr32classesFull/classes.mp4")
        assert classes["video"]["sha256"]==digest(file)
        videos[str(file)] = {k:v for k,v in classes["video"].items() if k!="pts_s"}
        remaining = item("remaining","result")
        assert remaining["base"]==rays["probe"]
        studies["centres"] = remaining["totals"]
        pulse = item("pulse")
        decay = item("passage","result")
        assert pulse["base"]==fixed["audits"][-1]
        assert decay["pulse"]==digest(Path("runs/corr32pulse/audit.json"))
        for i,k in ((2,"leadReveal"),(3,"sideReveal")):
            exposure = decay["exposed"][f"{i}-1"]
            ref = fixed["summary"]["score"][k]
            assert exposure[1]==ref[0] and np.allclose(exposure[2:5],[ref[2],*ref[-2:]],atol=1.e-4)
        studies["decay"] = {k:decay[k] for k in ("versions","exposed","after","road")}
    for n in (("testFinal","testFinalGL") if choice else ("tests2","tests2GL")):
        p = Path("runs")/("corr32"+n)/"stdout.log"
        receipts[str(p)] = selected(p)
    coverage = item("coverage","coverage")
    scripts = [*Path("white/diagnostics").glob("corr32*.py"),Path("white/tests/test_corr32.py"),
               Path("work/configs/resource_limits.json"),Path("white/diagnostics/echo31_coverage.py")]
    profile["source"].update({str(p):digest(p) for p in sorted(scripts)})
    assert all(r["source"]==digest(Path("white/diagnostics")/("corr32_"+key+".py"))
               for key,r in [("regions",region),("aux",auxiliary),("lock",rays)])
    if choice:
        assert check["source"]==digest(Path("white/diagnostics/corr32_verify.py"))
    for name in ("depF","dep1","dep2","head","headPark","headPark2","spread3"):
        item(name)
    for name in ("spread","spread2","dep0"):
        p = Path("runs")/("corr32"+name)
        result = read(p/"execution.json")
        assert result["exit_code"]!=0
        studies[name+"Failure"] = dict(exit_code=result["exit_code"],log=digest(p/"stdout.log"))
    studies["spreadResults"] = studies.pop("spread")
    write(out/"evidence.json",dict(base="a1f84d2",receipts=receipts,profile=profile,versions=fixed["versions"],
          clips=compact,dev=pooled,checks=check["results"],auxiliary=auxiliary["summary"],dependency=dependency,
          locked=rays["summary"],regions=region["summary"],region_order=region["versions"],
          wall_stats=[np.sum([r["stats"] for r in rows],0).tolist() for rows in (region["rows"][:20],region["rows"][20:])],
          recovery=recovery,coverage=coverage["clips"][CLIP],studies=studies,videos=videos))


if __name__=="__main__":
    export(Path(sys.argv[1]),*sys.argv[2:])
