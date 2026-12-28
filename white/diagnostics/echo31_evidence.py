"""Verify local receipts, then reduce them to Git-sized, path-independent evidence."""
import json
from pathlib import Path
import sys

from diagnostics.trail30_evidence import digest, selected


def reduced(table):
    return {k:[v[0],*[round(x,6) for x in v[1:]]] for k,v in table.items()}


def pool(rows,field,key):
    values = [r[field][key] for r in rows if key in r[field] and r[field][key][0]]
    count = sum(v[0] for v in values)
    return [count,len(values),sum(v[1]>v[2] for v in values),
            *[round(sum(v[i] for v in values)/count,6) for i in (1,2)]]


def export(out):
    receipts,clips = {},{}
    bundle = dict(base="f8e79ad67a3d572c52f5b099bade91a986e90ca8",receipts=receipts,clips=clips)
    paths = set(Path("white/diagnostics").glob("echo31*.py"))
    paths.update(map(Path,("white/tests/test_echo31.py","white/diagnostics/trail30_evidence.py",
                           "white/diagnostics/trail30_score.py","white/diagnostics/detail27.py",
                           "white/rebuild/source_views.py","white/capture.py")))
    def get(job,name):
        p = Path("runs")/("echo31"+job)/(name+".json")
        receipts[str(p)] = selected(p)
        return json.loads(p.read_text())

    final = get("final","audit")
    bundle.update({key:final[key] for key in ("config","seed","torch","weights","entry","peak_mib")})
    bundle["limits_sha"] = digest(Path("work/configs/resource_limits.json"))
    def add_clip(r):
        assert all(r[k]==final[k] for k in ("weights","config","seed","torch"))
        for p,sha in r["source"].items():
            path = Path(p).resolve().relative_to(Path.cwd())
            assert digest(path)==sha
            paths.add(path)
        s = r["spec"]
        assert digest(Path(s["dst"])/"inputs.json")==s["input_sha"]
        assert digest(Path(r["views"])/"sources.json")==r["sources"]
        ns = [t[1] for t in s["times"]]
        assert len(ns)==100 and ns==[f["ns"] for f in r["frames"]]
        assert s["name"] not in clips
        item = {k:s[k] for k in ("map","kind","group","split","input_sha","labels")}
        item.update(sources=r["sources"],ns=ns)
        clips[s["name"]] = item
        return item
    fixed = add_clip(final)
    scores = get("scores","scores")
    assert scores["versions"]==["contact","volume"]
    assert scores["source"]==digest(Path("white/diagnostics/echo31_score.py"))
    for root,sha in scores["audits"].items():
        assert digest(Path(root)/"audit.json")==sha
    for name in "LRBV":
        tr = get(name,"trace")
        assert tr["keys"]==scores["branches"] and tr["source"]==digest(Path("white/diagnostics/echo31_trace.py"))
        assert tr["baseline"]==scores["audits"]["runs/trail30g"]
        assert scores["traces"]["runs/echo31"+name]==digest(Path("runs/echo31"+name+"/trace.json"))
    fixed.update(versions=scores["versions"],audits=scores["audits"],branches=scores["branches"])
    for field in ("score","time","screen","used","edge"):
        fixed[field] = reduced(scores["summary"][field])
    fixed["probe"] = reduced({k:v for k,v in scores["summary"]["probe"].items()
                             if k.endswith(("_crown","_rock","_trail","_wall","_rail","_leadReveal"))})
    fixed["events"] = {f"{a}-{b-1}":{k:pool(scores["rows"][a:b],"score",k) for k in ("wall","rock")}
                       for a,b in ((0,20),(20,100),(82,90),(85,86))}
    bundle["verify"] = get("verify","verify")["results"]
    bundle["rays"] = get("rays","rays")["rays"]
    review = get("review","review")
    assert review["versions"]==[fixed["audits"][r] for r in ("runs/trail30g","runs/echo31final")]
    bundle["red_delta"] = review["red_delta"]
    bundle["videos"] = {k:v["sha256"] for k,v in review["videos"].items()}
    for name,sha in bundle["videos"].items():
        assert digest(Path("runs/echo31review")/(name+".mp4"))==sha
    examples = get("examples2","examples")
    assert examples["source"]==digest(Path("white/diagnostics/echo31_examples.py"))
    for name in ("versions","regression"):
        sha = digest(Path("runs/echo31examples2")/(name+".mp4"))
        assert examples[name]["sha"]==sha
        bundle["videos"][name] = sha
    tint = examples["versions"]["tint"]
    assert len(tint)==100
    bundle["tint"] = dict(keys=["raw","base","contact","volume"],frame85=tint[85],
                          average=[sum(c)/len(c) for c in zip(*tint)],
                          better=sum(r[-1]<r[-2] for r in tint))
    for job in ("a","b","c","d","e","f"):
        early = get(job,"audit")
        if job=="e":
            assert all(x["png"]["allviews"]==y["png"]["volume"]
                       for x,y in zip(early["frames"],final["frames"],strict=True))
    for letter in ("A","B","C","D","E","Hist"):
        get("score"+letter,"scores")

    development = []
    for part in (1,2,3):
        batch = get("devScore"+str(part),"scores")
        assert batch["source"]==digest(Path("white/diagnostics/echo31_dev_score.py"))
        for clip in batch["clips"]:
            job = "dev_"+clip["name"]
            r = get(job,"audit")
            assert clip["audit"]==digest(Path("runs/echo31"+job+"/audit.json"))
            assert clip["source"]==final["source"]["white/volume_visibility.py"]
            assert r["spec"]["split"]=="dev" and r["spec"]["name"]==clip["name"]
            item = add_clip(r)
            for field in ("score","time"):
                item[field] = reduced(clip["summary"][field])
            development.extend(clip["rows"])
    support = get("coverage","coverage")
    assert set(clips)==set(support["clips"]) and len(development)==1000
    bundle["training"] = support
    bundle["dev_fields"] = ["pixels","frames","improved","contact","volume"]
    bundle["dev"] = {field:{k:pool(development,field,k) for k in ("all","near","others","road","wall","rail","paint","ego")}
                     for field in ("score","time")}
    for job in ("bad","main"):
        get(job,"support")
    loss = get("loss","loss")
    bundle["lost"] = {r["clip"]:reduced(r["summary"]) for r in loss["clips"]}
    def tests(job,suffix):
        p = Path("runs/echo31"+job+"/stdout.log")
        receipts[str(p)] = selected(p)
        return {(line.split()[0],line.split()[1].split(".")[0]) for line in p.read_text().splitlines()
                if line.startswith("test_") and suffix in line}
    skipped = tests("tests"," ... skipped ")
    assert len(skipped)==22 and skipped<=tests("testsGL"," ... ok")
    bundle["source"] = {str(p):digest(p) for p in sorted(paths)}
    with out.open("x") as f:
        json.dump(bundle,f,ensure_ascii=False,indent=1,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    export(Path(sys.argv[1]))
