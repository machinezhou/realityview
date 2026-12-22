"""Score the supplementary newer-observation shadow controls after sealing."""
from frozen import *
import csv
here=Path(__file__).parent
for f in ["current.py","current.sh"]:
    pin(here/f)
s=RUN/"input"
rec=meta(pin(s/"fresh/freeze.json"))
result=meta(pin(s/"original/result.json",rec["inputs"]["original/result.json"]))
sealed={}
for name in ("history","both","project_range"):
    blob=meta(pin(s/name/"freeze.json"))
    if name=="project_range":
        assert digest(s/name/"freeze.json")==rec["inputs"]["project_range/freeze.json"]
    else:
        assert blob["inputs"]["fresh/freeze.json"]==digest(s/"fresh/freeze.json")
    sealed[name]=blob["frames"]
tags=np.empty((N,4*PIX),"B")
rows=[]
for t in range(N):
    tags[t]=audit(t,"tag")[0].ravel()
    _,actual,_,tag,ego=truth(t)
    valid=(actual>.25)&(actual<=120)&~ego
    with np.load(pin(file_at(s/"fresh",t),rec["frames"][t]["sha"])) as q:
        for name in ("history","both"):
            path=pin(file_at(s/"original/frames",t),result["frames"][t]) if name=="history" else pin(file_at(s/"project_range",t),sealed["project_range"][t]["sha"])
            with np.load(path) as f:
                age=f["age"].ravel().astype("i")
                z=f["depth"].T.copy().view("f").ravel() if name=="history" else f["depth"].ravel()
                k=f["owner"].T.copy().view("i").ravel() if name=="history" else f["owner"].ravel()
            with np.load(pin(file_at(s/name,t),sealed[name][t]["sha"])) as f:
                drop=f["removed"]
                winners=f["f"]
            pos=q[name]
            status=q[name+"_status"]
            for title,which in (("all",status>=0),("no_new_measurement",status==0),("evidence",status>0),
                                ("one_or_more_clear",np.isin(status,[2,3])),("independent_clear",status==3),("support",status==4)):
                p=pos[which]
                p=p[valid.flat[p]]
                before=(tag.flat[p]==tags[t-age[p],k[p]])&(abs(z[p]-actual.flat[p])<=np.maximum(.2,.02*actual.flat[p]))
                rows.append(dict(t=t,arm=name,group=title,n=len(p),pass_before=before.sum(),
                    dropped=np.isin(p,drop).sum(),replaced=np.isin(p,winners).sum()))
with (OUT/"current.csv").open("x") as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
finish(results={"current.csv":digest(OUT/"current.csv")})
