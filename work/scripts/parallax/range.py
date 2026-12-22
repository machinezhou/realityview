"""Apply the frozen raw-ray decisions without smoothing or neighbouring votes."""
from shared import *
s=Session("range.py")
base=approved(s)
m=s.prior("measure")
for t in range(N):
    d=distance("original/distance",base,t).copy()
    with np.load(checked(file_at(SRC/"measure",t),m[t]["sha"])) as f:
        keys=f["key"]
        label=f["labels"]
        match=f["observations"]
        which=label.ravel()[keys]==5
        k=keys[which]
        assert len(k)==m[t]["flags"][4]
        assert sha(d)==m[t]["raw"]
        proposal=match[which,0,0]
        assert (abs(proposal-d.ravel()[k])>=2.499*match[which,0,1]).all()
        assert (d.ravel()[k]>0).all()
        d.ravel()[k]=proposal
    s.write(t,d,edited=len(k))
s.finish()
