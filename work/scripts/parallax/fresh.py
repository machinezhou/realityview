"""Supplementary shadow test. Can observations strictly newer than an old
sample independently contradict its current placement? No change to outputs."""
from shared import *
from environment import grid_for
from yaw import relative
from numba import njit
from night_policy import sample

@njit(cache=True)
def independent(a,b,c,d,e,f):
    return a!=d and a!=e and a!=f and b!=d and b!=e and b!=f and c!=d and c!=e and c!=f


@njit(cache=True)
def relation(r,x,y,u,v):
    # A nearer occluder does not disprove the old point behind it.
    if min(x-4*u,y-4*v)>r:
        return 1
    if abs(x-r)<1.5*u and abs(y-r)<1.5*v:
        return -1
    return 0


@njit(cache=True)
def review(t,positions,ages,z,grid,eye,cams,lookup,measurements):
    result=np.zeros(len(positions),np.uint8)
    for i in range(len(positions)):
        p=positions[i]
        age=ages[p]
        x=eye+grid[p]*z[p]
        any_valid=clear=two=match=False
        for lens in range(4):
            cam=cams[0,lens]
            k,r=sample(cam,x[0],x[1],x[2],False)
            if k<0 or not .25<r<=120:
                continue
            idx=lookup[t,k+lens*PIX]
            if idx==0:
                continue
            a,b,u,v,h,j=measurements[idx]
            if max(h,j)>=age:
                continue
            any_valid=True
            status=relation(r,a,b,u,v)
            if status<0:
                match=True
            if status<=0:
                continue
            clear=True
            for earlier in range(1,age):
                for other in range(4):
                    test=cams[earlier,other]
                    key,ran=sample(test,x[0],x[1],x[2],False)
                    if key<0 or not .25<ran<=120:
                        continue
                    pick=lookup[t-earlier,key+other*PIX]
                    if pick==0:
                        continue
                    g,l,w,s,q,d=measurements[pick]
                    if max(q,d)+earlier>=age or not independent(0,h,j,earlier,earlier+q,earlier+d):
                        continue
                    if np.sum((test[:3,3]-cam[:3,3])**2)<.5**2:
                        continue
                    if relation(ran,g,l,w,s)>0:
                        two=True
        if match:
            result[i]=4
        elif two:
            result[i]=3
        elif clear:
            result[i]=2
        elif any_valid:
            result[i]=1
    return result

assert relation(10.,5.,5.,.25,.25)==0
assert relation(10.,10.1,9.9,.25,.25)==-1
assert relation(10.,40.,40.2,1.,1.)==1
assert not independent(0,9,15,3,9,7) and independent(0,9,15,3,12,7)
s=Session("fresh.py","fresh.sh")
approved(s)
orig=s.record("original/result.json")
m=s.prior("measure")
pr=s.prior("project_range")
s.prior("history")
s.prior("both")
look=np.zeros((N,4*PIX),"i")
data=[np.zeros((1,6),"f")]
offset=1
for t in range(N):
    with np.load(checked(file_at(SRC/"measure",t),m[t]["sha"])) as f:
        k=f["key"]
        obs=f["observations"]
        look[t,k]=np.arange(len(k))+offset
        offset+=len(k)
        data.append(np.column_stack([obs[:,:,0],obs[:,:,1],f["lag"]]).astype("f"))
data=np.vstack(data)
eye=setup_view(s.rig,8)[:3,3].astype("d")
grid=grid_for(s.rig).reshape(-1,3).astype("d")
origin=s.record("original/scene/frozen.json")
revised=s.record("project_range/data/scene/frozen.json")
for t in range(N):
    tx=relative(s.poses.astype("d"),t,np.arange(min(50,t)+1))
    cams=tx[:,None]@s.rig["mounts"]
    items={}
    for name,scene,info in [("history","original/scene",origin),("both","project_range/data/scene",revised)]:
        path=checked(file_at(SRC/"original/frames",t),orig["frames"][t]) if name=="history" else checked(file_at(SRC/"project_range",t),pr[t]["sha"])
        with np.load(path) as f:
            h=f["age"].ravel().astype("i")
            z=f["depth"].T.copy().view("f").ravel() if name=="history" else f["depth"].ravel()
            state=f["status"].ravel()
        with np.load(checked(file_at(SRC/scene,t),info["frames"][t])) as f:
            allowed=(f["envelope"].ravel()==0)&(f["status"].ravel()!=2)
        pos=np.flatnonzero(allowed&(h>0)&(z>.25)&(state!=6)&(abs(6+grid[:,2]*z)>=.48)).astype("i")
        status=review(t,pos,h,z,grid,eye,cams,look,data)
        items[name]=pos
        items[name+"_status"]=status
    dest=file_at(OUT,t)
    np.savez_compressed(dest,**items)
    s.rows.append(dict(t=t,sha=digest(dest)))
s.finish()
