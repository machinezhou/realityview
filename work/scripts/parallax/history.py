"""Re-evaluate actual occupied pixels. Source depths are immutable throughout."""
from shared import *
from environment import grid_for
from yaw import relative
from paired_common import rays
from layers import choose, admissible, invalid, inspect_pairs, winners
from numba import njit


def counterexamples():
    # A real occluder cannot be outvoted. A disproved one is not restored
    # when every potential replacement also fails.
    assert not admissible(10,50,1.,False,False,True,True,1.,0.)
    assert not admissible(10,50,1.,True,False,False,False,1.,0.)
    assert admissible(10,50,1.,True,False,False,True,1.,0.)==2
    assert not admissible(50,10,1.,False,True,False,True,1.,0.)
    assert admissible(50,10,1.,False,False,False,True,1.,0.)==1
    assert not invalid(11.,49.,49.,1.,1.,3.,False)
    assert not invalid(11.,49.,49.,1.,1.,.5,True)
    assert invalid(11.,49.,49.,1.,1.,5.,True)
    for order in ([0,1],[1,0],[1,0,1,1]):
        values=[np.asarray(a)[order] for a in
                ([10.,50.],[.3,.6],[.6,.99],[5,1],[1,2])]
        assert order[choose(*values)]==0
        values[2][:]=0
        assert choose(*values)==-1
    assert not admissible(10,10,.2,False,False,True,True,.99,.1)


def xyz(tx,cams,h,k,dist,vec):
    return cams[h,k//PIX,:3,3]+(vec[k]@tx[h,:3,:3].T)*dist[:,None]


def project(pts,eye,basis):
    uvz=(pts-eye)@basis
    yx=uvz[:,:2]/np.maximum(uvz[:,2:],.01)
    return yx,uvz[:,2]


@njit(cache=True)
def refuted(old,x,y,u,v,delta,center):
    return np.asarray([invalid(old[i],x[i],y[i],u[i],v[i],delta[i],center[i]) for i in range(len(x))])


def review_old(t,pos,keys,ages,depth,lookup,table,d,tx,cams,vec,basis,eye):
    # Only invalidate exact direct sources, never an interpolated triangle
    # on the strength of evidence about just one of its vertices.
    rejected=np.zeros(len(keys),np.bool_)
    ids=lookup[t-ages[pos],keys[pos]]
    take=table[ids,4]==5
    ids=ids[take]
    if len(ids)==0:
        return rejected
    p=pos[take]
    k,h=keys[p],ages[p]
    prior=d[t-h,k]
    obs=table[ids]
    a=cams[h,k//PIX,:3,3]
    b=np.einsum("nij,nj->ni",tx[h,:3,:3],vec[k])
    x,z=project(a+b*prior[:,None],eye,basis)
    new,_=project(a+b*obs[:,:1],eye,basis)
    center=(abs(z-depth[p])<.001)&(abs(x[:,0]-p%832)<.5)&(abs(x[:,1]-p//832)<.5)
    shift=np.linalg.norm(x-new,axis=1)
    rejected[p]=refuted(prior,obs[:,0],obs[:,1],obs[:,2],obs[:,3],shift,center)
    return rejected


def main():
    counterexamples()
    s=Session("history.py","layers.py")
    revised=ARM=="both"
    orig=approved(s)
    m=s.prior("measure")
    scene="project_range/data/scene" if revised else "original/scene"
    layers=s.record(scene+"/frozen.json")
    assert layers["camera"]==s.meta["streams"] and layers["visual"] and layers["lookahead"]==0
    if revised:
        info=s.prior("range")
        saved=s.prior("project_range")
        assert s.inputs[scene+"/frozen.json"]==meta(SRC/"project_range/freeze.json")["layers"]["scene/frozen.json"]
        motion=guard(s,"project_range/data")
        assert s.inputs["project_range/data/study/shift_guard8/frozen.json"]==meta(SRC/"project_range/freeze.json")["layers"]["study/shift_guard8/frozen.json"]
        data=np.stack([distance("range",info,t).ravel() for t in range(N)])
        assert [r["raw"] for r in info]==[r["raw"] for r in saved]
    else:
        result=s.record("original/result.json")
        assert result["source"]==s.inputs["original/source.json"]
        motion=guard(s)
        data=np.stack([distance("original/distance",orig,t).ravel() for t in range(N)])
    poses=s.poses.astype("d")
    raw=np.stack([frame(t).reshape(-1,3) for t in range(N)])
    vec=s.v.reshape(-1,3).astype("d")
    # Projection uses vehicle-frame directions. Appearance verification uses
    # camera-frame directions because its transforms already include the rig.
    native=np.tile(rays()[0].reshape(-1,3).astype("d"),(4,1))
    for j in range(4):
        ids=np.arange(j*PIX,(j+1)*PIX,509)
        np.testing.assert_allclose(native[ids]@s.rig["mounts"][j,:3,:3].T,vec[ids],atol=1.e-6)
    cfg=meta(HERE/"plan.json")
    view=setup_view(s.rig,8)
    basis=view[:3,:3].astype("d")@s.rig["mid_k"].T
    eye=view[:3,3].astype("d")
    grid=grid_for(s.rig).reshape(-1,3).astype("d")
    checks=np.array(cfg["history_check"],"i")
    rows=[np.zeros((1,5),"f")]
    records=[np.full((1,4),100,"i")]
    lookup=np.zeros(data.shape,"i")
    hits=[]
    off=1
    for t in range(N):
        with np.load(checked(file_at(SRC/"measure",t),m[t]["sha"])) as z:
            k=z["key"]
            obs=z["observations"]
            state=z["labels"].ravel()[k]
            lookup[t,k]=np.arange(len(k))+off
            off+=len(k)
            rows.append(np.column_stack((obs[:,:,0],obs[:,:,1],state)).astype("f"))
            records.append(np.column_stack((z["lag"],obs[:,:,4])).astype("i"))
            # Only corroborated distances are eligible to displace an occupied
            # sample. Both the old and the new value can fail independently.
            hits.append(k[(state==3)|((state==5)&revised)])
    table=np.vstack(rows)
    pairs=np.vstack(records)
    for t in range(N):
        path=checked(file_at(SRC/"project_range",t),saved[t]["sha"]) if revised else checked(
            file_at(SRC/"original/frames",t),result["frames"][t])
        with np.load(path) as frame_data:
            age=frame_data["age"].ravel().astype("i")
            key,depth=frame_data["owner"],frame_data["depth"]
            if not revised:
                key=key.T.copy().view("i")
                depth=depth.T.copy().view("f")
            key,depth=key.ravel(),depth.ravel()
            state=frame_data["status"].ravel()
        with np.load(checked(file_at(SRC/scene,t),layers["frames"][t])) as f:
            first=f["first"].astype("f").ravel()
            guard_area=(f["envelope"].ravel()>0)|(f["status"].ravel()==2)
        allowed=(key>=0)&(depth>.25)&~guard_area&(state!=6)
        allowed&=abs(eye[2]+grid[:,2]*depth-(eye[2]-6))>=.48
        pos=np.flatnonzero(allowed).astype("i")
        tx=relative(poses,t,np.arange(min(t,50)+1))
        cams=tx[:,None]@s.rig["mounts"]
        bad=review_old(t,pos,key,age,depth,lookup,table,data,tx,cams,vec,basis,eye)
        if revised:
            assert not bad.any()
        # Enumerate every measured layer, without preselecting the closest
        # hit in a time bin. Never use past projected pixels as observations.
        offers=[np.empty((0,6))]
        for h in cfg["history_search"]:
            if h>t:
                continue
            k=hits[t-h]
            x=xyz(tx,cams,h,k,data[t-h,k],vec)
            uv,z=project(x,eye,basis)
            a,b=np.rint(uv).astype("i").T
            p=b*832+a
            keep=(z>.25)&(z<=120)&(a>=0)&(a<832)&(b>=0)&(b<480)
            keep[keep]=allowed[p[keep]]
            e=np.sum((uv[keep]-np.rint(uv[keep]))**2,axis=1)
            u=table[lookup[t-h,k[keep]],2]
            offers.append(np.column_stack((p[keep],k[keep],np.full(len(u),h),z[keep],u,e)))
        p,k,h,z,u,e=np.vstack(offers).T
        p,k,h=[q.astype("i") for q in (p,k,h)]
        z,u,e=[q.astype("f") for q in (z,u,e)]
        quality,mode,support=inspect_pairs(t,p,k,h,z,u,e,key,age,depth,bad,first,grid,eye,motion,cams,native,data,raw,lookup,pairs,checks)
        pick=winners(p,np.argsort(p),z,u,quality,h,k)
        f=p[pick]
        removed=bad.copy()
        removed[f]=False
        assert len(np.unique(f))==len(f) and allowed[f].all() and allowed[removed].all()
        assert (quality[pick]>0).all() and (h[pick]<=t).all()
        assert bad[f[mode[pick]==2]].all()
        out=file_at(OUT,t)
        # Shadow decisions only. An independent processor materialises the
        # image from sealed deltas. No metrics are read in this process.
        np.savez_compressed(out,f=f,k=k[pick],h=h[pick],z=z[pick],mode=mode[pick],
            score=quality[pick],support=support[pick],sigma=u[pick],error=e[pick],
            removed=np.flatnonzero(removed).astype("i"),revoked=np.flatnonzero(bad).astype("i"),
            offered=np.unique(p),fresh=np.unique(p[support[:,1]>.8]))
        s.rows.append(dict(t=t,sha=digest(out),checked=len(pos),near_offers=int((z<depth[p]).sum()),
            far_offers=int((z>depth[p]).sum()),positions=len(np.unique(p)),qualified=int((quality>0).sum()),
            fresh=int((support[:,1]>.8).sum()),near=int((mode[pick]==1).sum()),far=int((mode[pick]==2).sum()),
            same=int((mode[pick]==3).sum()),revoked=int(bad.sum()),removed=int(removed.sum())))
    s.finish(counterexamples="PASS",source_pinned=True)


if __name__=="__main__":
    main()
