"""Forward-project all four measured RGB-D arrays onto independently measured missing pixels."""
from collections import Counter
from pathlib import Path
import math
from numba import njit, prange
from common import BASE,N,SIZE,np,cv,camera,frame,digest,file_at,meta,save
from environment import setup_view,grid_for,rig_table
from env_history import LAGS
from env_body_review import boxes
from paired_common import UE_TO_FLU,OUT,decode_z,decode_id
from truth_match import TARGET,REVIEW,OLD_DIR,trace,align,mappings,holes

# Integer column groups in the witness arrays. Nothing after NOW is fed to inference.
NOW,SCHEDULE,SKIPPED,OLDER,FUTURE = range(5)


def boundary_mapping(rig,vec,target,p):
    # Some foliage masks cover rock faces in one view. Repeat association
    # on independently depth-varying neighbourhoods in BOTH views. Keep
    # the same reciprocal, even/odd thresholds. Never change a prior ID.
    counts = [Counter(),Counter()]
    audit = meta(OLD_DIR/'audit.json')
    k = np.ones((3,3),'B')
    for t in range(N):
        mask,_ = holes(t,audit)
        with np.load(file_at(TARGET,t)) as a,np.load(file_at(OUT/'source_truth',t)) as f:
            z = decode_z(a['depth'])
            obj,cat = decode_id(a['instance_segmentation'])
            mask |= (cv.dilate(z,k)-cv.erode(z,k)<.4+.05*z)
            b = dict(f)
            for d in b['d']:
                d[cv.dilate(d,k)-cv.erode(d,k)<.4+.05*d] = 0
            counts[t%2].update(align(b,vec,rig,target,mask,z,obj,cat))
    old = meta(REVIEW/'registration.json')['mapping']
    new = []
    for row in mappings(counts):
        if any(row['tag']==l['tag'] and (row['replay']==l['replay'] or row['source']==l['source'])
               for l in old):
            continue
        new.append(row)
        keep = (p['cat']==row['tag'])&(p['obj']==row['replay'])
        assert (p['sid'][keep]<0).all()
        p['sid'][keep] = row['source']
    return new


def offsets(p,rig,target):
    # This one Town02 cut has no yaw change or articulation. Verify before
    # using pure translations. Group 0 is the static world, 1..3 the actors.
    tr = np.array([r['actors'] for r in trace()])
    np.testing.assert_allclose(np.max(abs(tr[:,:,:3,:3]-tr[0,:,:3,:3])),0,atol=1e-6)
    disp = (tr[:,:,:3,3]-tr[:,0:1,:3,3])@tr[0,0,:3,:3]@UE_TO_FLU[:3,:3]
    world = -tr[:,0,:3,3]@tr[0,0,:3,:3]@UE_TO_FLU[:3,:3]
    shifts = np.concatenate([world[:,None],disp],axis=1)
    # offset[t,s] moves points from the reference t to a lens frame s.
    delta = shifts[None,:,:]-shifts[:,None,:]
    pos = target[:3,3]+grid_for(rig).reshape(-1,3)[p['f']]*p['z'][:,None]
    bounds = boxes(meta(TARGET/'case.json')['actors'])
    group = np.zeros(len(pos),'B')
    actors = {}
    for j,(lo,hi) in enumerate(bounds):
        m = np.linalg.inv(tr[:,j])@tr[:,0]@UE_TO_FLU
        c = np.isin(p['cat'],[14,15])&(p['sid']>=0)
        x = pos[c]@m[0,:3,:3].T+m[p['t'][c],:3,3]
        good = (x>=lo-.05).all(1)&(x<=hi+.05).all(1)
        tag = int(Counter(p['sid'][c][good].tolist()).most_common(1)[0][0])
        assert tag not in actors
        actors[tag] = j+1
        group[c] += ((p['sid'][c]==tag)&good).astype('B')*(j+1)
    group[np.isin(p['cat'],[14,15])&(group==0)] = 4  # inconsistent, never score
    return actors,delta,pos,group


@njit(cache=True,parallel=True)
def forward(uvz,ids,cat,who,offset,slot,lookup,zref,sid,tag,group,hits,err,owner,count,loose,strict):
    # Every measured point in frame s, including the exact cube-face sampling
    # direction, is projected into each t. One thread owns one target time.
    for t in prange(N):
        shift = offset[t]
        out = slot[t]
        for k in range(len(uvz)):
            a = who[k]
            z = uvz[k,2]+shift[a,2]
            if z<=.25:
                continue
            v = (uvz[k,1]+shift[a,1])/z
            if v<-.5 or v>=479.5:
                continue
            u = (uvz[k,0]+shift[a,0])/z
            if u<-.5 or u>=831.5:
                continue
            i = lookup[t,int(v+.5)*832+int(u+.5)]
            if i<0 or group[i]!=a:
                continue
            dz = abs(zref[i]-z)
            tol = .025+.002*zref[i]
            if dz>tol*2:
                continue
            loose[i,out] |= 1
            if tag[i]!=cat[k] or sid[i]!=ids[k]:
                continue
            loose[i,out] |= 2
            if dz>tol:
                continue
            du,dv = abs(u-round(u)),abs(v-round(v))
            if dz<.5*tol and max(du,dv)<.35:
                strict[i,out] = 1
            score = (dz/tol)**2+du*du+dv*dv
            if score<err[i,out]:
                err[i,out] = score
                hits[i,out] = owner[k]
            # Number of time stamps with a hit (not duplicate raw samples).
            count[i,out] = 1


def run():
    reg = meta(REVIEW/'registration.json')
    assert digest(TARGET/'trace.jsonl')==reg['targets'] and digest(REVIEW/'points.npz')==reg['points']
    assert digest(OUT/'labels.json')==reg['source']
    ref = meta(OUT/'labels.json')['frame_hashes']
    p = dict(np.load(REVIEW/'points.npz'))
    rig = camera()
    vec,factor = rig_table(rig)
    target = setup_view(rig,8)
    extra = boundary_mapping(rig,vec,target,p)
    actors,delta,pos,group = offsets(p,rig,target)
    print('group',actors,Counter(group.tolist()),'mapped',int((p['sid']>=0).sum()),flush=True)
    a = np.zeros(65536,'B')
    for key,g in actors.items():
        a[key] = g
    n = len(group)
    lookup = np.full((N,832*480),-1,'i')
    valid = (p['z']<999)&(group!=4)
    lookup[p['t'][valid],p['f'][valid]] = np.flatnonzero(valid)
    hits = np.full((n,5),-1,'i')
    err = np.full((n,5),10.,'f')
    times,loose,strict = [np.zeros((n,5),'B') for _ in range(3)]
    k = target[:3,:3].astype('d')@rig['mid_k'].T
    proj = vec.reshape(-1,3)@k
    mount = (rig['mounts'][:,:3,3].astype('d')-target[:3,3])@k
    for s in range(N):
        assert digest(file_at(OUT/'source_truth',s))==ref[s][0]
        with np.load(file_at(OUT/'source_truth',s)) as b:
            d = b['d'].ravel()
            ix = np.flatnonzero((d>.25)&(d*factor.ravel()<999)).astype('i')
            ids,tag = b['instance'].ravel()[ix],b['category'].ravel()[ix]
        ag = a[ids]
        ag[~np.isin(tag,[14,15])] = 0
        yz = proj[ix]*d[ix,None]+mount[ix//SIZE**2]
        slot = np.array([NOW if t==s else FUTURE if t<s else OLDER if t-s>50
                         else SCHEDULE if t-s in LAGS else SKIPPED for t in range(N)],'i')
        stamp = np.zeros_like(times)
        forward(yz,ids,tag,ag,-delta[:,s]@k,slot,lookup,p['z'],p['sid'],p['cat'],group,hits,
                err,ix+s*(4*SIZE**2),stamp,loose,strict)
        times += stamp
    path = REVIEW/'matches.npz'
    assert not path.exists()
    np.savez(path,hits=hits,times=times,loose=loose,strict=strict,sid=p['sid'],pos=pos,group=group,delta=delta)
    save(REVIEW/'matches.json',dict(extra=extra,actors=actors,code=digest(Path(__file__)),file=digest(path),
         registration=digest(REVIEW/'registration.json'),lags=list(LAGS)))
    print('direct',np.sum(hits>=0,axis=0),'online',np.sum(np.any(hits[:,:3]>=0,axis=1)))


if __name__=='__main__':
    run()
