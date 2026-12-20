"""Fuse a volumetric recheck with the frozen 8 m renderer. No reference view."""
from common import BASE,CAM,N,digest,camera,isolate,file_at,verify,freeze,np,frame,cv
from numba import njit,prange
from environment import grid_for,rig_table,previous,STUDY
from roadview import setup_view,restore
from recover_samples import project
from yaw import relative
from night_volume import volume,LAGS
from surface import render,texture_score,target_vectors

HW = (480,832)
PIX = 768**2
OLD = ('env_texture8','env_columns8','body_added8','shift_added8','recovery_result8')


def ledger(t,depth,vec,rig,view):
    valid,base,idx,ids,weight,zz = previous(t,8)
    owner = base.copy()
    age = np.zeros(HW,'B')
    z = np.zeros(HW,'f')
    k = base>=0
    key = base[k]
    xyz = rig['mounts'][key//PIX,:3,3]+vec.reshape(-1,3)[key]*depth.ravel()[key,None]
    z[k] = (xyz-view[:3,3])@view[:3,2]
    z.flat[idx] = zz
    owner.flat[idx] = ids[np.arange(len(idx)),weight.argmax(1)]
    for layer in OLD:
        with np.load(file_at(STUDY/layer,t)) as a:
            f = a['flat']
            assert not valid.flat[f].any()
            z.flat[f],owner.flat[f],age.flat[f] = a['z'],a['owner'],a['age']
            valid.flat[f] = True
    assert (valid==(owner>=0)).all() and age.max()<=min(t,50)
    return z,owner,age,idx,ids,weight


def recolor(t,owner,age,raw,idx,ids,w):
    im = np.zeros((*HW,3),'B')
    ok = owner>=0
    im[ok] = raw[t-age[ok].astype(int),owner[ok]]
    if len(idx):
        im.reshape(-1,3)[idx] = restore(raw[t],ids,w)
    return im


@njit(cache=True,parallel=True)
def choose(t,flat,zs,keys,errs,rays,raw,old_depth,uncertain):
    # First fit the closest cluster observed at several distinct times.
    # The fit certifies the geometry, never averages the texture.
    out = np.zeros((len(flat),4),np.float32)
    for i in prange(len(flat)):
        front,body,ego,nfree,ncells = rays[flat[i]]
        if ego>0:
            continue
        best = 1e6
        for h in range(zs.shape[1]):
            s = zs[i,h]
            if keys[i,h]<0 or s<=0 or s>120:
                continue
            tol = .08+s*(.025 if uncertain else .006)
            if h>0 and ((zs[i,0]>0 and zs[i,0]+tol<s) or (body>0 and body<s+.12)):
                continue
            if front>0 and front+.5+2*tol<s:
                continue
            if body>0 and body+.38+tol<s:
                continue
            if old_depth[i]>0 and old_depth[i]+tol<s:
                continue
            rgb = raw[t-h,keys[i,h]]
            count = 0
            span = 0
            for other in range(zs.shape[1]):
                if keys[i,other]<0 or abs(zs[i,other]-s)>tol:
                    continue
                other_rgb = raw[t-other,keys[i,other]]
                err = 0
                for b in range(3):
                    err += abs(float(rgb[b])-float(other_rgb[b]))
                if err<=72:
                    count += 1
                    span = max(span,abs(other-h))
            if h>0 and (count<3 or span<3 or nfree<.08*ncells):
                continue
            if h==0 and count==1 and (front==0 or abs(front-s)>.45+tol or errs[i,h]>.16):
                continue
            cost = s + tol*(errs[i,h]+.006*h-.06*min(count,6))
            if cost<best:
                best = cost
                out[i,0],out[i,1],out[i,2],out[i,3] = keys[i,h],h,s,count
        # Sentinel is z=0. Native source index 0 is a legitimate index.
    return out


def process(t,rig,view,vec,poses,d,raw,grid,visual,unit,cosine):
    prev,key,age,idx,ids,w = ledger(t,d[t],vec,rig,view)
    original = recolor(t,key,age,raw,idx,ids,w)
    lags = np.array([k for k in LAGS if k<=t])
    trans = relative(poses,t,np.arange(min(t,50)+1))
    with np.load(file_at(STUDY/'shift_guard8',t)) as a:
        rays,roof,occ = volume(t,vec,rig['mounts'],d,trans[lags],lags,grid,view[:3,3],a['keys'],a['state'])
    first,solid,ego,nf,nc = rays.T.reshape(5,*HW)
    # A voxel corner alone must not erase a foreground pixel. Require the
    # actual current mesh to confirm nearer surface evidence when revising history.
    r = np.where((d[t]>.25)&(d[t]<=120),d[t],0)
    q = (r>0).astype('f')
    score = texture_score(raw[t].reshape(4,768,768,3),r,q,cosine)
    cur = render(r,q,score,*unit,rig['mid_k'],HW)
    near = cur['z']
    tol = .11+prev*(.035 if visual else .009)
    erase = (key>=0)&((ego>0)&(prev>ego+.25) |
            (solid>0)&(prev>solid+tol+.45)&((age>0)|(near>solid+tol+.45)) |
            (age>0)&(first>0)&(first+.46+tol<prev)&(near>0)&(near+tol<prev))
    available = ((key<0)|erase)&(ego==0)
    flat = np.flatnonzero(available).astype('i')
    lookup = np.full(HW,-1,'i')
    lookup.flat[flat] = np.arange(len(flat))
    basis = view[:3,:3].astype('d')@rig['mid_k'].T
    off = ((trans[:,None]@rig['mounts'])[:,:,:3,3]-view[:3,3])@basis
    fields = project(t,d,vec,off,lookup,len(flat),trans[:,:3,:3].transpose(0,2,1)@basis)
    chosen = choose(t,flat,*fields,rays,raw,near.flat[flat],visual)
    valid = chosen[:,2]>0
    f = flat[valid]
    p,dt,z,votes = chosen[valid].T
    status = np.zeros(HW,'B')
    status[erase] = 1
    status[ego>0] = 2
    status[(key<0)&(solid>0)] = 3
    status.flat[f] = np.where(dt==0,4,5)
    key[erase],age[erase],prev[erase] = -1,0,0
    key.flat[f],age.flat[f],prev.flat[f] = p,dt,z
    changed = np.flatnonzero(erase).astype('i')
    mask = status.ravel()[idx]==0
    im = recolor(t,key,age,raw,idx[mask],ids[mask],w[mask])
    assert (age<=min(t,50)).all()
    assert np.array_equal(im[status==0],original[status==0])
    return dict(added=f,owner=key.flat[f],age=age.flat[f],z=prev.flat[f],votes=votes.astype('B'),
                removed=changed,first=first.astype('f2'),envelope=solid.astype('f2'),
                free=np.rint(255*nf/np.maximum(nc,1)).astype('B'),status=status,
                current=cur['owner'],noccupied=np.count_nonzero(occ),nenvelope=np.count_nonzero(roof))


def run():
    isolate()
    visual = (BASE/'refine').exists()
    output = BASE/('scene' if visual else 'oracle')
    rig = camera()
    paths = [STUDY/s for s in (*OLD,'roadview','road_checked','shift_guard8')]
    for path in paths:
        verify(path)
    meta = verify(STUDY/'roadview')
    poses = np.load(STUDY/'native5/pose.npy').astype('d')
    vec,_ = rig_table(rig)
    view = setup_view(rig,8)
    grid = grid_for(rig).reshape(-1,3)
    unit = target_vectors(vec,rig['mounts'][:,:3,3],view)
    from common import rays
    cosine = np.maximum(0,rays()[0][:,:,2])
    for t,h in enumerate(meta['source_range']):
        assert digest(BASE/f'distance/{t:03d}.npy')==h
    d = np.stack([np.load(BASE/f'distance/{t:03d}.npy',mmap_mode='r') for t in range(N)])
    raw = np.stack([frame(s).reshape(-1,3) for s in range(N)])
    counts = np.zeros(3,'int64')
    for t in range(N):
        data = process(t,rig,view,vec,poses,d,raw,grid,visual,unit,cosine)
        np.savez(file_at(output,t),**data)
        counts += [len(data['added']),len(data['removed']),(data['age']>0).sum()]
    freeze(output,visual=visual,lookahead=0,ages=LAGS,pose=digest(STUDY/'native5/pose.npy'),
           prior={p.name:digest(p/'frozen.json') for p in paths},counts=counts.tolist())
    print('added, removed, historical',counts)

if __name__=='__main__':
    run()
