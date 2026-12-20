"""Finish causal 8 m recovery. Hypotheses can prompt a query, never supply colour."""
from yaw import relative
from common import N, np, cv, frame, freeze, verify, digest, file_at
from environment import STUDY, CAND, grid_for
from env_history import HIST
from env_shift import SHIFT
from recover_samples import SAMPLES,DEPS,H,W,HORIZON,isolated,load_rig,inputs
from recover_sight import SIGHT,known_depth
from recover_faces import FACES,retest
from recover_center import CLEAN

FINAL = STUDY/'recovery_final8'
PATHS = (*DEPS,SHIFT,SAMPLES,SIGHT,FACES,CLEAN)
KEYS = ('flat','owner','age','z','kind')


def proposals(t,field,grid,org,f,r,mesh):
    # A local plane merely predicts where to search the original sensors.
    # Never paint a plane, extend a colour or feed a recovered pixel back.
    with np.load(file_at(CAND,t)) as c,np.load(file_at(HIST,t)) as hist:
        history = np.zeros(H*W,'f')
        history[c['f8'][hist['i']]] = hist['z']
    z = np.stack((mesh,r[:,2],r[:,11],history[f]))
    z = np.where(z>0,z,1.e4).min(0)
    z[z==1.e4] = 0
    ref = field.ravel()
    ref[f] = z
    height = org[2]+grid[:,2]*ref
    observed = (ref>0)&(abs(height)<.22)
    kernel = np.ones((7,7),'B')
    def count(values):
        return cv.boxFilter(values.reshape(H,W).astype('f'),-1,(7,7),normalize=False,
                            borderType=cv.BORDER_CONSTANT).ravel()
    lower = cv.erode(np.where(observed,height,10.).reshape(H,W).astype('f'),kernel).ravel()
    upper = cv.dilate(np.where(observed,height,-10.).reshape(H,W).astype('f'),kernel).ravel()
    num = count(observed)
    level = count(np.where(observed,height,0.))/np.maximum(num,1)
    query = (ref==0)&(num>=10)&(upper-lower<.035)&(grid[:,2]<-.10)
    assert not (ref[query]>0).any()
    predicted = ref.copy()
    predicted[query] = (level[query]-org[2])/grid[query,2]
    return ref,predicted[f],query[f]


def combine(t,dist,raw,guard,rig,poses,view,grid,k,vec):
    with np.load(file_at(SAMPLES,t)) as a,np.load(file_at(SIGHT,t)) as b, \
         np.load(file_at(FACES,t)) as l,np.load(file_at(CLEAN,t)) as c:
        f,r,mesh = a['f'],a['rows'],a['mesh']
        limit = l['limit']
        used = {name:np.concatenate((l[name],c[name])) for name in KEYS}
        why,first = a['why'],b['decision']
    ok,field = known_depth(t,rig,view,vec,dist[t])
    ref,depth,proposed = proposals(t,field,grid,view[:3,3],f,r,mesh)
    # The first pass held the direct candidate until its colour test. If
    # colour was rejected, this pass can still find a measured face instead.
    take = (proposed|(first>0))&~np.isin(f,used['flat'])
    take &= (depth>0)&(abs(view[2,3]+depth*grid[f,2])<.23)
    steps = np.arange(min(t,HORIZON)+1)
    transforms = relative(poses,t,steps)
    cams = transforms[:,None]@rig['mounts']
    cams[0] = rig['mounts']
    pref = [v for v in (3,8,14,21,30,40,50) if v<=t]
    priority = np.asarray(pref+[v for v in steps[1:] if v not in pref],'i')
    proof = retest(t,f[take],depth[take],ref,grid,view[:3,3],cams,dist,vec,k,raw,guard,limit,priority,transforms)
    # For a new search location require at least three views and bounded
    # distance to the selected original corner, on top of containment.
    valid = (proof[:,3]>0)&(~proposed[take]|((proof[:,4]>=3)&(proof[:,6]<3.5)))
    at = np.flatnonzero(take)[valid]
    v = proof[valid]
    extra = dict(flat=f[at],owner=v[:,0].astype('i'),age=v[:,1].astype('B'),z=v[:,2],
                 kind=(v[:,3]+4).astype('B'))
    result = {name:np.concatenate((used[name],extra[name])) for name in KEYS}
    a = result['flat']
    i = np.searchsorted(f,a)
    np.testing.assert_array_equal(f[i],a)
    assert len(np.unique(a))==len(a) and not ok.flat[a].any()
    assert np.all((result['owner']>=0)&(result['owner']<4*768**2))
    assert np.all(result['age']<=min(t,HORIZON)) and (result['z']>.25).all()
    result.update(original=why[i],first=first[i],proposed=proposed[at],proof=v[:,4:])
    return result


def run():
    isolated()
    rig,poses,view,k,vec,_ = load_rig()
    for path in PATHS:
        verify(path)
    assert verify(CLEAN)['prior']==digest(FACES/'frozen.json')
    FINAL.mkdir()
    dist,raw,guard = inputs()
    grid = grid_for(rig).reshape(-1,3)
    counts = np.zeros(9,'int64')
    for t in range(N):
        result = combine(t,dist,raw,guard,rig,poses,view,grid,k,vec)
        counts += np.bincount(result['kind'],minlength=9)
        np.savez_compressed(file_at(FINAL,t),**result)
    freeze(FINAL,future=0,horizon=HORIZON,back=8,seed=None,
           dependencies={p.name:digest(p/'frozen.json') for p in PATHS})
    print('Frozen by branch',counts)


if __name__=='__main__':
    run()
