"""Apply motion evidence conservatively to the frozen 8 m body comparison."""
from numba import njit
from common import np,BASE,N,camera,verify,isolate,digest,freeze,file_at
from environment import STUDY,setup_view,rig_table,check_sources
from surface import points,target_vectors
from env_motion import expand,OFFSET
from env_shift import SHIFT,ANCHORED,TRANSLATING,UNKNOWN,protection
from env_body import CHANGE,ADD as PRIOR,NEW as OLD,sources
import env_recheck
import env_texture
import env_columns

GUARD,STATIC,TEXTURE,COLUMNS,ADD = [
    STUDY/f'shift_{name}8' for name in ('guard','static','texture','columns','added')]
NEW = (TEXTURE,COLUMNS)


def resolve(proposed,metrics):
    # When both hypotheses have strong support, do not assign a motion
    # identity. Also retain the full margin on pedestrian-sized patches.
    state = proposed.copy()
    n,fixed,shift,anchors,envelope,dx,dy,span,top = metrics.T
    conflict = (fixed>=.5)&(anchors>=.5)&(envelope>=.75)
    state[(proposed==TRANSLATING)&conflict] = UNKNOWN
    state[(proposed==ANCHORED)&((top<2.2)|(span<2.))] = UNKNOWN
    return state


def guards():
    verify(CHANGE)
    assert verify(SHIFT)['prior']==digest(CHANGE/'frozen.json')
    GUARD.mkdir()
    for t in range(N):
        with np.load(file_at(SHIFT,t)) as f,np.load(file_at(CHANGE,t)) as b:
            keys,states = f['keys'],resolve(f['state'],f['metrics'])
            dynamic = protection(keys,states)
            full = np.zeros((2*OFFSET,2*OFFSET),bool)
            full.flat[keys[states!=ANCHORED]] = True
            assert np.all(dynamic>=expand(full)) and np.all(dynamic<=b['dynamic'])
            assert dynamic.flat[keys].all()
            np.savez_compressed(file_at(GUARD,t),dynamic=dynamic,state=states,keys=keys)
    freeze(GUARD,back=8,future=0,prior=digest(SHIFT/'frozen.json'))


@njit(cache=True)
def foreground(uvz,f,z):
    # A changed surface can still be a physical occluder. Compare against
    # all measured returns, regardless of the motion label or surface class.
    nearest = np.full(832*480,1.e5,np.float32)
    for i in range(len(uvz)):
        u,v,d = uvz[i]
        if d<=0:
            continue
        x,y = round(u),round(v)
        if 0<=x<832 and 0<=y<480:
            j = y*832+x
            nearest[j] = min(nearest[j],d)
    return z-nearest[f]>np.maximum(.15,.01*z)


def additions():
    rig = camera()
    check_sources()
    vec,_ = rig_table(rig)
    vectors = target_vectors(vec,rig['mounts'][:,:3,3],setup_view(rig,8))
    paths = (*OLD,*NEW,PRIOR,GUARD,STATIC)
    for p in paths:
        verify(p)
    ADD.mkdir()
    added = rejected = 0
    for t in range(N):
        before,after = sources(OLD,t),sources(NEW,t)
        assert np.isin(before['flat'],after['flat']).all()
        sel = ~np.isin(after['flat'],before['flat'])
        inc = {k:v[sel] for k,v in after.items()}
        assert np.all(inc['age']<=min(t,50)) and np.all(inc['owner']>=0)
        assert np.all(inc['z']>0)
        bad = np.zeros(len(inc['flat']),bool)
        if len(bad):
            d = np.load(BASE/f'distance/{t:03d}.npy',mmap_mode='r')
            uvz = points(d.ravel(),*vectors,rig['mid_k'],832,480,np.empty(0,'f'))
            bad = foreground(uvz,inc['flat'],inc['z'])
        added += int((~bad).sum())
        rejected += int(bad.sum())
        np.savez(file_at(ADD,t),**{k:v[~bad] for k,v in inc.items()},blocked=inc['flat'][bad])
    freeze(ADD,back=8,future=0,seed=None,dependencies={p.name:digest(p/'frozen.json') for p in paths})
    print('Incremental observations and foreground vetoes',added,rejected)


def run():
    isolate()
    assert not any(p.exists() for p in (GUARD,STATIC,TEXTURE,COLUMNS,ADD))
    guards()
    env_recheck.run(motion=GUARD,final=STATIC)
    env_texture.run(motion=GUARD,final=STATIC,safe=TEXTURE)
    env_columns.run(motion=GUARD,final=STATIC,safe=TEXTURE,cols=COLUMNS)
    additions()


if __name__=='__main__':
    run()
