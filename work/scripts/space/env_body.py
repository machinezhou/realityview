"""Fixed 8 m intervention, reusing frozen geometry. Run in reference isolation."""
from common import np,N,isolate,verify,freeze,digest,file_at
from environment import STUDY
from env_fusion import FUSED
import env_motion
import env_recheck
import env_texture
import env_columns

CHANGE,STATIC,TEXTURE,COLUMNS,ADD = [
    STUDY/f'body_{name}8' for name in ('change','static','texture','columns','added')]
OLD = (env_texture.SAFE,env_columns.COLS)
NEW = (TEXTURE,COLUMNS)
KEYS = ('flat','owner','age','z','kind')


def sources(pair,t):
    with np.load(file_at(pair[0],t)) as a,np.load(file_at(pair[1],t)) as b:
        result = {k:np.concatenate((a[k],b[k])) for k in KEYS}
        result['low'] = np.arange(len(result['flat']))>=len(a['flat'])
        assert np.unique(result['flat']).size==len(result['flat'])
        return result


def additions():
    # One-sided comparison. A newly available texture must never repaint
    # an existing output, even if its source ranking has changed.
    paths = (*OLD,*NEW,CHANGE,STATIC,FUSED)
    for folder in paths:
        verify(folder)
    ADD.mkdir()
    count = 0
    for t in range(N):
        old,new = sources(OLD,t),sources(NEW,t)
        assert np.isin(old['flat'],new['flat']).all()
        add = ~np.isin(new['flat'],old['flat'])
        inc = {key:v[add] for key,v in new.items()}
        assert (inc['age']<=min(t,50)).all()
        assert (inc['owner']>=0).all()
        count += len(inc['flat'])
        np.savez(file_at(ADD,t),**inc)
    freeze(ADD,back=8,future=0,seed=None,dependencies={p.name:digest(p/'frozen.json') for p in paths})
    print('Frozen additional 8 m observations',count)


def run():
    isolate()
    assert not any(p.exists() for p in (CHANGE,STATIC,TEXTURE,COLUMNS,ADD))
    env_motion.run(corrected=CHANGE)
    env_recheck.run(motion=CHANGE,final=STATIC)
    env_texture.run(motion=CHANGE,final=STATIC,safe=TEXTURE)
    env_columns.run(motion=CHANGE,final=STATIC,safe=TEXTURE,cols=COLUMNS)
    additions()


if __name__=='__main__':
    run()
