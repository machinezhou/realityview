"""Recover an interrupted projection only at a complete, verified stage boundary."""
from replay import *
import environment,env_history,env_visibility
isolate()
np.savez=compressed
assert not (ROOT/'runs/phase4_1').exists()
src=BASE/'study/native5/frozen.json'
rec=meta(src)
arm=os.environ['ARM']
assert rec['arm']==arm and arm in ('longsensor','sensor','bothpose') and rec['lookahead']==0
assert rec['code44']['replay.py']==digest(Path(__file__).with_name('replay.py'))
environment.check_sources()
verified={}
for folder in sorted((BASE/'study').glob('*/frozen.json')):
    cfg=meta(folder)
    if 'frames' in cfg:
        verify(folder.parent)
    verified[folder.parent.name]=digest(folder)
def preserve(p):
    assert not (p/'frozen.json').exists()
    q=p.with_name(p.name+'_interrupted')
    assert not q.exists()
    p.rename(q)
    save(BASE/'resume.json',dict(script=digest(Path(__file__)),verified=verified,
        unfinished=str(q.relative_to(BASE)),original={f.name:digest(f) for f in sorted(q.iterdir()) if f.is_file()}))
print('Verified',list(verified),flush=True)
done=BASE/'legacy/complete.json'
if arm=='longsensor':
    assert not done.exists()
    legacy.prepare=lambda:None
    if 'env_visibility8' in verified:
        assert 'env_candidates' in verified
        preserve(env_history.HIST)
        environment.generate=lambda:None
        env_visibility.run=lambda:None
    else:
        preserve(environment.CAND)
    legacy.main()
else:
    mark=meta(done)
    assert mark['poses']==rec['pose'] and mark['sources']==digest(src)
    assert mark['result']==digest(legacy.recover_consensus.RESULT/'frozen.json')
    preserve(BASE/'scene')
    (BASE/'scene').mkdir()
for fn in (scene.run,policy.run,clean.run,only_lateral):
    fn()
verify(BASE/'lateral')
print('PASS continued',BASE.name)
