"""Recover an interrupted projection only at a complete, verified stage boundary."""
from replay import *
import environment,env_history,env_visibility
isolate()
np.savez=compressed
assert not (ROOT/'runs/phase4_1').exists()
src=BASE/'study/native5/frozen.json'
rec=meta(src)
arm=os.environ['ARM']
assert rec['arm']==arm and arm in ('bridge','bridgefill','gate') and rec['lookahead']==0
assert rec['code44']['replay.py']==digest(Path(__file__).with_name('replay.py'))
environment.check_sources()
verified={}
for folder in sorted((BASE/'study').glob('*/frozen.json')):
    cfg=meta(folder)
    if 'frames' in cfg:
        verify(folder.parent)
    verified[folder.parent.name]=digest(folder)
done=BASE/'legacy/complete.json'
assert not done.exists() and not legacy.recover_faces.FACES.exists()
assert meta(BASE/'continuation.json')['script']==digest(Path(__file__).with_name('continue_ground.py'))
assert 'recovery_samples8' in verified and 'recovery_sight8' in verified
save(BASE/'finalize.json',dict(script=digest(Path(__file__)),verified=verified))
legacy.recover_faces.run()
legacy.recover_center.run(True)
legacy.recover_finish.run()
legacy.recover_consensus.run()
save(done,dict(poses=digest(BASE/'study/native5/pose.npy'),sources=digest(src),
               result=digest(legacy.recover_consensus.RESULT/'frozen.json')))
for fn in (scene.run,policy.run,clean.run,only_lateral):
    fn()
verify(BASE/'lateral')
print('PASS finalized',BASE.name)
