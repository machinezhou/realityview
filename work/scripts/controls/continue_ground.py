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
def preserve(p):
    assert not (p/'frozen.json').exists()
    q=p.with_name(p.name+'_interrupted')
    assert not q.exists()
    p.rename(q)
    save(BASE/'continuation.json',dict(script=digest(Path(__file__)),verified=verified,
        unfinished=str(q.relative_to(BASE)),original={f.name:digest(f) for f in sorted(q.iterdir()) if f.is_file()}))
print('Verified',list(verified),flush=True)
done=BASE/'legacy/complete.json'
assert not done.exists()
assert meta(BASE/'resume.json')['script']==digest(Path(__file__).with_name('resume_ground.py'))
if arm=='gate':
    assert 'body_added8' in verified and 'body_texture8' in verified
    preserve(legacy.env_shift.SHIFT)
    modules=[legacy.env_shift,legacy.env_shift_project,legacy.recover_samples,legacy.recover_sight]
else:
    assert 'recovery_sight8' in verified
    preserve(legacy.recover_faces.FACES)
    modules=[]
for module in modules+[legacy.recover_samples,legacy.recover_sight,legacy.recover_faces,
                       legacy.recover_center,legacy.recover_finish,legacy.recover_consensus]:
    print('starting',module.__name__,flush=True)
    if module==legacy.recover_center:
        module.run(True)
    else:
        module.run()
save(done,dict(poses=digest(BASE/'study/native5/pose.npy'),sources=digest(src),
               result=digest(legacy.recover_consensus.RESULT/'frozen.json')))
for fn in (scene.run,policy.run,clean.run,only_lateral):
    fn()
verify(BASE/'lateral')
print('PASS recovered',BASE.name)
