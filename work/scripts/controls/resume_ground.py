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
    save(BASE/'resume.json',dict(script=digest(Path(__file__)),verified=verified,
        unfinished=str(q.relative_to(BASE)),original={f.name:digest(f) for f in sorted(q.iterdir()) if f.is_file()}))
print('Verified',list(verified),flush=True)
done=BASE/'legacy/complete.json'
assert not done.exists()
if arm=='gate':
    assert 'env_change8' in verified
    preserve(legacy.env_recheck.FINAL)
    modules=[legacy.env_recheck,legacy.env_texture,legacy.env_columns,legacy.env_body,legacy.env_shift]
else:
    assert 'shift_change8' in verified
    modules=[]
mod=legacy.env_shift_project
if 'shift_guard8' in verified:
    # The guard producer had already committed all 101 records.
    preserve(mod.STATIC)
    legacy.env_recheck.run(motion=mod.GUARD,final=mod.STATIC)
    legacy.env_texture.run(motion=mod.GUARD,final=mod.STATIC,safe=mod.TEXTURE)
    legacy.env_columns.run(motion=mod.GUARD,final=mod.STATIC,safe=mod.TEXTURE,cols=mod.COLUMNS)
    mod.additions()
else:
    if arm!='gate':
        preserve(mod.GUARD)
    modules.append(mod)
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
