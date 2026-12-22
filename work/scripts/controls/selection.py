"""P0-2. Two independent switches, using the same original proposals and thresholds."""
from replay import *
import hashlib
mode=os.environ['SWITCH']
isolate()
np.savez=compressed

def edit(module,fn,parts):
    text=inspect.getsource(getattr(module,fn))
    for old,new in parts:
        assert text.count(old)==1,old
        text=text.replace(old,new)
    exec(compile(text,module.__name__+'_control','exec'),module.__dict__)
    return hashlib.sha256(text.encode()).hexdigest()

changes={}
# Let the unchanged picker also consider non-empty bins. The old branch still
# wins when there is no accepted challenger. Keep ego/body vetoes.
if mode=='open':
    changes['scene']=edit(scene,'process',[
        ('available = ((key<0)|erase)&(ego==0)','available = ((key<0)|erase|((solid==0)&(key>=0)))&(ego==0)'),
])
    # New offers to retained bins must survive the existing body check.
    # If the identical (source,time) wins keep original face weights.
    changes['policy']=edit(policy,'policy',[
        ('use = ((p.flat[new]<0)|drop.flat[new])&(body.flat[new]==0)', '''existing = (p.flat[new]>=0)&~drop.flat[new]
    different = (p.flat[new]!=base['owner'])|(age.flat[new]!=base['age'])
    take = existing & different & (body.flat[new]==0)
    drop.flat[new[take]]=True
    use = ((p.flat[new]<0)|drop.flat[new])&(body.flat[new]==0)''')])
    # A scene offer to an occupied pixel is provisional. Do not mark such a
    # pixel as an old-layer removal until a different alternative wins policy.
    scene.run()
    policy.run()
if mode in ('keep','openkeep'):
    # Disable only the stale veto. Recompute dependent near-ground and low occlusion stages.
    changes['clean']=edit(clean,'run',[('status.flat[f[why!=0]] = 7','why[:]=0\n        status.flat[f[why!=0]] = 7')])
if mode!='verify':
    clean.run()
only_lateral()
if mode=='verify':
    for t in range(N):
        with np.load(file_at(BASE/'lateral',t)) as new,np.load(file_at(BASE/'original',t)) as old:
            assert set(new.files)==set(old.files)
            for k in new.files:
                np.testing.assert_array_equal(old[k],new[k])
check=verify(BASE/'lateral')
save(BASE/'lateral/switch.json',dict(mode=mode,edits=changes,script=digest(Path(__file__)),
        base=digest(BASE/'study/native5/frozen.json'),replay=digest(Path(__file__).with_name('replay.py')),
        launcher=digest(Path(__file__).with_name('selection.sh')),result=digest(BASE/'lateral/frozen.json')))
print('PASS',mode,BASE.name)
