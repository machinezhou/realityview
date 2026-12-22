"""Run the unmodified legacy renderer once per distance field, recording guarded
history challenges as reversible sparse deltas. Neither labels nor GT are mounted."""
from base45 import *
import inspect,os
import replay
from night_scene import ledger,recolor
from environment import grid_for
from roadview import samples,setup_view
from yaw import relative

out=Path(sys.argv[1])
here=Path(__file__).parent
root=ROOT/'runs/input'
arm=os.environ['ARM']
isolate()
assert not any((ROOT/k).exists() for k in ('private','reports','runs/phase4_1','runs/transfer01/raw'))
rig=camera()
view=setup_view(rig,8)
grid=grid_for(rig).reshape(-1,3)
v=samples(rig)[0]
source=Source(root)
props=root/'sweep'
rec=None if arm=='base' else meta(props/'freeze.json')
if rec:
    assert rec['inputs']==source.pins
pins={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),here/'base45.py',here/'protocol.json',
        here/'job.sh',here.parent/'controls/replay.py',here.parent/'bounded_run.py',ROOT/'work/configs/resource_limits.json']}
assert pins['work/scripts/surfaces/protocol.json']==meta(root/'plan.json')['protocol']
for k in ['distance','legacy','refine','scene','final','clean','lateral','study/native5','offers']:
    (BASE/k).mkdir(parents=True,exist_ok=True)
pose=BASE/'study/native5/pose.npy'
np.save(pose,source.poses)
assert digest(pose)==source.pins['a/native5/pose.npy']
for t in range(N):
    np.save(BASE/f'distance/{t:03d}.npy',apply(source.get(t),props,rec,t,arm))

def collect(t,flat,chosen,extra,key,age,prev,grid,view):
    # These are offers excluded by the baseline because the position was occupied.
    # No ego or dynamic envelope, and the old surface must be distinctly behind.
    z=chosen[:,2]
    take=extra.flat[flat]&(chosen[:,1]>0)&(z>.25)&(prev.flat[flat]>z+.06+.019*z)
    f=flat[take]
    owner,h,s,count=chosen[take].T
    height=view[2,3]+grid[f,2]*s
    original=view[2,3]+grid[f,2]*prev.flat[f]
    ground=view[2,3]-6
    permit=(abs(original-ground)>.20)&(count>=3)
    # The tighter alternative demands a coherent local front, not an isolated vote.
    buf=np.zeros(key.shape,'f')
    buf.flat[f]=s
    neighbours=np.zeros(len(f),'B')
    y,x=np.divmod(f,key.shape[1])
    for j in (-1,0,1):
        for i in (-1,0,1):
            u,w=y+j,x+i
            valid=(u>=0)&(u<key.shape[0])&(w>=0)&(w<key.shape[1])
            neighbours[valid]+=abs(buf[u[valid],w[valid]]-s[valid])<.14+.04*s[valid]
    guard=permit&(neighbours>=2)
    front=(count>=5)&(neighbours>=4)&(abs(original-ground)>.43)&(abs(height-ground)>.43)
    replay.compressed(file_at(BASE/'offers',t),f=f[guard],id=owner[guard].astype('i'),
        age=h[guard].astype('B'),z=s[guard],tight=front[guard],old=key.flat[f[guard]],dt=age.flat[f[guard]])
    return ~extra.flat[flat]

def instrument():
    module=replay.scene
    proc=inspect.getsource(module.process)
    old='    flat = np.flatnonzero(available)'
    new='''    extra = (~available)&(key>=0)&(solid==0)&(ego==0)
    flat = np.flatnonzero(available|extra)'''
    assert proc.count(old)==1
    proc=proc.replace(old,new)
    old='    valid = chosen[:,2]>0'
    assert proc.count(old)==1
    proc=proc.replace(old,'''    original_set = collect(t,flat,chosen,extra,key,age,prev,grid,view)
    flat,chosen=flat[original_set],chosen[original_set]
'''+old)
    module.collect=collect
    exec(compile(proc,'extra_offers','exec'),module.__dict__)
    return hashlib.sha256(proc.encode()).hexdigest()

save(out/'input.json',dict(kind=arm,code=pins,space=version(),inputs=source.pins,
      source=digest(props/'freeze.json') if rec else None,lookahead=0,patch=instrument()))
save(BASE/'study/native5/frozen.json',dict(pose=digest(pose),arm=arm,source=digest(out/'input.json'),lookahead=0))
np.savez=replay.compressed
replay.legacy.main()
for func in (replay.scene.run,replay.policy.run,replay.clean.run,replay.only_lateral):
    func()
assert verify(BASE/'lateral')['compact']==2
d=np.stack([np.load(BASE/f'distance/{t:03d}.npy') for t in range(N)])
raw=np.stack([frame(t).reshape(-1,3) for t in range(N)])
motion=np.stack([np.load(file_at(BASE/'study/shift_guard8',t))['dynamic'] for t in range(N)])
poses=source.poses.astype('d')
frozen=meta(root/'mixlocal/freeze.json')
entries=[]

def qualify(t,z,key,age,status):
    with np.load(file_at(BASE/'offers',t)) as offer:
        f=offer['f']
        valid=(status.flat[f]==0)&(key.flat[f]==offer['old'])&(age.flat[f]==offer['dt'])
        f,k,h,s,tight=[offer[n][valid] for n in ('f','id','age','z','tight')]
    tx=relative(poses,t,np.arange(min(50,t)+1))
    cams=tx[:,None]@np.concatenate([rig['mounts'],np.eye(4)[None]])
    why=replay.clean.stale(t,f,k,h,s,grid,view[:3,3],cams,d,raw,motion,True)
    low=np.abs(6+grid[f,2]*s)<.48
    shadow=replay.front.shadow(f[low],grid,view[:3,3],view[2,3]-6,rig['mounts'],d[t],True,2)
    good=why==0
    good[low]&=shadow<2
    assert (key.flat[f]>=0).all() and (s<z.flat[f]).all() and (h>0).all() and np.all(h<=min(t,50))
    return dict(f=f[good],k=k[good],h=h[good],s=s[good],tight=tight[good],rgb=raw[t-h[good].astype(int),k[good]])

for t in range(N):
    z,key,age,i,ids,weights=ledger(t,d[t],v,rig,view)
    im=recolor(t,key,age,raw,i,ids,weights)
    with np.load(file_at(BASE/'lateral',t)) as lat:
        drop,f,k,g,zz,status=[lat[n] for n in ('removed','added','owner','age','z','status')]
    key.flat[drop],z.flat[drop],age.flat[drop]=-1,0,0
    im.reshape(-1,3)[drop]=0
    assert (key.flat[f]<0).all() and len(np.unique(f))==len(f)
    key.flat[f],z.flat[f],age.flat[f]=k,zz,g
    im.reshape(-1,3)[f]=raw[t-g.astype(int),k]
    assert not im[key<0].any() and age.max()<=min(t,50)
    extra=qualify(t,z,key,age,status)
    full=dict(color=im,age=age,owner=key.astype('i').view('B').reshape(-1,4).T.copy(),
              depth=z.view('B').reshape(-1,4).T.copy(),status=status)
    if arm=='base':
        with np.load(checked(file_at(root/'mixlocal',t),frozen['frames'][t])) as prev:
            for n,x in full.items():
                np.testing.assert_array_equal(x,prev[n])
        full={}
    dest=file_at(out,t)
    replay.compressed(dest,**full,**extra)
    entries.append(dict(sha=digest(dest),guard=len(extra['f']),front=int(extra['tight'].sum()),raw=sha(d[t])))
assert all(digest(ROOT/k)==h for k,h in pins.items())
save(out/'freeze.json',dict(frames=entries,input=digest(out/'input.json'),
      layers={str(p.relative_to(BASE)):digest(p) for p in sorted(BASE.rglob('frozen.json'))}))
print('PASS',arm,[sum(r[k] for r in entries) for k in ('guard','front')])
