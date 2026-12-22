"""Causal selection on native range candidates, followed by the frozen Follow replay."""
import sys, os, time, hashlib
from common import *
from synthetic import setup
from surface import native_depth
from roadview import setup_view, samples
import replay
from night_scene import ledger, recolor
from night_legacy import main as legacy

out=Path(sys.argv[1])
here=Path(__file__).parent
root=ROOT/'runs/input'
arm=os.environ['ARM']
isolate()
assert not (ROOT/'runs/phase4_1').exists() and not (ROOT/'reports').exists()
assert arm in meta(here/'protocol.json')['new_arms']
code=[here/p for p in ['protocol.json','run.py','run.sh']]+[here.parent/'controls/replay.py',here.parent/'bounded_run.py',ROOT/'work/configs/resource_limits.json']
if arm in ('angle','witness'):
    from angles import Observer
    code.append(here/'angles.py')
pins={str(p.relative_to(ROOT)):digest(p) for p in code}
rig=camera()
v=samples(rig)[0]
view=setup_view(rig,8)
_,idx,fac,_=setup(rig)
m=verify(root/'joint')
l=verify(root/'long')
assert l['lag']==30 and l['arm']=='long' and l['base']==digest(root/'joint/frozen.json')
assert m['age']==6 and m['lookahead']==l['lookahead']==0 and l['weights']==m['weights']
inputs={}
for k in ['a','b']:
    folder=root/k
    nat=meta(folder/'native5/frozen.json')
    assert nat['pose']==digest(folder/'native5/pose.npy') and nat['streams']==digest(CAM/'streams.json')
    assert meta(folder/'road.json')['source_range']==[digest(folder/f'distance/{t:03d}.npy') for t in range(N)]
    inputs[k]=[digest(folder/p) for p in ('native5/frozen.json','road.json','native5/pose.npy')]
assert inputs['a'][2]==inputs['b'][2]
poses=np.load(root/'a/native5/pose.npy')
inputs.update(main=digest(root/'joint/frozen.json'),long=digest(root/'long/frozen.json'),camera=digest(CAM/'streams.json'))
save(out/'input.json',dict(arm=arm,inputs=inputs,code=pins,space=version(),weights=m['weights'],pi3x=m['pi3x'],seed=0,lookahead=0))
for k in ['distance','legacy','refine','scene','final','clean','lateral','study/native5']:
    (BASE/k).mkdir(parents=True,exist_ok=True)
np.save(BASE/'study/native5/pose.npy',poses)
save(BASE/'study/native5/frozen.json',dict(pose=inputs['a'][2],arm=arm,source=digest(out/'input.json'),lookahead=0))

def field(k,t):
    with np.load(file_at(root/k,t)) as a:
        return native_depth(a['z'],a['confidence'],idx,fac)

def read(k,t):
    return np.load(root/k/f'distance/{t:03d}.npy',mmap_mode='r')

def checksum(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()

def prepare():
    obs=Observer(root,poses,rig,v,idx) if arm in ('angle','witness') else None
    frames=[]
    for t in range(N):
        a,b=read('a',t),read('b',t)
        x,q=field('joint',t)
        y,r=field('long',t)
        # Compare only two valid main estimates. Never remove an accepted return.
        f=np.flatnonzero((x>0)&(y>0)&(a!=b))
        s,h=a.ravel()[f],b.ravel()[f]
        assert (s>0).all() and (h>0).all()
        conflict=abs(h-s)>.15*np.minimum(s,h)
        extra={}
        if obs is None:
            w=np.clip((s-5)/25,0,1)
            if arm=='smooth':
                w=w*w*(3-2*w)
        else:
            w,extra=obs.weights(t,f,s,h,q.ravel()[f],r.ravel()[f],arm)
        w=np.where(conflict,w>.5,w).astype('f')
        assert np.all((w>=0)&(w<=1))
        d=a.copy()
        d.flat[f]=np.where(w==1,h,s+w*(h-s))
        add=(a==0)&(y>0)
        d[add]=b[add]
        assert np.isfinite(d).all() and d.min()>=0 and d.max()<=120
        assert not ((a>0)&(d<=0)).any()
        assert t>6 or np.array_equal(d,a)
        np.save(BASE/f'distance/{t:03d}.npy',d)
        p=out/f'd{t:03d}.npz'
        replay.compressed(p,xor=d.view('u4')^a.view('u4'))
        frames.append(dict(t=t,digest=digest(p),raw=checksum(d),different=len(f),changed=int((d!=a).sum()),
                      added=int(add.sum()),long=int((w==1).sum()),mixed=int(((w>0)&(w<1)).sum()),
                      conflict=int(conflict.sum()),**extra))
    save(out/'ranges.json',dict(frames=frames,input=digest(out/'input.json')))
    print('PASS ranges',arm,sum(r['changed'] for r in frames),flush=True)

def project():
    np.savez=replay.compressed
    legacy()
    for func in (replay.scene.run,replay.policy.run,replay.clean.run,replay.only_lateral):
        print('starting',func.__module__,func.__name__,flush=True)
        func()
    result=verify(BASE/'lateral')
    assert result['visual'] and result['compact']==2
    raw=np.stack([frame(t).reshape(-1,3) for t in range(N)])
    records=[]
    for t in range(N):
        d=np.load(BASE/f'distance/{t:03d}.npy',mmap_mode='r')
        z,key,age,i,ids,weights=ledger(t,d,v,rig,view)
        im=recolor(t,key,age,raw,i,ids,weights)
        path=file_at(BASE/'lateral',t)
        with np.load(path) as rec:
            drop,f,k,g,zz=[rec[n] for n in ('removed','added','owner','age','z')]
            assert (key.flat[drop]>=0).all()
            key.flat[drop],z.flat[drop],age.flat[drop]=-1,0,0
            im.reshape(-1,3)[drop]=0
            assert (key.flat[f]<0).all() and len(np.unique(f))==len(f)
            key.flat[f],z.flat[f],age.flat[f]=k,zz,g
            im.reshape(-1,3)[f]=raw[t-g.astype(int),k]
            assert not im[key<0].any() and age.max()<=min(t,50)
            # Raw RGB, IDs, ages, Z and final decision map. Byte shuffle is lossless.
            dest=file_at(out,t)
            replay.compressed(dest,color=im,age=age,owner=key.astype('i').view('B').reshape(-1,4).T.copy(),
                              depth=z.view('B').reshape(-1,4).T.copy(),status=rec['status'])
            records.append(digest(dest))
    assert all(digest(ROOT/k)==h for k,h in pins.items())
    save(out/'freeze.json',dict(frames=records,ranges=digest(out/'ranges.json'),
         layers={str(p.relative_to(BASE)):digest(p) for p in sorted(BASE.rglob('frozen.json'))}))
    print('PASS replay',arm,digest(out/'freeze.json'),flush=True)

if __name__=='__main__':
    prepare()
    project()
