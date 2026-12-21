"""Only the condition under test may differ. Never mount evaluation data."""
import os,shutil
from pathlib import Path
from common import *
from estimate import load,infer,pi3x
from night_wide import polar
from paired_depth import geometry
import torch

arm=os.environ['ARM']
out=BASE/'new'
isolate()
assert not (ROOT/'runs/phase4_1').exists()
assert not (ROOT/'runs/transfer01').exists()
rig=camera()
m=meta(BASE/'motion/record.json')
assert m['stream']==digest(CAM/'streams.json') and m['poses']==digest(BASE/'motion/poses.npz')
ref=verify(BASE/'joint')
assert ref['pose']==m['poses'] and ref['pi3x']==digest(Path(pi3x.__file__))
tr=np.load(BASE/'motion/poses.npz')['pose']
pose_hash=m['poses']
if arm.endswith('sensor'):
    pose_hash=digest(BASE/'known.npy')
    tr=np.load(BASE/'known.npy').astype('d')
upper=arm in ('upper','repeat')
lag={'upper':6,'repeat':0,'long':30,'sensor':6,'longsensor':30}[arm]
model,weights=load()
assert ref['weights']==weights and ref['torch']==torch.__version__
if upper:
    maps,mt=polar(rig)
    maps=maps[:8]+maps[8::2]
    mt=np.concatenate([mt[:8],mt[8::2]])
    assert (mt[8:,2,2]>0).all()
else:
    maps,mt=geometry(rig,2)
intr=np.stack([v['k'] for v in maps])
# Record the original metric conversion for each new window without changing it.
scales=[]
original=pi3x.pose_scale
def trace_scale(a,b):
    v=original(a,b)
    scales.append(float(v))
    return v
pi3x.pose_scale=trace_scale
queue={}
spec=[]
for t in range(N):
    src=max(0,t-lag)
    im=frame(t)
    views=[]
    for v in maps:
        a=cv.remap(im[v['c']],v['uv'],None,cv.INTER_LINEAR)
        a[~v['valid']]=0
        views.append(a[:,:,::-1].copy())
    queue[t]=views[8:] if upper else views
    dest=file_at(out,t)
    if arm=='upper' and t==0:
        shutil.copyfile(BASE/'initial.npz',dest)
        spec.append([t,src,'repeat',digest(dest)])
    elif not upper and (t==0 or (arm=='long' and t<=6)):
        shutil.copyfile(file_at(BASE/'joint',t),dest)
        spec.append([t,src,'A',digest(dest)])
    else:
        trans=np.eye(4) if src==t else np.linalg.inv(tr[t])@tr[src]
        prev=trans@(mt[8:] if upper else mt)
        k=np.concatenate([intr,intr[8:] if upper else intr])
        poses=np.concatenate([mt,prev])
        pred=infer(model,views+queue[src],poses,k)
        sub=slice(8,12) if upper else slice(0,8)
        np.savez(dest,**{key:value[sub] for key,value in pred.items()})
        spec.append([t,src,scales[-1],digest(dest)])
    queue.pop(t-lag,None)
torch.cuda.synchronize()
freeze(out,weights=weights,seed=0,lookahead=0,arm=arm,lag=lag,pose=pose_hash,frames_used=spec,
       torch=torch.__version__,pi3x=ref['pi3x'],base=digest(BASE/'joint/frozen.json'),
       code44={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('gpu.sh'),ROOT/'work/configs/resource_limits.json')},
       peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
print('PASS',arm,BASE.name,len(scales),torch.cuda.max_memory_reserved())
