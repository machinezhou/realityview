"""One causal pair per output. The initial single instant has no second pose."""
from common import BASE,CAM,N,isolate,digest,frame,meta,np,cv,camera,file_at,freeze
from estimate import load,infer
from paired_depth import geometry
from pathlib import Path
import torch

def run():
    isolate()
    rig = camera()
    record = meta(BASE/'motion/record.json')
    assert record['stream']==digest(CAM/'streams.json')
    assert record['poses']==digest(BASE/'motion/poses.npz')
    tr = np.load(BASE/'motion/poses.npz')['pose']
    model,weights = load()
    maps,mounts = geometry(rig,2)
    intr = np.stack([m['k'] for m in maps])
    queue = []
    for t in range(N):
        im = frame(t)
        new = []
        for m in maps:
            a = cv.remap(im[m['c']],m['uv'],None,cv.INTER_LINEAR)
            a[~m['valid']] = 0
            new.append(a[:,:,::-1].copy())
        if t:
            # Current first. Express the previous rig in this instant's coordinates.
            prev = np.linalg.inv(tr[t])@tr[max(0,t-6)]@mounts
            pred = infer(model,new+queue[0],np.concatenate([mounts,prev]),np.tile(intr,(2,1,1)))
            result = {k:v[:8] for k,v in pred.items()}
        else:
            result = infer(model,new,mounts,intr)
        np.savez(file_at(BASE/'joint',t),**result)
        queue = (queue+[new])[-6:]
    torch.cuda.synchronize()
    freeze(BASE/'joint',seed=0,weights=weights,lookahead=0,age=6,pose=record['poses'],
           pi3x=digest(Path('upstream/driverender_161/realityview/preprocessing/pi3x.py')),
           peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
           torch=torch.__version__,units='tangent optical Z, metres')
    print('joint complete',torch.cuda.max_memory_reserved())
if __name__=='__main__':
    run()
