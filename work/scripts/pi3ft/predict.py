"""Build the four Pi3X banks using only calibrated video and pre-existing visual odometry."""
import sys,shutil
from pathlib import Path
import torch
from safetensors.torch import load_file
from common import BASE, ROOT, CAM, N, np, cv, isolate, frame, file_at, freeze, digest, meta, save, camera
from estimate import load,infer,pi3x
from night_wide import polar
def main():
    isolate()
    assert not any((ROOT/n).exists() for n in ('reports','data/pi3ft1','runs/transfer01','runs/phase4_1'))
    anchor=sys.argv[1]=='anchor'
    rig=camera()
    record=meta(BASE/'motion/record.json')
    assert record['stream']==digest(CAM/'streams.json')
    assert record['poses']==digest(BASE/'motion/poses.npz') and record['lookahead']==0
    tr=np.load(BASE/'motion/poses.npz')['pose']
    model,weights=load()
    if not anchor:
        root=ROOT/'runs/pi3ft1'
        selection=meta(root/'validation/selection.json')
        log=root/'train/complete.json'
        assert digest(log)==selection['source']
        choice,=[a for a in meta(log)['checkpoints'] if a['step']==selection['selected']]
        path=log.parent/choice['head']
        assert digest(path)==choice['weights']
        model.point_head.load_state_dict(load_file(path),strict=True)
        weights=weights+[dict(file=path.name,sha256=digest(path),selection=digest(root/'validation/selection.json'))]
    maps,mt=polar(rig)
    intr=np.stack([v['k'] for v in maps])
    for bank in ['depth','wide','joint','long']:(BASE/bank).mkdir()
    scales=[]
    actual=pi3x.pose_scale
    def traced(a,b):
        v=actual(a,b)
        scales.append(float(v))
        return v
    pi3x.pose_scale=traced
    records=[];queue={}
    indices=[0,6,7,31] if anchor else range(N)
    for t in range(max(indices)+1):
        if anchor and t not in indices and t not in [max(0,i-g) for i in indices for g in (6,30)]:continue
        im=frame(t)
        views=[]
        for m in maps:
            a=cv.remap(im[m['c']],m['uv'],None,cv.INTER_LINEAR)
            a[~m['valid']]=0
            views.append(a[:,:,::-1].copy())
        queue[t]=views[:8]
        if t not in indices:continue
        res=infer(model,views[:8],mt[:8],intr[:8])
        np.savez(file_at(BASE/'depth',t),**res)
        extra=infer(model,views,mt,intr)
        np.savez(file_at(BASE/'wide',t),**{k:v[8:] for k,v in extra.items()})
        for bank,gap in [('joint',6),('long',30)]:
            prev=max(0,t-gap)
            path=file_at(BASE/bank,t)
            scale='reuse'
            if t==0 or (gap==30 and t<=6):
                shutil.copyfile(file_at(BASE/('depth' if bank=='joint' else 'joint'),t),path)
            else:
                other=np.linalg.inv(tr[t])@tr[prev]@mt[:8]
                result=infer(model,views[:8]+queue[prev],np.concatenate([mt[:8],other]),np.tile(intr[:8],(2,1,1)))
                np.savez(path,**{k:v[:8] for k,v in result.items()})
                scale=scales[-1]
            if gap==30:records.append([t,prev,scale,digest(path)])
        queue.pop(t-30,None)
    torch.cuda.synchronize()
    if not anchor:
        info=dict(seed=0,lookahead=0,weights=weights,torch=str(torch.__version__),pi3x=digest(Path(pi3x.__file__)),
                  predict=digest(Path(__file__)),peak=torch.cuda.max_memory_allocated())
        for name in ('depth','wide'):freeze(BASE/name,pose='static only',**info)
        freeze(BASE/'joint',age=6,pose=record['poses'],**info)
        freeze(BASE/'long',arm='long',lag=30,pose=record['poses'],frames_used=records,
               base=digest(BASE/'joint/frozen.json'),**info)
    save(BASE/'network.json',dict(indices=list(indices),scales=scales,weights=weights,peak=torch.cuda.max_memory_allocated()))
    print('PASS',len(indices),'frames')
if __name__=='__main__':main()
