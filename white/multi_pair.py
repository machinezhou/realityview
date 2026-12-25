"""Prepare each captured clip independently. Instance/depth are supervision only."""
import sys,subprocess,json
from pathlib import Path
import numpy as np
from pair import RouteRejected,load,save,sha,build,review,F
from audit import audit
import lamp_visibility as lv
import signals


def labels(src,dst,rig):
    mapping=np.zeros(65536,'u1')
    meta=[]
    for t in range(100):
        frame=load(src/f'{t:03}.json')
        poses=np.array(frame['poses'])
        seg=src/f'{t:03}_seg.npz'
        with np.load(seg) as z:
            code=z['code']
            sem=z['semantic']
            depth=z['depth']
        if t==0:
            view=np.linalg.inv(poses[0]@rig['sensors']['target'][0])
            for i,p in enumerate(poses):
                x,y,z=(view@p@[0,0,1.35,1])[:3]
                u,v=np.round([640+F*y/x,360-F*z/x]).astype(int)
                if x<=0 or not (0<=u<code.shape[1] and 0<=v<code.shape[0]):
                    raise RouteRejected((t,i,"invalid association anchor",u,v))
                idx=code[v,u]
                if not idx or mapping[idx]:
                    raise RouteRejected((t,i,int(idx),u,v))
                mapping[idx]=i+1
        target=mapping[code]
        other=int(np.count_nonzero((sem==14)&(target==0)))
        if not (target==1).any():
            raise RouteRejected((t,"ego occluded"))
        # Skip target lamp supervision for bodies outside the image / in occlusion.
        arrays=dict(poses=poses,target=target,target_mm=depth)
        boxes=lv.evaluate(frame,rig,arrays,views=('target',))
        rows=[]
        for a,box in enumerate(boxes):
            for k in 'BLR':
                parts={n:r for n,r in box['target'].items() if r['channel']==k}
                rows.append(dict(actor=a,channel=k,regions={'target':parts}))
        out=dst/f'{t:03}.npz'
        np.savez_compressed(out,target=target,semantic=sem)
        meta.append(dict(untracked=other,labels=rows,raw=sha(seg),mask=sha(out),pixels=np.bincount(target.ravel(),minlength=4)[1:].tolist()))
    save(dst/'supervision.json',meta)


def process(src,dst,omit_traffic=False,compressed=False):
    assert not dst.exists()
    assert int(subprocess.check_output(['du','-sB1','.']).split()[0])+4*10**9<load(Path('work/configs/resource_limits.json'))['project_disk_bytes']
    dst.mkdir()
    rig=load(src.parent/'rig.json')
    if not (src/'099_optical2.json').exists():signals.run(src)
    labels(src,dst,rig)
    build(src,dst,rig,src.parent/'inventory.json',omit_traffic,compressed=compressed)
    review(src,dst,rig)
    save(dst/'audit.json',audit(dst))
    print('PASS',src,flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1])
    for item in sys.argv[2:]:
        town=Path(item)
        for event in load(town/'plan.json')['events']:
            dst=root/event
            if not (dst/'audit.json').exists():process(town/event,dst)
