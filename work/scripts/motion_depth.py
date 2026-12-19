"""Frozen model, same seven cameras. Measure the effect of a short multi-time attention window."""
from pathlib import Path
import json
import sys
import random
import time
import subprocess
import numpy as np

from av2_control import ROOT, sources, sha
from realityview.preprocessing import depth

BASE=ROOT/'runs/av2_continuity'
WEIGHTS=ROOT/'data/models/pi3x'


def estimate(out,size):
    start=time.monotonic()
    import torch
    from pi3.models.pi3x import Pi3X
    from safetensors.torch import load_file
    assert out.resolve().parent==ROOT/'runs' and size in (2,3,4)
    used=int(subprocess.check_output(['du','-sB1','.']).split()[0])
    if used+3000000000>=json.load(open('work/configs/resource_limits.json'))['project_disk_bytes']:
        raise SystemExit('Insufficient room for depth, geometry and video')
    free,total=torch.cuda.mem_get_info()
    if free<13000000000:
        raise SystemExit('GPU is occupied')
    random.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    folder=out/'depth'
    folder.mkdir(parents=True)
    weights=json.loads((WEIGHTS/'verified.json').read_text())
    assert weights[-1]['sha256']==sha(WEIGHTS/'model.safetensors')
    model=Pi3X(**json.loads((WEIGHTS/'config.json').read_text()))
    model.load_state_dict(load_file(WEIGHTS/'model.safetensors'),strict=True)
    model=model.eval().requires_grad_(False).cuda()
    poses=np.load(BASE/'poses.npz')['views']
    maps=sources(BASE)
    overlap=size//2
    plan=[(i,j,j if j==len(poses) else j-overlap) for i,j in depth.windows(len(poses),size,overlap)]
    outputs=[]
    for t,result in depth.predict_windows(model,BASE,maps,poses,plan):
        assert len(outputs)==t
        path=folder/f'{t:03d}.npz'
        z,conf=result['depth'],result['confidence'].astype(np.float16)
        k=result['intrinsics']
        assert z.shape==(7,294,504) and np.isfinite(z).all() and np.isfinite(conf).all()
        np.testing.assert_array_equal(k,np.load(BASE/f'depth/{t:03d}.npz')['k'])
        np.savez_compressed(path,z=z,conf=conf,k=k)
        outputs.append(dict(frame=t,sha256=sha(path)))
    assert len(outputs)==len(poses)==101
    torch.cuda.synchronize()
    report=dict(input=sha(BASE/'inputs.json'),size=size,overlap=overlap,windows=plan,seed=0,weights=weights,
                script=sha(Path(__file__)),outputs=outputs,seconds=time.monotonic()-start,
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    with (out/'depth.json').open('x') as f:
        json.dump(report,f,indent=2)


if __name__=='__main__':
    estimate(Path(sys.argv[1]),int(sys.argv[2]))
