"""Offline Difix, one frozen independent forward per raw M output. No labels or future frames."""
import argparse
import os
from pathlib import Path
import resource
import time

import numpy as np
from PIL import Image
import torch

from diagnostics import difix_restore as difix
from diagnostics.real24_camera import local,read,save,sha


@torch.no_grad()
def run(source,out,verified):
    start=time.monotonic()
    assert read(out/'execution.json')['kind']=='model'
    if torch.cuda.is_available() or os.environ['CUDA_VISIBLE_DEVICES']!='':
        raise RuntimeError('CPU isolation required')
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(difix.SEED)
    checks=read(verified)
    assert all(sha(Path(p))==h for p,h in checks.items())
    assert sum(p.endswith('.safetensors') for p in checks)==3
    cfg=read(source/'config.json')
    model=Path('runs/m23train/best15.pt')
    assert cfg['updates']==0 and cfg['checkpoint']==sha(model)
    inputs=source/'full.npy'
    assert sha(inputs)==read(source/'result.json')['full_sha']
    frames=np.load(inputs,mmap_mode='r')
    assert frames.shape==(100,720,1280,3) and frames.dtype==np.uint8
    save(out/'config.json',dict(device='cpu',threads=torch.get_num_threads(),dtype='float32',
         torch=torch.__version__,seed_each=difix.SEED,options=difix.OPTIONS,weights=checks,updates=0,
         source={p.name:sha(p) for p in [Path(__file__),Path(difix.__file__)]},
         input_sha=sha(inputs),camera_sha=cfg['input_sha'],model_sha=cfg['checkpoint']))
    pipe=difix.build(torch.float32,device='cpu')
    for net in (pipe.vae,pipe.unet,pipe.text_encoder):
        assert not net.training and not any(p.requires_grad for p in net.parameters())
    for net in (pipe.vae,pipe.unet):
        net.to(memory_format=torch.channels_last)
    init=time.monotonic()-start
    order=[49,48,50]
    order.extend(i for i in range(len(frames)) if i not in order)
    records=[]
    for i in order:
        image=Image.fromarray(frames[i])
        rng=torch.Generator(device='cpu').manual_seed(difix.SEED)
        tick=time.monotonic()
        result=pipe(image=image,generator=rng,**difix.OPTIONS).images[0]
        elapsed=time.monotonic()-tick
        assert pipe.scheduler.timesteps.tolist()==difix.OPTIONS['timesteps']
        assert result.shape==frames.shape[1:] and np.isfinite(result).all()
        rgb=np.rint(result.clip(0,1)*255).astype('u1')
        file=out/f'{i:03}.png'
        Image.fromarray(rgb).save(file)
        if i==49:
            Image.fromarray(np.hstack([frames[i],rgb])).save(out/'preview.png')
        records.append(dict(frame=i,sha=sha(file),seconds=elapsed))
        print(i,round(elapsed,3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    assert sorted(x['frame'] for x in records)==list(range(100))
    save(out/'sealed.json',dict(frames=records,config=sha(out/'config.json'),init_s=init,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('out')
    parser.add_argument('verified',type=Path)
    args=parser.parse_args()
    run(local(args.source),local(args.out),args.verified)
