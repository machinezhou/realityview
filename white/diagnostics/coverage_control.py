"""Apply known real sensor limitations to unchanged Town05 validation clips.

No measured RGB or real pose is inserted into CARLA. This isolates the effect
of known missing inputs, without claiming a simulation of the entire real rig.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from diagnostics.compare24 import measures,ratios
from diagnostics.real24_camera import local,read,save,sha,ORDER
from diagnostics.real24_infer import calibrated_model
from diagnostics.selected24 import selection
from fit_data import to_device
from generator import Generator
from multi_train import loader
from overfit import truth


def restricted(x,domain):
    # to_device maps missing (zero-byte) sensor values to -1.
    fish,z,n,c,k,m,a,ego=x
    lens=(fish.masked_fill(~domain[None,:,None],-1.),z,n,c,k,m,a,ego)
    signals=(*lens[:-1],torch.zeros_like(ego))
    # Predeclared common semantic subset of this type of survey. No label mask
    # or future frame is used. Keep CARLA's traffic and surveyed surfaces fixed.
    unknown=(c==5)|(c==6)|(c>=8)
    def clear(field):
        return field.masked_fill(unknown[:,None] if field.ndim==4 else unknown,0)
    common=(lens[0],*(clear(field) for field in x[1:7]),signals[-1])
    return lens,signals,common


@torch.inference_mode()
def run(root,out):
    assert read(out/'execution.json')['kind']=='model'
    torch.set_num_threads(2)
    torch.manual_seed(4127)
    stage=Path('runs/m24train01')
    decision=selection(stage)
    assert sha(stage/'config.json')==decision['config']
    cfg=read(stage/'config.json')
    assert all(sha(Path(f))==v for f,v in cfg['source'].items())
    clips=[c for c in cfg['clips'] if c['split']=='validation']
    assert len(clips)==10 and all(c['map']=='Town05' for c in clips)
    meta=read(root/'sealed.json')
    assert sha(root/'domain.npy')==meta['files']['domain.npy']
    assert [r[0] for r in cfg['rig']]==[r[0] for r in meta['rig']]==list(ORDER)
    np.testing.assert_allclose([r[-1] for r in cfg['rig']],[r[-1] for r in meta['rig']])
    mask=torch.from_numpy(np.load(root/'domain.npy',allow_pickle=False))
    assert mask.dtype==torch.bool and mask.shape==(4,640,640)
    state=torch.load(stage/decision['checkpoint'],map_location='cpu',weights_only=True)['net']
    base=Generator(cfg['rig'],mode='full',width=48)
    base.load_state_dict(state,strict=True)
    net=calibrated_model(cfg['rig'],mask,state)
    for model in (base,net):
        model.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
    tags=('native','lens','signals','common')
    save(out/'config.json',dict(decision=decision,domain=sha(root/'domain.npy'),
         source={str(p):sha(p) for p in [Path(__file__),Path('white/diagnostics/compare24.py'),
                  Path('white/diagnostics/real24_infer.py'),Path('white/diagnostics/selected24.py')]},
         groups=tags,updates=0,seed=4127,torch=torch.__version__,classes=[0,1,2,3,4,7]))
    domain=mask.cuda()
    rows={}
    for j,(paired,inputs,target) in enumerate(loader(clips,2)):
        assert not paired
        i,t=divmod(j,25)
        if t==0:
            history,previous={},{}
            totals={tag:defaultdict(float) for tag in tags}
        x=to_device(inputs)
        outputs={}
        with torch.autocast('cuda',torch.bfloat16):
            for tag,batch in zip(tags,(x,*restricted(x,domain)),strict=True):
                rgb,_,history[tag],grid,valid=(base if tag=='native' else net)(batch,history.get(tag))
                outputs[tag]=rgb
                if tag=='native':
                    reference=(grid,valid)
        # Common scoring locations, including the same motion reference as the native arm.
        gt=truth([target[0].cuda()])
        instance,line,bits,sem=[v.cuda() for v in target[1:]]
        for tag,rgb in outputs.items():
            counts,previous[tag]=measures(rgb,gt,*reference,instance,line,bits>0,sem,previous.get(tag))
            for k,v in counts.items():
                totals[tag][k]+=v
        if t==24:
            rows[clips[i]['name']]={tag:{k:float(v) for k,v in sums.items()} for tag,sums in totals.items()}
    assert len(rows)==len(clips)
    summary={tag:ratios({k:sum(r[tag][k] for r in rows.values()) for k in rows[clips[0]['name']][tag]})
             for tag in tags}
    save(out/'result.json',dict(rows=rows,summary=summary,config=sha(out/'config.json'),
         peak=torch.cuda.max_memory_allocated(),frames=len(rows)*100))
    print(summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root')
    parser.add_argument('out')
    args=parser.parse_args()
    run(local(args.root),local(args.out))
