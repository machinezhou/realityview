"""Verify the full M data-flow diagram with metadata only. No camera data or optimizer steps."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import torch

from collect24 import read, digest, write
from generator import Generator

BUFFERS = {'xy','fine_rays','directions','counts','surround.rig'}


def check(stage, out):
    execution = read(out/'execution.json')
    assert execution['kind']=='model' and 'exit_code' not in execution
    cfg = read(stage/'config.json')
    record = read(stage/'selected.json')
    checkpoint = stage/f"best{record['best_epoch']}.pt"
    assert digest(checkpoint)==record['best_sha']
    assert digest(stage/'config.json')==record['config']
    assert all(digest(Path(k))==h for k,h in cfg['source'].items())
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(2)
    net = Generator(cfg['rig'],'full',48).eval().to('meta')
    state = torch.load(checkpoint,map_location='meta',weights_only=True,mmap=True)['net']
    assert set(state)==set(net.state_dict())
    assert all(t.shape==state[k].shape for k,t in net.state_dict().items())
    weights = {k:list(v.shape) for k,v in net.named_parameters()}
    assert set(state)-set(weights)==BUFFERS
    groups = defaultdict(int)
    for name,shape in weights.items():
        key = '.'.join(name.split('.')[:2]) if name.startswith('surround.') else name.split('.')[0]
        groups[key] += math.prod(shape)
    assert sum(groups.values())==cfg['parameters']==21060913
    calls = []
    def track(name):
        def record(_,args,res):
            calls.append(dict(name=name,input=list(args[0].shape),output=list(res.shape)))
        return record
    for name,module in net.named_modules():
        if name and not list(module.children()):
            module.register_forward_hook(track(name))
    def fake(*shape,dtype=torch.float):
        return torch.empty(shape,device='meta',dtype=dtype)
    def inputs(n):
        im = (720,1280)
        return [fake(n,4,3,640,640),fake(n,*im),fake(n,3,*im),fake(n,*im,dtype=torch.uint8),
                fake(n,*im,dtype=torch.int32),fake(n,2,*im),fake(n,4,*im,dtype=torch.uint8),fake(n,6)]
    with torch.inference_mode():
        full = net(inputs(4))
        window = list(calls)
        calls.clear()
        single = net(inputs(1),full[2])
    expected = [[4,3,720,1280],[4,9,720,1280],[1,144,90,160],[4,720,1280,2],[4,720,1280]]
    assert [list(t.shape) for t in full]==expected
    assert [list(t.shape) for t in single]==[[1,*s[1:]] for s in expected]
    write(out/'trace.json',dict(source={k:cfg['source'][k] for k in ('white/temporal.py','white/generator.py')},
          method='PyTorch meta, four-frame window followed by one history-conditioned frame',
          checkpoint=record['best_sha'],torch=torch.__version__,groups=groups,weights=weights,
          buffers={k:list(state[k].shape) for k in sorted(BUFFERS)},window=window,single=calls,
          outputs=expected))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    check(args.stage,args.out)
