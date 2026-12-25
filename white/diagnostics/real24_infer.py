"""Frozen M replay on a sealed local input. Never reads labels or runs a repairer."""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from generator import Generator
from temporal import Surround
from fit_data import model_input,to_device
from diagnostics.real24_camera import ORDER,local,read,save,sha


class CalibratedSurround(Surround):
    """Mask shifted samples on the two existing grids without changing learned layers."""
    def __init__(self,rig,width,domain,fixed=False):
        super().__init__(rig,width)
        assert domain.shape==(4,640,640)
        self.register_buffer('domain',domain.float()[:,None],persistent=False)
        self.fixed = fixed
        self.query.register_forward_hook(self.offset)

    def offset(self,module,args,output):
        n,_,h,w = output.shape
        params = output.view(n,4,4,3,h,w)
        if self.fixed:
            params = params.clone()
            params[:,:,:,:2] = 0
        self.delta = params[:,:,:,:2].float().permute(0,1,2,4,5,3).tanh()*(16/320)
        return params.reshape_as(output)

    def project_depth(self,depth,rays=None):
        uv,front = super().project_depth(depth,rays)
        delta = self.delta
        if rays is not None:
            delta = delta.repeat_interleave(2,3).repeat_interleave(2,4)
        grid = uv+delta
        n,c,s,h,w,_ = grid.shape
        # Bilinear support must be entirely inside the calibrated raw-image footprint.
        mask = F.grid_sample(self.domain,grid.transpose(0,1).reshape(c,n*s*h,w,2),
                             align_corners=False).reshape(c,n,s,h,w).transpose(0,1)
        return uv,front & (mask>.99999)


def calibrated_model(rig,domain,state,width=48,fixed=False):
    if [r[0] for r in rig]!=list(ORDER):
        raise ValueError('Camera order')
    net = Generator(rig,mode='full',width=width)
    net.surround = CalibratedSurround(rig,width,domain,fixed)
    # Angular bins have 16 x 16 nominal input pixels each.
    inside = F.avg_pool2d(domain.float()[:,None],16).flatten()>.99999
    net.directions.mul_(inside[:,None])
    net.counts.copy_(net.directions.sum(0))
    rebuilt = net.state_dict()
    params = dict(net.named_parameters())
    expected = set(rebuilt)-set(params)
    if expected!={'xy','surround.rig','fine_rays','directions','counts'}:
        raise ValueError('Unreviewed buffers')
    weights = dict(state)
    for key in expected:
        if key not in weights or weights[key].shape!=rebuilt[key].shape:
            raise ValueError(key)
        weights[key]=rebuilt[key]
    net.load_state_dict(weights,strict=True)
    for key,parameter in params.items():
        if not torch.equal(parameter,state[key]):
            raise ValueError(key)
    return net.eval().requires_grad_(False)


def movie(path,frames):
    """Lossless RGB plus a byte-for-byte decode test."""
    cmd = ['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
           '-r','10','-i','-','-c:v','libx264rgb','-crf','0','-threads','3','-preset','veryfast',
           '-movflags','faststart',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for f in frames:
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Video encoding')
    with subprocess.Popen(['ffmpeg','-nostdin','-v','error','-i',str(path),'-f','rawvideo',
                           '-pix_fmt','rgb24','-'],stdout=subprocess.PIPE) as proc:
        for f in frames:
            if proc.stdout.read(f.nbytes)!=f.tobytes():
                raise ValueError('Video decode mismatch')
        assert proc.stdout.read(1)==b'' and proc.wait()==0


@torch.inference_mode()
def replay(root,out,run):
    cfg = read(root/'sealed.json')
    assert cfg['causal'] and cfg['lights']=='unknown'
    assert (out/'execution.json').exists() and read(out/'execution.json')['kind']=='model'
    for f,digest in cfg['files'].items():
        assert sha(local(root/f))==digest
    meta = read(run/'result.json')
    weights = run/f"best{meta['best_epoch']}.pt"
    assert sha(weights)==meta['best_sha']
    if run.name=='m23train':
        assert meta['best_epoch']==15
    state = torch.load(weights,map_location='cpu',weights_only=True)['net']
    torch.manual_seed(4127)
    torch.set_num_threads(2)
    info = {str(p):sha(p) for p in [Path(__file__).relative_to(Path.cwd()),Path('white/generator.py'),
            Path('white/temporal.py'),Path('white/fit_data.py'),Path('white/diagnostics/real24_camera.py')]}
    save(out/'config.json',dict(checkpoint=meta['best_sha'],source=info,seed=4127,
         input_sha=sha(root/'sealed.json'),torch=torch.__version__,cuda=torch.version.cuda,
         updates=0,precision='BF16 autocast',rig=cfg['rig'],reset=cfg['reset']))
    domain = torch.from_numpy(np.load(root/'domain.npy',allow_pickle=False))
    assert cfg['reset'][0] and len(cfg['reset'])==len(cfg['times'])
    result = {}
    for mode in ['full','fixed','no_history','no_front']:
        valid = domain.clone()
        if mode=='no_front':
            valid[0]=False
        model = calibrated_model(cfg['rig'],valid,state,fixed=mode=='fixed')
        assert sum(p.numel() for p in model.parameters())==21060913
        model.cuda().to(memory_format=torch.channels_last)
        history = None
        frames = np.lib.format.open_memmap(out/(mode+'.npy'),mode='w+',dtype='u1',
                                          shape=(len(cfg['times']),720,1280,3))
        for t,reset in enumerate(cfg['reset']):
            if reset or mode=='no_history':
                history = None
            inputs = model_input(root,root,t,[0.]*6)
            x = to_device([torch.from_numpy(x[None]) for x in inputs])
            if mode=='no_front':
                x[0][:,0]=0.
            with torch.autocast('cuda',torch.bfloat16):
                rgb,_,history,_,_=model(x,history)
            assert torch.isfinite(rgb).all()
            frames[t] = (rgb[0].permute(1,2,0)*255).round().byte().cpu().numpy()
        frames.flush()
        if mode=='full':
            movie(out/'raw.mp4',frames)
        else:
            base = np.load(out/'full.npy',mmap_mode='r')
            result[mode] = [float(np.abs(a.astype('f4')-b).mean()) for a,b in zip(base,frames)]
            if mode=='no_history':
                assert all(result[mode][k]==0 for k,v in enumerate(cfg['reset']) if v)
        del model,frames
    save(out/'result.json',dict(frames=len(cfg['times']),peak=torch.cuda.max_memory_allocated(),
        full_sha=sha(out/'full.npy'),video_sha=sha(out/'raw.mp4'),delta=result))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    parser.add_argument('model',choices=['m23train','m24train01'])
    args = parser.parse_args()
    replay(local(args.input),local(args.output),Path('runs')/args.model)
