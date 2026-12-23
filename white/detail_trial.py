"""Matched continuations of fit01. No changes to the production network."""
import sys,time,random,json
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from fit_data import Clips,to_device,sha
from fit import loss
from detail_probe import ROOT,CFG,CLIPS,model,project,rays

ARMS={'base':('none',False),'edge':('none',True),'fine':('full',False),
      'both':('full',True),'smooth':('low',False),'smooth_edge':('low',True)}
SEED=4127

class Detail(nn.Module):
    def __init__(self):
        super().__init__()
        # Residual logits initially zero. Dense and low-pass arms share all parameters.
        self.body=nn.Sequential(nn.Conv2d(112,64,1),nn.SiLU(),nn.Conv2d(64,64,3,padding=1),
                                nn.SiLU(),nn.Conv2d(64,48,1),nn.PixelShuffle(4))
        nn.init.zeros_(self.body[-2].weight)
        nn.init.zeros_(self.body[-2].bias)
    def forward(self,module,args,value):
        data=F.pixel_unshuffle(self.source,4)
        return value+self.body(torch.cat([args[0],data.to(args[0].dtype)],1)).to(value.dtype)

class Trial(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.net=model()
        self.mode=mode
        if mode!='none':
            self.detail=Detail().cuda().to(memory_format=torch.channels_last)
            self.net.rgb.register_forward_hook(self.detail)
            self.ray=rays()
    def forward(self,x,state=None,swap=False):
        if self.mode!='none':
            rgb=project(x,self.ray)[0]
            if (self.mode=='low')!=swap:
                rgb=F.interpolate(F.avg_pool2d(rgb,8),scale_factor=8,mode='bilinear',align_corners=False)
            self.detail.source=rgb
        return self.net(x,state)

def edge_loss(rgb,target):
    # Only the original supervision RGB defines the edge weights, never the test masks.
    gt=target[0].cuda(non_blocking=True).permute(0,3,1,2)/255.
    total=0.
    for axis in (2,3):
        grad=gt.diff(dim=axis)
        w=(grad.abs().mean(1)*8).clamp(max=1)
        total+=((rgb.diff(dim=axis)-grad).abs().mean(1)*w).sum()/w.sum().clamp_min(1)
    return total

def run(dst,smoke):
    torch.set_num_threads(2)
    ds=Clips(CLIPS)
    rng=np.random.default_rng(SEED)
    order=np.concatenate([rng.permutation(len(ds)) for _ in range(2)])
    steps=2 if smoke else len(ds)
    np.save(dst/'order.npy',order)
    cfg=dict(seed=SEED,steps=steps,arms=ARMS,start=CFG['weights'],fit=CFG['data'],order=sha(dst/'order.npy'),
             scripts={str(p):sha(p) for p in Path('white').glob('*.py')},torch=torch.__version__)
    (dst/'design.json').write_text(json.dumps(cfg,indent=2))
    hashes={}
    for name,(mode,edge) in ARMS.items():
        torch.manual_seed(SEED)
        random.seed(SEED)
        np.random.seed(SEED)
        net=Trial(mode)
        opt=torch.optim.AdamW(net.parameters(),lr=5e-5,weight_decay=.01,fused=True)
        stop=steps*(2 if name=='base' else 1)
        loader=torch.utils.data.DataLoader(ds,batch_size=None,sampler=order[:stop].tolist(),num_workers=3,
                pin_memory=True,prefetch_factor=2)
        start=time.monotonic()
        with (dst/(name+'.csv')).open('x') as log:
            print('step,seconds,base_loss,edge_loss,mae,grad',file=log)
            for step,(inp,target) in enumerate(loader,1):
                x=to_device(inp)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',torch.bfloat16):
                    output=net(x)
                losses=loss(output,target)
                extra=edge_loss(output[0],target)
                total=losses[0]+.5*extra if edge else losses[0]
                total.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                vals=torch.stack([losses[0],extra,losses[1],norm]).detach().tolist()
                print(step,round(time.monotonic()-start,3),*vals,sep=',',file=log,flush=True)
                if step in (1,steps,stop):
                    if step==1:print(name,'initial',vals[:3],flush=True)
                    else:
                        p=dst/((name if step==steps else 'long')+'.pt')
                        torch.save(net.state_dict(),p)
                        hashes[p.name]=sha(p)
                del output,x,total,extra,losses
        print(name,stop,time.monotonic()-start,torch.cuda.max_memory_allocated(),flush=True)
        del net,opt,loader
    (dst/'hashes.json').write_text(json.dumps(hashes,indent=2))

if __name__=='__main__':run(Path(sys.argv[1]),'--smoke' in sys.argv)
