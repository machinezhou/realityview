"""Stage 02. Invoke through work/scripts/bounded_run.py."""
import sys,time,math,random,subprocess,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from fit_data import Clips,to_device,sha,index,read
from temporal import Temporal,sample

def average(x,mask):
    return (x*mask).sum()/mask.sum().clamp_min(1)

def loss(output,target):
    rgb,aux,_,grid,valid=output
    gt,instance,line,bits=[x.cuda(non_blocking=True) for x in target]
    gt=gt.permute(0,3,1,2)/255.
    err=rgb-gt
    diff=err.abs().mean(1)
    vehicle=instance>0
    lamp=bits>0
    recon=diff.mean()+.4*average(diff,vehicle)+.15*average(diff,line)
    detail=average(diff,lamp)
    structure=sum(d.abs().mean() for d in (err.diff(dim=2),err.diff(dim=3)))
    classes=F.cross_entropy(aux[:,:4],instance.long(),weight=rgb.new_tensor([1,6,30,15]))
    def bce(x,y,w):return F.binary_cross_entropy_with_logits(x,y.float(),pos_weight=x.new_tensor(w))
    paint=bce(aux[:,8],line,18)
    area=bce(aux[:,4],lamp,300)
    shift=torch.arange(0,9,3,device=rgb.device)[None,:,None,None]
    state=bits[:,None]>>shift
    lights=average(F.binary_cross_entropy_with_logits(aux[:,5:8],((state&4)>0).float(),
                   reduction='none'),(state&2)>0)
    # Compare residuals after motion compensation. Drop lamp neighborhoods,
    # disocclusions, invalid history and instance mismatches.
    mask=valid[1:] & ~F.max_pool2d(lamp.float()[:,None],11,1,5)[1:,0].bool()
    prev=sample(torch.cat([err[:-1],instance[:-1,None].float()],1),grid[1:])
    mask=mask & ((prev[:,3]-instance[1:]).abs()<.01)
    temporal=average((prev[:,:3]-err[1:]).abs().mean(1),mask)
    total=recon+.35*detail+.55*structure+.08*classes+.04*paint+.03*area+.025*lights+.18*temporal
    return torch.stack([total,diff.mean(),recon,structure,detail,classes,area,lights,paint,temporal])

def check(net,batch):
    # Intervention: all future sources change together. The prefix must stay fixed.
    net.eval()
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
        base=net(batch)[0]
        changed=[x.clone() for x in batch]
        for x in changed:x[2:]=0
        future=net(changed)[0]
        delta=(base[:2]-future[:2]).abs().max().item()
        assert delta<1e-5,delta
        assert (base[2:]-future[2:]).abs().mean()>0
    net.train()
    return delta

def train(out,extra,epochs):
    seed=4127
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    clips,rig=index(extra,out)
    dataset=Clips(clips)
    net=Temporal(rig).cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01,fused=True)
    loader=torch.utils.data.DataLoader(dataset,batch_size=None,shuffle=True,num_workers=3,
        pin_memory=True,prefetch_factor=2,persistent_workers=True)
    steps=len(loader)*epochs
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.00035,total_steps=steps,pct_start=.06,
                                                 div_factor=10,final_div_factor=5)
    cfg=dict(seed=seed,epochs=epochs,steps=steps,rig=rig,clip=dataset.length,params=sum(p.numel() for p in net.parameters()),
             device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
             data=sha(out/'fit.json'),source={str(p):sha(p) for p in Path('white').glob('*.py')})
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    step=0
    start=time.monotonic()
    with (out/'curve.csv').open('x') as log:
        print('step,elapsed,lr,total,mae,reconstruction,structure,lamp_rgb,instance,area,state,paint,temporal,grad,vram',file=log)
        for epoch in range(epochs):
            for inp,target in loader:
                x=to_device(inp)
                if step==0:
                    cfg['prefix_delta']=check(net,x)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',torch.bfloat16):
                    output=net(x)
                losses=loss(output,target)
                losses[0].backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                step+=1
                values=torch.cat([losses.detach(),norm[None]]).tolist()
                print(step,round(time.monotonic()-start,4),schedule.get_last_lr()[0],*values,
                    torch.cuda.max_memory_allocated(),sep=',',file=log,flush=True)
                schedule.step()
                del output,losses,x
            torch.save(net.state_dict(),out/f'epoch{epoch+1}.pt')
    cfg['weights']=sha(out/f'epoch{epochs}.pt')
    cfg['training_s']=time.monotonic()-start
    cfg['peak_allocated']=torch.cuda.max_memory_allocated()
    cfg['peak_reserved']=torch.cuda.max_memory_reserved()
    (out/'result.json').write_text(json.dumps(cfg,indent=2))
    print(cfg['params'],cfg['training_s'],cfg['peak_allocated'],flush=True)

if __name__=='__main__':
    out=Path(sys.argv[1])
    train(out,Path(sys.argv[2]),int(sys.argv[3]))
    subprocess.run([sys.executable,'-B','white/fit_review.py',str(out)],check=True)
    subprocess.run([sys.executable,'-B','white/fit_compare.py',str(out)],check=True)
