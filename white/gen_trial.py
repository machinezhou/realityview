"""Matched budget experiment. Launch via bounded_run only."""
import sys,json,time,random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from gen_data import prepare,Screen
from fit_data import to_device,read,sha
from temporal import Temporal
from generator import Generator
from fit import check,loss,average


def save(path,obj):
    path.write_text(json.dumps(obj,indent=1))


def structure(rgb,target,sem):
    x=rgb.mean(1,keepdim=True)
    y=target.cuda().float().mean(3,keepdim=False)[:,None]/255
    mask=torch.stack([sem==3,sem==9],1).cuda().float()
    values=[]
    for _ in range(2):
        m,n,xx,yy,xy=F.avg_pool2d(torch.cat([x,y,x*x,y*y,x*y],1),7,1).chunk(5,1)
        lum=(2*m*n+.0001)/(m*m+n*n+.0001)
        sim=(2*(xy-m*n)+.0009)/((xx-m*m).clamp_min(0)+(yy-n*n).clamp_min(0)+.0009)
        inside=F.avg_pool2d(mask,7,1).amax(1,keepdim=True)>.99999
        values.append(average((1-lum*sim.clamp(-1,1))*.5,inside))
        x,y,mask=[F.avg_pool2d(a,2) for a in (x,y,mask)]
    return sum(values)*.5


def paired(rgb,target,k):
    gt,inst,_,bits=[a.cuda() for a in target]
    state=bits>>(3*k)
    valid=((state&2)>0)&(inst==2)
    mask=valid[:2]&valid[2:]&(((state[:2]^state[2:])&4)>0)
    err=rgb-gt.permute(0,3,1,2)/255.
    return average((err[:2]-err[2:]).abs().mean(1),mask),mask.sum()


def model(rig,mode,width=32):
    net=Temporal(rig) if mode=='base' else Generator(rig,mode,width)
    return net.cuda().to(memory_format=torch.channels_last)


def train(out,cfg,mode):
    seed=cfg['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net=model(cfg['rig'],mode)
    data=Screen(cfg['clips'],cfg['order'])
    loader=torch.utils.data.DataLoader(data,batch_size=None,num_workers=3,pin_memory=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01,fused=True)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.00035,total_steps=len(data),pct_start=.06,
        div_factor=10,final_div_factor=5)
    start=time.monotonic()
    with (out/(mode+'.csv')).open('x') as log:
        print('step,channel,seconds,loss,mae,ssim,pair,pixels,norm',file=log)
        for step,(k,inp,target,sem) in enumerate(loader):
            x=to_device(inp)
            if step==0:
                assert k==-1
                delta=check(net,x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',torch.bfloat16):
                if k<0:
                    preds=[net(x)]
                else:
                    preds=[net([u[i:i+2] for u in x]) for i in (0,2)]
            size=4 if k<0 else 2
            losses=torch.stack([loss(p,[a[i*size:(i+1)*size] for a in target])
                                for i,p in enumerate(preds)]).mean(0)
            ssim=lamp=losses.new_zeros(())
            pix=0
            if mode not in ('base','no_loss'):
                if k<0 and mode!='no_ssim':
                    ssim=structure(preds[0][0],target[0],sem)
                if k>=0 and mode!='no_pair':
                    lamp,pix=paired(torch.cat([p[0] for p in preds]),target,k)
            (losses[0]+.1*(ssim+lamp)).backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            vals=torch.stack([losses[0],losses[1],ssim,lamp,losses.new_tensor(0)+pix,norm]).detach().tolist()
            print(step,k,round(time.monotonic()-start,3),*vals,sep=',',file=log,flush=True)
            del x,preds,losses,ssim,lamp
    file=out/(mode+'.pt')
    torch.save(net.state_dict(),file)
    save(out/(mode+'.json'),dict(mode=mode,parameters=sum(p.numel() for p in net.parameters()),
        weights=sha(file),prefix_delta=delta,seconds=time.monotonic()-start,
        peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    torch.set_num_threads(2)
    out=Path(sys.argv[1])
    source={str(p):sha(p) for p in Path('white').glob('*.py')}
    if sys.argv[2]=='new':
        clips,rig,pairs=prepare(out)
        rng=random.Random(4127)
        order=[]
        for epoch in range(4):
            rows=[[i] for i in range(250)]+pairs
            rng.shuffle(rows)
            if len(rows[0])>1:
                j=next(i for i,r in enumerate(rows) if len(r)==1)
                rows[0],rows[j]=rows[j],rows[0]
            order.extend(rows)
        cfg=dict(clips=clips,rig=rig,pairs=pairs,order=order,seed=4127,torch=torch.__version__,
                 gpu=torch.cuda.get_device_name(),source=source)
    else:
        cfg=read(Path(sys.argv[2])/'config.json')
        for key in ['gen_trial','gen_data','generator','fit','temporal','fit_data']:
            path='white/'+key+'.py'
            assert source[path]==cfg['source'][path]
    save(out/'config.json',cfg)
    for mode in sys.argv[3:]:
        train(out,cfg,mode)
