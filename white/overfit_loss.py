"""Same-checkpoint single-frame loss ablations. No architecture changes."""
from pathlib import Path
import sys,time
import torch
import numpy as np
from PIL import Image
from overfit import inputs,device,truth,metrics,pixels,save,sha,SEED
from overfit_tail import restore
from gen_trial import structure
from fit import loss


def run(out,root,batch,rig,mode):
    torch.manual_seed(SEED)
    net=restore(root,'one',rig)
    opt=torch.optim.AdamW(net.parameters(),lr=1.5e-5,weight_decay=.01,fused=True)
    x,target,sem=batch
    gt=truth(target)
    records={}
    for i in range(1501):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):
            pred=net(x)
        rgb,aux,_,grid,valid=pred
        if i%250==0:
            records[i]=metrics(rgb.detach(),gt)[0].tolist()
        if i==1500:break
        dup=(rgb.expand(2,-1,-1,-1),aux.expand(2,-1,-1,-1),None,
             grid.expand(2,-1,-1,-1),torch.zeros_like(valid).expand(2,-1,-1))
        terms=loss(dup,[a.expand(2,*a.shape[1:]) for a in target])
        _,mae,recon,grad,lamp,classes,area,lights,paint,_=terms
        val=mae
        if mode!='rgb':
            val=val+.55*grad+.1*structure(rgb,target[0],sem)
        if mode in ('weighted','full'):
            val=val+(recon-mae)+.35*lamp
        if mode=='full':
            val=terms[0]+.1*structure(rgb,target[0],sem)
        val.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    file=out/(mode+'.pt')
    torch.save(net.state_dict(),file)
    save(out/(mode+'.json'),dict(metrics=records,weights=sha(file)))
    Image.fromarray(pixels(rgb.detach())[0]).save(out/(mode+'.png'))


if __name__=='__main__':
    torch.set_num_threads(2)
    out,root=map(Path,sys.argv[1:3])
    data,rig=inputs(out)
    for mode in ('full','weighted','structure','rgb'):
        run(out,root,device(data[10],True),rig,mode)
