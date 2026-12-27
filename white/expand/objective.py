"""M continuation. Keep the original coefficients and ignore unsupported auxiliary labels."""
import math
from pathlib import Path

import torch

from collect24 import digest,read
from fit import loss
from gen_trial import model,structure,paired

PARENT=Path('runs/m25train01/best15.pt')
WEIGHTS='dbb389328bfce8938667a26a40317ebf0b1812cb2fedb77ed176abe44562fe9a'
PARENT_CONFIG='0ce2ee29977d860753aa59c8d72e945de185ac999332414ca93cd65976da8ee2'
START=115000
STEPS=24000
ROUNDS=5
SEED=4127


def rate(step):
    assert 1<=step<=STEPS*ROUNDS
    return 4e-6+8e-6*(1+math.cos(math.pi*(step-1)/(STEPS*ROUNDS-1)))


def resume(rig):
    assert digest(PARENT)==WEIGHTS==read(PARENT.parent/'result.json')['best_sha']
    assert digest(PARENT.parent/'config.json')==PARENT_CONFIG
    state=torch.load(PARENT,map_location='cpu',weights_only=True)
    assert state['epoch']==15
    net=model(rig,'full',48)
    net.load_state_dict(state['net'],strict=True)
    assert sum(p.numel() for p in net.parameters())==21060913
    assert all(torch.equal(v.cpu(),state['net'][k]) for k,v in net.state_dict().items())
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01,fused=True)
    opt.load_state_dict(state['opt'])
    assert len(opt.param_groups)==1 and opt.param_groups[0]['fused']
    assert len(opt.state)==len(state['opt']['state'])==93
    assert all(int(v['step'].item())==START for v in opt.state.values())
    for key,param in zip(state['opt']['param_groups'][0]['params'],opt.param_groups[0]['params'],strict=True):
        for field in ('exp_avg','exp_avg_sq'):
            assert torch.equal(opt.state[param][field].cpu(),state['opt']['state'][key][field])
    return net,opt


def mask_aux(aux,instance,sem,unknown):
    # The four-way instance head cannot label pedestrians, riders or untracked traffic.
    vru=(sem==12)|(sem==13)|(sem==18)|(sem==19)
    other=((sem>=14)&(sem<=17)&(instance==0))|vru
    inst=torch.where(other[:,None],aux[:,:4].detach(),aux[:,:4])
    lamps=torch.where((unknown|vru)[:,None],aux[:,4:8].detach(),aux[:,4:8])
    return torch.cat([inst,lamps,aux[:,8:]],1),instance.masked_fill(vru,0)


def supervised(pred,target):
    rgb,aux,h,grid,valid=pred
    gt,inst,line,bits,sem,unknown=target
    masked,car=mask_aux(aux,inst,sem,unknown)
    return loss((rgb,masked,h,grid,valid),(gt,car,line,bits))


def step_loss(net,batch,targets,is_pair):
    size=2 if is_pair else 4
    with torch.autocast('cuda',torch.bfloat16):
        preds=[net([x[t:t+size] for x in batch]) for t in range(0,4,size)]
    targets=[t.cuda(non_blocking=True) for t in targets]
    terms=torch.stack([supervised(p,[x[j*size:(j+1)*size] for x in targets])
                       for j,p in enumerate(preds)]).mean(0)
    rgb=torch.cat([p[0] for p in preds])
    ss=structure(rgb,targets[0],targets[4])
    lamp,count=terms.new_zeros(()),terms.new_zeros(())
    if is_pair:
        for k in (0,1,2):
            delta,num=paired(rgb,targets[:4],k)
            lamp=lamp+delta
            count=count+num
    return terms[0]+.1*(ss+lamp),terms[1],ss,lamp,count
