"""Bounded correctness and memory probe, no parameter update."""
import sys,time,json
from pathlib import Path
import numpy as np
import torch
from fit import loss,check
from fit_data import Clips,read,pair,to_device
from temporal import Temporal

out=Path(sys.argv[1])
torch.manual_seed(4127)
torch.set_num_threads(2)
rig=read(pair('straight')/'inputs.json')['rig']
net=Temporal(rig).cuda().to(memory_format=torch.channels_last)
data=Clips(read(Path('runs/fit_index01/fit.json')))
# Compare a set of physical points against the reference NumPy equidistant model.
z=torch.tensor([4.,12.],device='cuda')[:,None,None,None].expand(2,1,90,160)
uv,ok=net.surround.project(z)
pts=net.surround.rays.cpu().numpy().transpose(1,2,0)*np.array([4,12])[:,None,None,None]+[-8,0,6]
for i,(_,x,y,h,yaw) in enumerate(rig):
    u,v,w=(pts-[x,-y,h]).transpose(3,0,1,2)
    a=np.deg2rad(yaw)
    f=u*np.cos(a)-v*np.sin(a)
    r=-u*np.sin(a)-v*np.cos(a)
    rho=np.hypot(r,w)
    expected=np.stack([r,-w],-1)*(640/np.pi*np.arctan2(rho,f)/rho)[...,None]
    assert np.max(abs(uv[:,i,0].cpu().numpy()[f>0]*320-expected[f>0]))<.001
durations=[]
for j in range(5):
    start=time.monotonic()
    inp,target=data[j]
    x=to_device(inp)
    if not j:print('prefix',check(net,x),flush=True)
    net.zero_grad(set_to_none=True)
    with torch.autocast('cuda',torch.bfloat16):pred=net(x)
    losses=loss(pred,target)
    losses[0].backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    torch.cuda.synchronize()
    durations.append(time.monotonic()-start)
    del pred,losses
print(json.dumps(dict(steps=durations,allocated=torch.cuda.max_memory_allocated(),
    reserved=torch.cuda.max_memory_reserved(),params=sum(p.numel() for p in net.parameters()))))
