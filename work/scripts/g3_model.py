"""Causal RGB-only smoke model; all spatial mixing is learned."""
import torch
from torch import nn
class RGBModel(nn.Module):
 def __init__(self, views):
  super().__init__();enc=[];c=views*6
  for k in [24,32,48,64,96,128]:enc += [nn.Conv2d(c,k,3,2,1),nn.GroupNorm(8,k),nn.SiLU()];c=k
  self.encoder=nn.Sequential(*enc);self.bottleneck=nn.Sequential(nn.Flatten(),nn.Linear(3072,256),nn.SiLU(),nn.Linear(256,3072),nn.SiLU());dec=[]
  for k in [96,64,48,32,24,16]:dec += [nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),nn.Conv2d(c,k,3,1,1),nn.GroupNorm(8,k),nn.SiLU()];c=k
  self.decoder=nn.Sequential(*dec,nn.Conv2d(c,3,3,1,1),nn.Sigmoid())
 def forward(self,x):return self.decoder(self.bottleneck(self.encoder(x)).reshape(-1,128,4,6))

def causal_pair(x, t):
 ids=torch.as_tensor(t,dtype=torch.long)
 assert bool(((ids>=0)&(ids<len(x))).all())
 return torch.cat([x[(ids-1).clamp(min=0)],x[ids]],dim=1)
