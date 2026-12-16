"""Matched camera-availability controls and a zero-residual attention condition branch."""
from g3_six_adapter import *
import torch.nn.functional as F
CONFIG=json.loads((ROOT/'work/configs/g3_controlled_v2.json').read_text())

six = next(a for a in CONFIG['arms'] if a['name']=='six')
CONFIG['arms'].append(dict(six, name='low_lr', learning_rate=1e-5))

class CameraCrossAttention(nn.Module):
 def __init__(self):
  super().__init__();d=64
  self.query=nn.Linear(4,d);self.key_value=nn.Linear(4,d)
  self.camera=nn.Sequential(nn.Linear(6,d),nn.SiLU(),nn.Linear(d,d))
  self.position=nn.Parameter(torch.zeros(24,d));nn.init.normal_(self.position,std=.02)
  self.norm_q=nn.LayerNorm(d);self.norm_k=nn.LayerNorm(d)
  self.attention=nn.MultiheadAttention(d,4,batch_first=True,dropout=0.)
  self.output=nn.Linear(d,4);nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
  self.camera_disabled=False;self.camera_permuted=False
 def forward(self,query,latents,views):
  # Temporal frames form independent batches; no camera/time axis interchange.
  v,t,c,h,w=latents.shape
  tokens=F.adaptive_avg_pool2d(latents.reshape(v*t,c,h,w),(4,6)).reshape(v,t,c,24).permute(1,0,3,2)
  ids=torch.eye(6,device=query.device,dtype=query.dtype)
  if self.camera_permuted:ids=ids.roll(1,0)
  cams=self.camera(ids)
  if self.camera_disabled:cams=cams*0
  kv=self.key_value(tokens)+cams[None,:,None,:]+self.position[None,None,:,:]
  kv=kv[:,views].flatten(1,2);q=self.query(query.flatten(2).transpose(1,2))
  z=self.attention(self.norm_q(q),self.norm_k(kv),self.norm_k(kv),need_weights=False)[0]
  return self.output(z).transpose(1,2).reshape(t,4,h,w)

class ControlledFusion(SixViewFusion):
 def __init__(self,views,crossview):
  super().__init__();self.views=views;self.crossview=CameraCrossAttention() if crossview else None
 def forward(self,features):
  f=dict(features)
  for key in ['concat','crossattn']:
   mask=torch.zeros(6,device=f[key].device,dtype=f[key].dtype);mask[self.views]=1
   f[key]=f[key]*mask.reshape((6,)+(1,)*(f[key].ndim-1))
  out=super().forward(f)
  if self.crossview is not None:out['concat']=out['concat']+self.crossview(out['concat'],f['concat'],self.views)
  return out

def setup(model,arm):
 info=attach_six(model);base=ROOT/CONFIG['baseline'];assert hashlib.sha256(base.read_bytes()).hexdigest()==CONFIG['baseline_sha256']
 restore_adapter(model,base);old=model.six_fusion
 model.six_fusion=ControlledFusion(arm['views'],arm['crossview']).cuda().float()
 missing,unexpected=model.six_fusion.load_state_dict(old.state_dict(),strict=False)
 assert not unexpected and all(x.startswith('crossview.') for x in missing)
 if arm.get('spatial'):
  from peft.tuners.lora.layer import Linear
  from peft import LoraConfig
  net=model.model.diffusion_model
  targets=[(n,m) for n,m in net.named_modules() if '.transformer_blocks.' in n
           and 'time' not in n and n.endswith(('.attn1.to_q','.attn1.to_v')) and isinstance(m,nn.Linear)]
  assert targets
  for n,m in targets:
   parent,key=n.rsplit('.',1)
   layer=Linear(m,'default',LoraConfig(r=16,lora_alpha=1,lora_dropout=0.),r=16,lora_alpha=1)
   for k,v in layer.named_parameters():
    if 'lora_' in k:
     v.data=v.data.float()
     v.requires_grad_(True)
    else:assert not v.requires_grad
   assert torch.count_nonzero(layer.lora_B['default'].weight)==0
   setattr(net.get_submodule(parent),key,layer)
  info['spatial_targets']=[n for n,m in targets]
 info.update(arm=arm,baseline_sha256=CONFIG['baseline_sha256'],combined_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
 return old,info

def check_interfaces(model,old,features):
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
  actual=model.six_fusion(features);expected=old(features)
  if len(model.six_fusion.views)==6:assert all(torch.equal(actual[k],expected[k]) for k in actual)
  changed={k:v.clone() for k,v in features.items()}
  missing=[v for v in range(6) if v not in model.six_fusion.views]
  for key in ['concat','crossattn']:changed[key][missing]=7.5
  result=model.six_fusion(changed)
  assert all(torch.equal(actual[k],result[k]) for k in actual)
 return {'six_initial_equivalence':'PASS' if len(model.six_fusion.views)==6 else 'NOT_APPLICABLE','missing_view_isolation':'PASS','active_views':model.six_fusion.views}
