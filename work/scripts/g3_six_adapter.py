"""Six-view conditioning extension; original GCD denoiser and time axis retained."""
from g3_gcd_common import *
from g3_gcd_lora import attach_lora
from torch import nn
VIEWS=['front','front_right','rear_right','rear','rear_left','front_left']
class SixViewFusion(nn.Module):
 def __init__(self):
  super().__init__();self.latent=nn.Conv2d(24,4,1,bias=False);self.clip=nn.Linear(6144,1024,bias=False)
  nn.init.zeros_(self.latent.weight);nn.init.zeros_(self.clip.weight)
 def forward(self,features):
  # Feature dictionaries hold [views, frames, ...], never target pixels.
  lat=features['concat'];clip=features['crossattn']
  assert lat.shape[0]==clip.shape[0]==6 and lat.shape[2]==4
  fused_lat=lat[0]+self.latent(torch.cat(list(lat),dim=1))
  fused_clip=clip[0]+self.clip(torch.cat(list(clip),dim=-1))
  return {'concat':fused_lat,'crossattn':fused_clip,'vector':features['vector']}

def attach_six(model):
 info=attach_lora(model);model.six_fusion=SixViewFusion().cuda().float()
 info['fusion_parameters']=sum(p.numel() for p in model.six_fusion.parameters());info['combined_trainable_parameters']=info['trainable_parameters']+info['fusion_parameters'];return info

def save_adapter(model,path):
 state={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad};torch.save(state,path)
 return hashlib.sha256(path.read_bytes()).hexdigest()

def restore_adapter(model,path):
 state=torch.load(path,map_location='cuda',weights_only=True)
 expected={n for n,p in model.named_parameters() if p.requires_grad}
 assert set(state)==expected
 model.load_state_dict(state,strict=False)
 return hashlib.sha256(path.read_bytes()).hexdigest()

def load_rgb(root,rows,key):
 images=[]
 for r in rows:
  p=root/r['files'][key];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'][key]
  images.append(np.array(Image.open(p).convert('RGB')))
 return np.stack(images)

def condition_batch(rgb, view_index, block_start, bundle):
 torch.manual_seed(1234+view_index+block_start)
 x=rgb.astype(np.float32).transpose(0,3,1,2)/255
 batch=eval_utils.construct_batch(x,0,0,0,len(x),10,127,.02,False,bundle,'cuda')
 batch.pop('jpg',None)
 return batch

def encode_inputs(model,bundle,root,rows,start,end,mode='six'):
 # Replay the cache's absolute 14-frame blocks. At a partial block, pad
 # unseen pixels and discard their features (both encoders are per-frame).
 features={k:[] for k in ['concat','crossattn']}
 for vi,view in enumerate(VIEWS):
  rgb=load_rgb(root,rows[start:end],'front' if mode=='front_repeat' else view)
  chunks=[]
  for block in range(start//14*14,end,14):
   lo=max(block,start);hi=min(block+14,end)
   padded=np.zeros((min(14,len(rows)-block),*rgb.shape[1:]),dtype=rgb.dtype)
   padded[lo-block:hi-block]=rgb[lo-start:hi-start]
   batch=condition_batch(padded,vi,block,bundle)
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
    c=model.conditioner(batch)
   chunks.append({k:v[lo-block:hi-block].detach().cpu() for k,v in c.items()})
  for key in features:features[key].append(torch.cat([c[key] for c in chunks]))
  if vi==0:vector=torch.cat([c['vector'] for c in chunks])
 features={k:torch.stack(v) for k,v in features.items()}
 features['vector']=vector
 return features

def encode_scene(model,bundle,root,rows):
 features=encode_inputs(model,bundle,root,rows,0,len(rows))
 target=load_rgb(root,rows,'follow');zs=[]
 for start in range(0,len(target),14):
  x=torch.from_numpy(target[start:start+14].astype(np.float32).transpose(0,3,1,2)/127.5-1).cuda()
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):zs.append(model.encode_first_stage(x).float().cpu())
 return {'features':features,'target_latent':torch.cat(zs),'split':rows[0]['split'],'scene':rows[0]['scene']}

def cached_dataset(model,bundle,roots,include_test=False):
 result={};manifest_hashes={}
 for root in roots:
  mpath=root/'manifest.json';mhash=hashlib.sha256(mpath.read_bytes()).hexdigest();manifest_hashes[str(root.relative_to(ROOT))]=mhash
  m=json.loads(mpath.read_text());cache=ROOT/'data/carla/encoded_gcd_six'/mhash[:16];cache.mkdir(parents=True,exist_ok=True)
  for name in dict.fromkeys(r['scene'] for r in m['frames']):
   rows=[r for r in m['frames'] if r['scene']==name]
   if rows[0]['split']=='test' and not include_test:continue
   assert name not in result
   path=cache/f'{name}.pt'
   if not path.exists():
    encoded=encode_scene(model,bundle,root,rows);torch.save(encoded,path)
   else:encoded=torch.load(path,map_location='cpu',weights_only=True)
   result[name]=encoded
 return result,manifest_hashes

def window(encoded,start):
 feats={k:(v[:,start:start+14] if k!='vector' else v[start:start+14]).cuda() for k,v in encoded['features'].items()}
 z=encoded['target_latent'][start:start+14].cuda().float()
 return feats,z

def sample_six(model,bundle,root,rows,start,mode='six'):
 # Only input RGB is read here; Follow is absent even from the feature loader.
 indices=rows[start:start+14];assert len(indices)==14
 # Preserve the original sampler RNG independently of encoder chunking.
 front_batch=condition_batch(load_rgb(root,indices,'front'),0,0,bundle)
 noise_state=torch.cuda.get_rng_state()
 inputs=encode_inputs(model,bundle,root,rows,start,start+14,mode)
 features={k:v.cuda() for k,v in inputs.items()}
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):c=model.six_fusion(features)
 uc={k:torch.zeros_like(v) if k in ['concat','crossattn'] else v for k,v in c.items()}
 original=model.conditioner.get_unconditional_conditioning
 try:
  model.conditioner.get_unconditional_conditioning=lambda *args,**kwargs:(c,uc)
  torch.cuda.set_rng_state(noise_state)
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):out=model.sample_video(front_batch,enter_ema=False)['sampled_video']
 finally:model.conditioner.get_unconditional_conditioning=original
 assert torch.isfinite(out).all()
 return (out.permute(0,2,3,1).float().cpu().numpy()*255).round().clip(0,255).astype('uint8')
