"""Bounded official time-LoRA CARLA smoke adaptation; native full-window supervision."""
import time,traceback,argparse
from g3_gcd_common import *
from g3_gcd_lora import attach_lora
p=argparse.ArgumentParser();p.add_argument('--name',default='g3_gcd_offline_lora');p.add_argument('--steps',type=int,default=60);a=p.parse_args()
out=ROOT/'runs'/a.name;out.mkdir(exist_ok=False);start=time.monotonic()
result={'status':'STARTED','seed':1234,'steps_requested':a.steps,'base':'pardom_direct_rgb','input':'front only','loss':'official StandardDiffusionLoss, mean over full14-frame window','lr':1e-4,'max_internal_seconds':2400}
torch.manual_seed(1234);np.random.seed(1234);torch.cuda.reset_peak_memory_stats()
try:
 model,bundle,cfg,meta=load_model();result.update(attach_lora(model));result['weights_sha256']=meta['output_sha256']
 # Cache frozen encoding, preserving source/target separation and independent maps.
 cache={}
 for name in ['train0','train1','train2','val0']:
  arrays,rows=scene(name)
  for t in [13,27,41,55,63]:
   batch,ids=batch_for(arrays['front'],t,bundle)
   target=torch.from_numpy(arrays['follow'][ids].astype(np.float32).transpose(0,3,1,2)/127.5-1).cuda()
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
    cond=model.conditioner(batch);z=model.encode_first_stage(target)
   extra={k:batch[k] for k in ['num_video_frames','image_only_indicator']}
   cache[(name,t)]=(z.detach().float(),{k:v.detach() for k,v in cond.items()},extra)
   del target,batch,z,cond
 # Frozen encoders/decoder are unused by latent denoising updates.
 model.conditioner.cpu();model.first_stage_model.cpu();model.lpips.cpu();gc.collect();torch.cuda.empty_cache()
 loss_cfg=OmegaConf.load(ROOT/'upstream/gcd/gcd-model/configs/train_pardom_rgb.yaml').model.params.loss_fn_config
 loss_fn=instantiate_from_config(loss_cfg)
 trainable=[p for p in model.parameters() if p.requires_grad]
 optimizer=torch.optim.Adam(trainable,lr=1e-4)
 scaler=torch.amp.GradScaler('cuda',init_scale=128.0)
 result['amp_initial_scale']=128.0
 frozen_versions={n:p._version for n,p in model.named_parameters() if not p.requires_grad}
 before={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
 model.model.train();curve=[];best=float('inf')
 train_keys=[k for k in cache if k[0].startswith('train')]
 for step in range(1,a.steps+1):
  if time.monotonic()-start>2400:raise RuntimeError('Internal 2400s training cutoff reached')
  key=train_keys[(step-1)%len(train_keys)];z,cond,extra=cache[key]
  # Upstream uses reentrant checkpointing: require grad on noisy latent path.
  z=z.detach().requires_grad_(True)
  batch=dict(extra,global_step=step)
  # Match upstream per-frame 10% conditional dropout for the two image embeddings.
  cond={k:(v*torch.bernoulli(torch.full((len(v),)+(1,)*(v.ndim-1),0.9,device=v.device)) if k in ['concat','crossattn'] else v) for k,v in cond.items()}
  optimizer.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.float16):
   losses=loss_fn._forward(model.model,model.denoiser,cond,z,batch);loss=losses.mean()
  assert torch.isfinite(loss)
  scaler.scale(loss).backward();scaler.unscale_(optimizer)
  grads=[p.grad for p in trainable if p.grad is not None]
  assert grads and all(torch.isfinite(g).all() for g in grads)
  norm=torch.nn.utils.clip_grad_norm_(trainable,1.0);assert torch.isfinite(norm) and norm>0
  scaler.step(optimizer);scaler.update()
  assert all(p._version==frozen_versions[n] for n,p in model.named_parameters() if n in frozen_versions)
  row={'step':step,'scene':key[0],'endpoint':key[1],'loss':loss.item(),'grad_norm':norm.item()};curve.append(row)
  if step==1:
   changed=sum(not torch.equal(p,before[n]) for n,p in model.named_parameters() if p.requires_grad)
   assert changed>0
   result['first_step']={'status':'PASS','changed_adapter_tensors':changed,'nonzero_finite_gradients':True,'frozen_parameter_versions_unchanged':True,'elapsed_s':time.monotonic()-start}
   (out/'probe.json').write_text(json.dumps(result,indent=2)+'\n');del before
  if step%20==0 or step==a.steps:
   rng=torch.cuda.get_rng_state();cpu_rng=torch.get_rng_state();torch.manual_seed(4321)
   vals=[]
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
    for k in [k for k in cache if k[0]=='val0']:
     vz,vc,ve=cache[k];vals.append(loss_fn._forward(model.model,model.denoiser,vc,vz,dict(ve,global_step=step)).mean().item())
   torch.cuda.set_rng_state(rng);torch.set_rng_state(cpu_rng);score=float(np.mean(vals));row['val_window_denoising_loss']=score
   if score<best:
    best=score;result['selected_step']=step
    torch.save({n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},out/'adapter.pt')
   (out/'curve.json').write_text(json.dumps(curve,indent=2)+'\n')
   print(json.dumps(row),flush=True)
 result['status']='TRAINING_PASS; image quality NOT_RUN';result['best_val_denoising_loss']=best
 result['adapter_sha256']=hashlib.sha256((out/'adapter.pt').read_bytes()).hexdigest()
except Exception as e:
 result['status']='FAIL';result['error']=repr(e);traceback.print_exc();raise
finally:
 result.update(elapsed_s=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
