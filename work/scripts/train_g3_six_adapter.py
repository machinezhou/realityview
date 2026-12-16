"""Bounded six-view GCD adaptation with fixed CPU/GPU validation noise."""
import argparse,time,traceback
from g3_six_adapter import *
p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--steps',type=int,default=60);p.add_argument('--data',nargs='+',default=['data/carla/g3_smoke_v1']);p.add_argument('--resume');a=p.parse_args()
out=ROOT/'runs'/a.name;out.mkdir(exist_ok=False);start=time.monotonic();torch.manual_seed(1234);np.random.seed(1234)
limits=json.loads((ROOT/'work/configs/resource_limits.json').read_text());deadline=limits['model_experiment_seconds']-180
result={'status':'STARTED','configuration':vars(a),'seed':1234,'optimizer':'Adam','lr':1e-4,'validation_seed':4321,'validation_global_step':0,'max_internal_seconds':deadline,'base_commit':'761569f3d25f9abff448729d85c94ec710f18df2'}
try:
 model,bundle,cfg,meta=load_model();result.update(attach_six(model));result['weights_sha256']=meta['output_sha256'];torch.cuda.reset_peak_memory_stats()
 encoded,hashes=cached_dataset(model,bundle,[ROOT/p for p in a.data]);result['manifest_sha256']=hashes
 model.conditioner.cpu();model.first_stage_model.cpu();model.lpips.cpu();gc.collect();torch.cuda.empty_cache()
 sample=next(iter(encoded.values()));feats,z=window(sample,0)
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):initial=model.six_fusion(feats)
 assert torch.equal(initial['concat'],feats['concat'][0]) and torch.equal(initial['crossattn'],feats['crossattn'][0])
 result['front_initialization_equivalence']='PASS'
 if a.resume:result['resume_sha256']=restore_adapter(model,ROOT/a.resume)
 loss_cfg=OmegaConf.load(ROOT/'upstream/gcd/gcd-model/configs/train_pardom_rgb.yaml').model.params.loss_fn_config;loss_fn=instantiate_from_config(loss_cfg)
 params=[p for p in model.parameters() if p.requires_grad];optimizer=torch.optim.Adam(params,lr=1e-4);scaler=torch.amp.GradScaler('cuda',init_scale=128.)
 versions={n:p._version for n,p in model.named_parameters() if not p.requires_grad}
 before={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
 keys=[(name,i) for name,d in encoded.items() if d['split']=='train' for i in [0,14,28,42,50]]
 vals=[(name,i) for name,d in encoded.items() if d['split']=='val' for i in [0,14,28,42,50]]
 def validate():
  cpu=torch.get_rng_state();gpu=torch.cuda.get_rng_state();torch.manual_seed(4321);scores=[]
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
   for name,i in vals:
    f,z=window(encoded[name],i);c=model.six_fusion(f)
    scores.append(loss_fn._forward(model.model,model.denoiser,c,z,{'num_video_frames':14,'image_only_indicator':torch.zeros(1,14,device='cuda'),'global_step':0}).mean().item())
  torch.set_rng_state(cpu);torch.cuda.set_rng_state(gpu);return float(np.mean(scores))
 torch.manual_seed(1234);np.random.seed(1234)  # Training RNG is independent of feature-cache hits.
 model.model.train();model.six_fusion.train();best=validate();result['initial_validation_loss']=best;stale=0;curve=[]
 save_adapter(model,out/'adapter.pt');result['selected_step']=0
 interval=20 if a.steps<=60 else 100
 for step in range(1,a.steps+1):
  if time.monotonic()-start>deadline:result['stop_reason']='INTERNAL_TIME_LIMIT';break
  name,i=keys[int(torch.randint(len(keys),(1,)))];f,z=window(encoded[name],i);z=z.detach().requires_grad_(True)
  optimizer.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.float16):
   c=model.six_fusion(f)
   c={k:v*torch.bernoulli(torch.full((len(v),)+(1,)*(v.ndim-1),.9,device=v.device)) if k in ['concat','crossattn'] else v for k,v in c.items()}
   loss=loss_fn._forward(model.model,model.denoiser,c,z,{'num_video_frames':14,'image_only_indicator':torch.zeros(1,14,device='cuda'),'global_step':step}).mean()
  assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(optimizer)
  grads=[p.grad for p in params if p.grad is not None];assert grads and all(torch.isfinite(g).all() for g in grads)
  norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm) and norm>0
  scaler.step(optimizer);scaler.update();assert all(p._version==versions[n] for n,p in model.named_parameters() if n in versions)
  curve.append({'step':step,'scene':name,'window_start':i,'loss':loss.item(),'grad_norm':norm.item()})
  if step==1:
   latent_changed=not torch.equal(model.six_fusion.latent.weight[:,4:],before['six_fusion.latent.weight'][:,4:])
   clip_changed=not torch.equal(model.six_fusion.clip.weight[:,1024:],before['six_fusion.clip.weight'][:,1024:])
   assert latent_changed and clip_changed
   result['first_step']={'status':'PASS','nonfront_latent_updated':latent_changed,'nonfront_clip_updated':clip_changed,'frozen_parameters_unchanged':True,'finite_nonzero_gradients':True}
   (out/'probe.json').write_text(json.dumps(result,indent=2)+'\n');del before
  if step%interval==0 or step==a.steps:
   score=validate();curve[-1]['validation_loss']=score
   if score<best or not (out/'adapter.pt').exists():
    best=score;stale=0;result['selected_step']=step;save_adapter(model,out/'adapter.pt')
   else:stale+=1
   (out/'curve.json').write_text(json.dumps(curve,indent=2)+'\n');print(json.dumps(curve[-1]),flush=True)
   if a.steps>60 and step>=400 and stale>=4:result['stop_reason']='VALIDATION_PLATEAU';break
 result['steps_completed']=len(curve);result.setdefault('stop_reason','STEP_BUDGET')
 result['last_adapter_sha256']=save_adapter(model,out/'last_adapter.pt');result['adapter_sha256']=restore_adapter(model,out/'adapter.pt');result['best_validation_loss']=best
 result['status']='TRAINING_PASS; standalone loaded inference required';result['curve_points']=len(curve)
except Exception as e:result['status']='FAIL';result['error']=repr(e);traceback.print_exc();raise
finally:
 result.update(elapsed_s=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
