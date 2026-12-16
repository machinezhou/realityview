"""Bounded six-view GCD adaptation with fixed CPU/GPU validation noise."""
import argparse,time,traceback
from g3_controlled_v2 import *
p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--growth',choices=['A','B']);p.add_argument('--scale',choices=['small','large']);a=p.parse_args();arm=next(x for x in CONFIG['arms'] if x['name']==a.arm);a.name='g3_v2_'+a.arm;a.steps=CONFIG['training_steps'];a.data=CONFIG['data']
if a.growth:
 assert a.arm=='six'
 a.name='growth_'+a.growth
 a.data=[*a.data,'data/carla/g3_growth']
if a.scale:
 assert not a.growth and a.arm=='six'
 scale=json.loads((ROOT/'work/configs/g3_scale.json').read_text())
 a.name='scale_'+a.scale
 a.steps=scale['control_steps' if a.scale=='small' else 'max_steps']
 a.data=([*a.data,'data/carla/g3_growth'] if a.scale=='small' else [])+[scale['output']]
out=ROOT/'runs'/a.name;out.mkdir(exist_ok=False);start=time.monotonic();torch.manual_seed(1234);np.random.seed(1234)
limits=json.loads((ROOT/'work/configs/resource_limits.json').read_text());deadline=limits['model_experiment_seconds']-180
result={'status':'STARTED','configuration':vars(a),'seed':1234,'optimizer':'Adam','lr':arm.get('learning_rate',CONFIG['learning_rate']),'validation_seed':4321,'validation_global_step':0,'max_internal_seconds':deadline,'base_commit':'761569f3d25f9abff448729d85c94ec710f18df2'}
try:
 model,bundle,cfg,meta=load_model();old,info=setup(model,arm);result.update(info);result['weights_sha256']=meta['output_sha256'];torch.cuda.reset_peak_memory_stats()
 encoded,hashes=cached_dataset(model,bundle,[ROOT/p for p in a.data]);result['manifest_sha256']=hashes
 if a.growth:
  frozen=json.loads((ROOT/'reports/g3_growth/data.json').read_text())
  assert frozen['status']=='PASS' and hashes==frozen['manifests']
  if a.growth=='A':
   encoded={k:v for k,v in encoded.items() if k not in frozen['routes'] or v['split']=='val'}
  assert all(d['split'] in ('train','val') for d in encoded.values())
 if a.scale:
  freeze=json.loads((ROOT/'reports/g3_scale/freeze.json').read_text())
  assert hashes[scale['output']]==freeze['manifest']
  if a.scale=='small':
   encoded={k:v for k,v in encoded.items() if (k in freeze['routes'])==(v['split']=='val')}
  assert all(d['split'] in ('train','val') for d in encoded.values())
 model.conditioner.cpu();model.first_stage_model.cpu();model.lpips.cpu();gc.collect();torch.cuda.empty_cache()
 sample=next(iter(encoded.values()));feats,z=window(sample,0)
 result['interface_checks']=check_interfaces(model,old,feats);del old
 loss_cfg=OmegaConf.load(ROOT/'upstream/gcd/gcd-model/configs/train_pardom_rgb.yaml').model.params.loss_fn_config;loss_fn=instantiate_from_config(loss_cfg)
 params=[p for p in model.parameters() if p.requires_grad];optimizer=torch.optim.Adam(params,lr=result['lr']);scaler=torch.amp.GradScaler('cuda',init_scale=128.)
 versions={n:p._version for n,p in model.named_parameters() if not p.requires_grad}
 before={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
 keys=[(name,i) for name,d in encoded.items() if d['split']=='train' for i in [0,14,28,42,50]]
 vals=[(name,i) for name,d in encoded.items() if d['split']=='val' for i in [0,14,28,42,50]]
 if a.growth or a.scale:
  if a.scale:assert len(vals)==100 and len(keys)==(180 if a.scale=='small' else 900)
  else:assert len(vals)==25 and len(keys)==(90 if a.growth=='A' else 180)
  result['validation_scenes']=list(dict.fromkeys(n for n,i in vals))
  result['per_scene_loss']=[]
 def validate():
  cpu=torch.get_rng_state();gpu=torch.cuda.get_rng_state();torch.manual_seed(4321);scores=[]
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
   for name,i in vals:
    f,z=window(encoded[name],i);c=model.six_fusion(f)
    scores.append(loss_fn._forward(model.model,model.denoiser,c,z,{'num_video_frames':14,'image_only_indicator':torch.zeros(1,14,device='cuda'),'global_step':0}).mean().item())
  if a.growth or a.scale:result['per_scene_loss'].append(np.mean(np.reshape(scores,(-1,5)),axis=1).tolist())
  torch.set_rng_state(cpu);torch.cuda.set_rng_state(gpu);return float(np.mean(scores))
 torch.manual_seed(1234);np.random.seed(1234)  # Training RNG is independent of feature-cache hits.
 model.model.train();model.six_fusion.train();best=validate();result['initial_validation_loss']=best;stale=0;curve=[]
 if arm.get('spatial') or a.arm=='low_lr':
  control=json.loads((ROOT/'reports/g3_controlled_v2/g3_v2_six/result.json').read_text())
  assert abs(best-control['initial_validation_loss'])<1e-5
 save_adapter(model,out/'adapter.pt');result['selected_step']=0
 interval=CONFIG['validation_interval'];schedule=np.random.RandomState(CONFIG['seed']).randint(len(keys),size=a.steps).tolist();result['window_schedule_sha256']=hashlib.sha256(json.dumps(schedule).encode()).hexdigest()
 if a.growth or a.scale:
  if a.scale:interval=scale['interval']
  # One shared shuffled window order per cycle, independent balanced scene permutations.
  rng=np.random.RandomState(CONFIG['seed'])
  count=len(keys)//5
  windows=np.concatenate([rng.permutation(5) for _ in range(a.steps//5)])
  if a.scale:rng=np.random.RandomState(CONFIG['seed']+1)
  scenes=np.concatenate([rng.permutation(count) for _ in range(a.steps//count)])
  schedule=(5*scenes+windows).tolist()
  result['window_schedule_sha256']=hashlib.sha256(windows.tobytes()).hexdigest()
  (out/'schedule.json').write_text(json.dumps([keys[j] for j in schedule])+'\n')
 for step in range(1,a.steps+1):
  if time.monotonic()-start>deadline:result['stop_reason']='INTERNAL_TIME_LIMIT';break
  name,i=keys[schedule[step-1]];f,z=window(encoded[name],i);z=z.detach().requires_grad_(True)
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
   changed=any(not torch.equal(p,before[n]) for n,p in model.named_parameters() if p.requires_grad)
   assert changed
   result['first_step']={'status':'PASS','trainable_parameters_updated':True,'frozen_parameters_unchanged':True,'finite_nonzero_gradients':True}
   if arm.get('spatial'):
    updated=[n for n,p in model.named_parameters() if '.transformer_blocks.' in n and 'time' not in n and 'lora_B' in n and not torch.equal(p,before[n])]
    assert len(updated)==len(info['spatial_targets'])
    result['first_step']['updated_spatial_projections']=len(updated)
   if arm['crossview']:
    assert not torch.equal(model.six_fusion.crossview.output.weight,before['six_fusion.crossview.output.weight'])
    result['first_step']['crossview_output_updated']=True
   (out/'probe.json').write_text(json.dumps(result,indent=2)+'\n');del before
  if step%interval==0 or step==a.steps:
   score=validate();curve[-1]['validation_loss']=score
   if score<best or not (out/'adapter.pt').exists():
    best=score;stale=0;result['selected_step']=step;save_adapter(model,out/'adapter.pt')
   else:stale+=1
   (out/'curve.json').write_text(json.dumps(curve,indent=2)+'\n');print(json.dumps(curve[-1]),flush=True)
   if a.scale:
    if step==scale['control_steps']:
     result['matched_sha256']=save_adapter(model,out/'matched.pt')
     result['matched_selected_step']=result['selected_step']
    if step>=scale['min_steps'] and stale>=scale['patience']:
     result['stop_reason']='VALIDATION_PLATEAU'
     break
 result['steps_completed']=len(curve);result.setdefault('stop_reason','STEP_BUDGET')
 result['last_adapter_sha256']=save_adapter(model,out/'last_adapter.pt');result['adapter_sha256']=restore_adapter(model,out/'adapter.pt');result['best_validation_loss']=best
 result['status']='TRAINING_PASS; standalone loaded inference required';result['curve_points']=len(curve);result['equal_step_budget_pass']=len(curve)==CONFIG['training_steps']
except Exception as e:result['status']='FAIL';result['error']=repr(e);traceback.print_exc();raise
finally:
 result.update(elapsed_s=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
