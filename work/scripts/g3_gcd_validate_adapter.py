"""Fixed CPU+GPU noise comparison of selected adapter vs untouched pretrained model."""
import time
from g3_gcd_common import *
from g3_gcd_lora import attach_lora
from peft.tuners.lora.layer import Linear
start=time.monotonic();out=ROOT/'runs/g3_gcd_fixed_validation';out.mkdir(exist_ok=False)
torch.manual_seed(1234);model,bundle,cfg,meta=load_model();attach_lora(model)
state=torch.load(ROOT/'runs/g3_gcd_offline_lora/adapter.pt',map_location='cuda',weights_only=True)
assert set(state)=={n for n,p in model.named_parameters() if p.requires_grad}
model.load_state_dict(state,strict=False);model.eval()
a,rows=scene('val0');cache=[]
for t in [13,27,41,55,63]:
 batch,ids=batch_for(a['front'],t,bundle)
 target=torch.from_numpy(a['follow'][ids].astype(np.float32).transpose(0,3,1,2)/127.5-1).cuda()
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
  c=model.conditioner(batch);z=model.encode_first_stage(target).float()
 cache.append((z,c,{k:batch[k] for k in ['num_video_frames','image_only_indicator']}))
 del target,batch
model.conditioner.cpu();model.first_stage_model.cpu();model.lpips.cpu();torch.cuda.empty_cache()
loss_cfg=OmegaConf.load(ROOT/'upstream/gcd/gcd-model/configs/train_pardom_rgb.yaml').model.params.loss_fn_config
loss=instantiate_from_config(loss_cfg);results={}
for mode in ['zero_shot','selected_adapter']:
 for layer in model.modules():
  if isinstance(layer,Linear):layer.enable_adapters(mode=='selected_adapter')
 torch.manual_seed(4321);np.random.seed(4321);values=[]
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
  for z,c,extra in cache:
   values.append(float(loss._forward(model.model,model.denoiser,c,z,dict(extra,global_step=0)).mean()))
 results[mode]={'per_window':values,'mean':float(np.mean(values))}
(out/'result.json').write_text(json.dumps({'status':'PASS','split':'val0 only','seed_cpu_gpu':4321,'global_step_for_both':0,'results':results,'elapsed_s':time.monotonic()-start,'note':'Post-hoc audit of the already selected step20, not re-selection; test split not used.'},indent=2)+'\n')
