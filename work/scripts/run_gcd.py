"""Bounded callers use this fixed 14-frame GCD probe; --inspect uses meta tensors."""
import argparse, gc, hashlib, json, os
from pathlib import Path
import sys, time
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--inspect',action='store_true');p.add_argument('--windows',type=int,default=1);p.add_argument('--variant',choices=['gradual','direct'],default='gradual');p.add_argument('--fp32-weights',action='store_true');p.add_argument('--input',default='upstream/gcd/eval/gradio_examples/pd_scn00506.mp4');p.add_argument('--name',default='gcd_official_14');p.add_argument('--seed',type=int,default=1234);p.add_argument('--stride',type=int,default=1);p.add_argument('--fps-id',type=int,default=10);p.add_argument('--history-constraint',action='store_true');a=p.parse_args()
assert 1<=a.windows<=10
if a.windows>1:assert a.variant=='direct', 'Do not stitch repeated gradual camera ramps'
if a.history_constraint:assert a.variant=='direct' and a.windows==6
total_frames=14+10*(a.windows-1)
sys.path[:0]=[str(ROOT/'upstream/gcd/gcd-model'),str(ROOT/'upstream/gcd/gcd-model/scripts')]
import torch, numpy as np, cv2
import imageio.v2 as imageio
from omegaconf import OmegaConf
from sgm.util import instantiate_from_config
import eval_utils
cfg=OmegaConf.load(ROOT/'upstream/gcd/gcd-model/configs/infer_pardom.yaml')
q=cfg.model.params;q.ckpt_path=None;q.use_ema=False;q.ckpt_has_ema=False;q.load_loss_pretrained=False
q.network_config.params.spatial_transformer_attn_type='softmax'
clip=q.conditioner_config.params.emb_models[0].params.open_clip_embedding_config.params
clip.version=None;clip.init_device='meta' if a.inspect else 'cpu'
q.conditioner_config.params.emb_models[3].params.encoder_config.params.ddconfig.attn_type='vanilla'
q.first_stage_config.params.decoder_config.params.attn_type='vanilla'
q.en_and_decode_n_samples_a_time=14;q.disable_first_stage_autocast=False
q.sampler_config.params.device='cuda';q.sampler_config.params.num_steps=25
q.sampler_config.params.guider_config.params.num_frames=14
q.sampler_config.params.guider_config.params.max_scale=1.5
q.sampler_config.params.guider_config.params.min_scale=1.0
train=OmegaConf.load(ROOT/f'upstream/gcd/pretrained/pardom_{a.variant}_rgb.yaml')
assert train.data.params.camera_control=='none'
if a.inspect:
 with torch.device('meta'):model=instantiate_from_config(cfg.model).eval()
 manifest_path=ROOT/f'work/tmp/gcd-{a.variant}-state-manifest.json'
 if not manifest_path.exists() and a.variant=='gradual':manifest_path=ROOT/'work/tmp/gcd-state-manifest.json'
 manifest=json.loads(manifest_path.read_text())
 expected=model.state_dict();missing=sorted(set(expected)-set(manifest));unexpected=sorted(set(manifest)-set(expected))
 mismatch=[k for k in set(expected)&set(manifest) if list(expected[k].shape)!=manifest[k]['size']]
 result={'mode':'metadata-only, no learned inference','torch':torch.__version__,'missing':missing,'unexpected':unexpected,'shape_mismatch':mismatch,'tensors':len(expected)}
 (ROOT/('reports/gcd' if a.variant=='gradual' else 'reports/gcd_direct')/'model_structure.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));assert not(missing or unexpected or mismatch)
 raise SystemExit(0)
out=ROOT/'runs'/a.name;out.mkdir(exist_ok=False)
weights=ROOT/f'data/models/gcd/pardom_{a.variant}_rgb_state.pt'
meta=json.loads((ROOT/('reports/gcd' if a.variant=='gradual' else 'reports/gcd_direct')/'weight_manifest.json').read_text());assert meta.get('complete') and meta.get('all_storage_crc_verified')
assert weights.stat().st_size==meta['output_bytes']
torch.manual_seed(a.seed);np.random.seed(a.seed);torch.cuda.reset_peak_memory_stats();start=time.monotonic()
model=instantiate_from_config(cfg.model).eval()
sd=torch.load(weights,map_location='cpu',weights_only=True,mmap=True)['state_dict']
model.load_state_dict(sd,strict=True);del sd
model=model.to(device='cuda',dtype=torch.float32 if a.fp32_weights else torch.float16);gc.collect()
input_path=ROOT/a.input
frames=[];indices=[i*a.stride for i in range(total_frames)];input_files=[];timestamps=[]
if input_path.is_dir():
 files=sorted(input_path.glob('*.jpg'))
 for i in indices:
  path=files[i];frame=cv2.imread(str(path));assert frame is not None
  frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));input_files.append(str(path.relative_to(ROOT)))
  timestamps.append(int(path.stem))
 srcfps=1e9/np.median(np.diff([int(x.stem) for x in files[:28]]))
else:
 cap=cv2.VideoCapture(str(input_path));srcfps=cap.get(cv2.CAP_PROP_FPS)
 for i in indices:
  cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,frame=cap.read()
  if not ok:raise RuntimeError(f'missing input frame {i}')
  frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
 cap.release();input_files=[a.input]
input_hashes={x:hashlib.sha256((ROOT/x).read_bytes()).hexdigest() for x in input_files}

video=eval_utils.common.resize_video(np.asarray(frames),256,384).astype(np.float32)/255
bundle=eval_utils.expand_model_bundle([model,train,cfg,'cuda',f'pardom_{a.variant}_rgb'],train,False)
def write_video(name,arr):
 imageio.mimwrite(out/f'{name}.mp4',arr,fps=a.fps_id,codec='libx264',pixelformat='yuv420p',quality=8)
window_outputs=[];window_info=[]
if a.history_constraint:
 from gcd_history import HistoryProjection
 history_projection=HistoryProjection(model.sampler)
 previous_z=None
if a.windows>1:
 generator=torch.Generator(device='cuda').manual_seed(a.seed)
 global_latent=torch.randn((total_frames,4,32,48),generator=generator,device='cuda')
 global_cond=torch.randn((total_frames,3,256,384),generator=generator,device='cuda')
for w in range(a.windows):
 begin=w*10;window=video[begin:begin+14];wstart=time.monotonic()
 batch=eval_utils.construct_batch(window.transpose(0,3,1,2),0,0,0,14,a.fps_id,127,.02,False,bundle,'cuda')
 batch.pop('jpg',None)
 extra={}
 if a.windows>1:
  batch['cond_frames']=batch['cond_frames_without_noise']+global_cond[begin:begin+14]*.02
  extra['initial_noise']=global_latent[begin:begin+14]
 if a.history_constraint and w>0:history_projection.set_history(previous_z[-4:],global_latent[begin:begin+4])
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,cache_enabled=not a.fp32_weights):
  sampled=model.sample_video(batch,enter_ema=False,**extra)
  result=sampled['sampled_video']
  if a.history_constraint:
   current_z=sampled['sampled_z'].detach()
   if w>0:
    assert history_projection.calls==25
    assert torch.equal(current_z[:4],previous_z[-4:])
   previous_z=current_z.clone()
   torch.save(previous_z.cpu(),out/f'window_{w:02d}_latents.pt')
  del sampled
 assert torch.isfinite(result).all() and tuple(result.shape)==(14,3,256,384)
 rendered=result.permute(0,2,3,1).float().cpu().numpy()*255
 window_outputs.append(rendered)
 if a.windows>1:write_video(f'window_{w:02d}',rendered.round().clip(0,255).astype('uint8'))
 window_info.append({'window':w,'start_frame':begin,'end_frame_inclusive':begin+13,'elapsed_s':time.monotonic()-wstart})
 print(f'Completed window {w+1}/{a.windows}',flush=True)
 del result,batch
raw=np.zeros((total_frames,256,384,3),dtype=np.float32)
blend=np.zeros_like(raw);weight=np.zeros((total_frames,1,1,1),dtype=np.float32)
for w,arr in enumerate(window_outputs):
 begin=w*10;lo=0 if w==0 else 2;hi=14 if w==a.windows-1 else 12
 raw[begin+lo:begin+hi]=arr[lo:hi]
 coeff=np.ones((14,1,1,1),dtype=np.float32)
 if w>0:coeff[:4,0,0,0]=np.arange(1,5)/5
 if w<a.windows-1:coeff[-4:,0,0,0]=np.arange(4,0,-1)/5
 blend[begin:begin+14]+=arr*coeff;weight[begin:begin+14]+=coeff
assert (weight>0).all();blend/=weight
raw=raw.round().clip(0,255).astype('uint8');blend=blend.round().clip(0,255).astype('uint8')
input_u8=np.rint(video*255).astype('uint8')
write_video('input',input_u8);write_video('output',raw);write_video('comparison',np.concatenate([input_u8,raw],axis=2))
if a.windows>1:
 if not a.history_constraint:
  write_video('output_blended',blend);write_video('comparison_blended',np.concatenate([input_u8,blend],axis=2))
 seams=[w*10+2 for w in range(1,a.windows)]
 transition=np.abs(raw[1:].astype(float)-raw[:-1].astype(float)).mean(axis=(1,2,3))
 (out/'window_review.json').write_text(json.dumps({'method':'14-frame windows, step 10, overlap 4; shared noise per global frame; raw midpoint cuts' + ('; history latent projection; no postprocessing blend' if a.history_constraint else '; separately saved linear overlap blend'),'seam_frame_indices':seams,'raw_seam_mean_abs_difference':[float(transition[i-1]) for i in seams],'raw_all_transition_median':float(np.median(transition)),'overlap_pair_mae':[float(np.abs(window_outputs[w-1][-4:]-window_outputs[w][:4]).mean()) for w in range(1,a.windows)],'warning':'Pixel differences include real motion; neither spatial accuracy nor a GT metric.'},indent=2)+'\n')

OmegaConf.save(cfg,out/'config.yaml')
info={'history_constraint':a.history_constraint,'history_method':'Euler EDM known latent projection: previous last4 + sigma * shared noise' if a.history_constraint else None,'variant':a.variant,'input':a.input,'input_indices':indices,'input_sha256':input_hashes,'timestamps_ns':timestamps,'crop':'center crop to 3:2 then bilinear resize','original_shape':list(frames[0].shape),'source_fps':srcfps,'fps_id':a.fps_id,'frames':total_frames,'window_frames':14,'window_runs':window_info,'resolution':[384,256],'seed':a.seed,'steps':25,'dtype':'float32 parameters / float16 autocast without cache' if a.fp32_weights else 'float16 parameters and autocast','attention':'upstream torch SDPA','ema':False,'decode_chunk':14,'elapsed_s':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'weights_sha256':meta['output_sha256']}
(out/'result.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info))
