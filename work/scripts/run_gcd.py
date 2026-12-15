"""Bounded callers use this fixed 14-frame GCD probe; --inspect uses meta tensors."""
import argparse, gc, hashlib, json, os
from pathlib import Path
import sys, time
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--inspect',action='store_true');p.add_argument('--fp32-weights',action='store_true');p.add_argument('--input',default='upstream/gcd/eval/gradio_examples/pd_scn00506.mp4');p.add_argument('--name',default='gcd_official_14');p.add_argument('--seed',type=int,default=1234);p.add_argument('--stride',type=int,default=1);p.add_argument('--fps-id',type=int,default=10);a=p.parse_args()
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
train=OmegaConf.load(ROOT/'upstream/gcd/pretrained/pardom_gradual_rgb.yaml')
assert train.data.params.camera_control=='none'
if a.inspect:
 with torch.device('meta'):model=instantiate_from_config(cfg.model).eval()
 manifest=json.loads((ROOT/'work/tmp/gcd-state-manifest.json').read_text())
 expected=model.state_dict();missing=sorted(set(expected)-set(manifest));unexpected=sorted(set(manifest)-set(expected))
 mismatch=[k for k in set(expected)&set(manifest) if list(expected[k].shape)!=manifest[k]['size']]
 result={'mode':'metadata-only, no learned inference','torch':torch.__version__,'missing':missing,'unexpected':unexpected,'shape_mismatch':mismatch,'tensors':len(expected)}
 (ROOT/'reports/gcd/model_structure.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));assert not(missing or unexpected or mismatch)
 raise SystemExit(0)
out=ROOT/'runs'/a.name;out.mkdir(exist_ok=False)
weights=ROOT/'data/models/gcd/pardom_gradual_rgb_state.pt'
meta=json.loads((ROOT/'reports/gcd/weight_manifest.json').read_text());assert meta.get('complete') and meta.get('all_storage_crc_verified')
assert weights.stat().st_size==meta['output_bytes']
torch.manual_seed(a.seed);np.random.seed(a.seed);torch.cuda.reset_peak_memory_stats();start=time.monotonic()
model=instantiate_from_config(cfg.model).eval()
sd=torch.load(weights,map_location='cpu',weights_only=True,mmap=True)['state_dict']
model.load_state_dict(sd,strict=True);del sd
model=model.to(device='cuda',dtype=torch.float32 if a.fp32_weights else torch.float16);gc.collect()
input_path=ROOT/a.input
frames=[];indices=[i*a.stride for i in range(14)];input_files=[];timestamps=[]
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
bundle=eval_utils.expand_model_bundle([model,train,cfg,'cuda','pardom_gradual_rgb'],train,False)
batch=eval_utils.construct_batch(video.transpose(0,3,1,2),0,0,0,14,a.fps_id,127,.02,False,bundle,'cuda')
batch.pop('jpg',None) # no fabricated ground-truth tensor or metric
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,cache_enabled=not a.fp32_weights):
 result=model.sample_video(batch,enter_ema=False)['sampled_video']
assert torch.isfinite(result).all();rendered=(result.permute(0,2,3,1).float().cpu().numpy()*255).round().clip(0,255).astype('uint8')
for name,arr in [('input',np.rint(video*255).astype('uint8')),('output',rendered),('comparison',np.concatenate([np.rint(video*255).astype('uint8'),rendered],axis=2))]:
 imageio.mimwrite(out/f'{name}.mp4',arr,fps=a.fps_id,codec='libx264',pixelformat='yuv420p',quality=8)

OmegaConf.save(cfg,out/'config.yaml')
info={'input':a.input,'input_indices':indices,'input_sha256':input_hashes,'timestamps_ns':timestamps,'crop':'center crop to 3:2 then bilinear resize','original_shape':list(frames[0].shape),'source_fps':srcfps,'fps_id':a.fps_id,'frames':14,'resolution':[384,256],'seed':a.seed,'steps':25,'dtype':'float32 parameters / float16 autocast without cache' if a.fp32_weights else 'float16 parameters and autocast','attention':'upstream torch SDPA','ema':False,'decode_chunk':14,'elapsed_s':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'weights_sha256':meta['output_sha256']}
(out/'result.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info))
