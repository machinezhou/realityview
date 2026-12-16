"""GCD Direct reuse for native offline-window CARLA evaluation; no new backbone."""
from pathlib import Path
import sys,json,hashlib,gc
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'upstream/gcd/gcd-model'),str(ROOT/'upstream/gcd/gcd-model/scripts')]
import torch,numpy as np
from PIL import Image
from omegaconf import OmegaConf
from sgm.util import instantiate_from_config
import eval_utils
DATA=ROOT/'data/carla/g3_smoke_v1'
MANIFEST=json.loads((DATA/'manifest.json').read_text())
def load_model():
 cfg=OmegaConf.load(ROOT/'upstream/gcd/gcd-model/configs/infer_pardom.yaml');q=cfg.model.params
 q.ckpt_path=None;q.use_ema=False;q.ckpt_has_ema=False;q.load_loss_pretrained=False
 q.network_config.params.spatial_transformer_attn_type='softmax'
 clip=q.conditioner_config.params.emb_models[0].params.open_clip_embedding_config.params
 clip.version=None;clip.init_device='cpu'
 q.conditioner_config.params.emb_models[3].params.encoder_config.params.ddconfig.attn_type='vanilla'
 q.first_stage_config.params.decoder_config.params.attn_type='vanilla'
 q.en_and_decode_n_samples_a_time=14;q.disable_first_stage_autocast=False
 q.sampler_config.params.device='cuda';q.sampler_config.params.num_steps=25
 q.sampler_config.params.guider_config.params.num_frames=14
 q.sampler_config.params.guider_config.params.max_scale=1.5;q.sampler_config.params.guider_config.params.min_scale=1.0
 model=instantiate_from_config(cfg.model).eval()
 meta=json.loads((ROOT/'reports/gcd_direct/weight_manifest.json').read_text())
 weights=ROOT/'data/models/gcd/pardom_direct_rgb_state.pt'
 assert meta['complete'] and meta['all_storage_crc_verified'] and weights.stat().st_size==meta['output_bytes']
 sd=torch.load(weights,map_location='cpu',weights_only=True,mmap=True)['state_dict'];model.load_state_dict(sd,strict=True);del sd
 model.requires_grad_(False);model.to(device='cuda',dtype=torch.float16);gc.collect()
 train=OmegaConf.load(ROOT/'upstream/gcd/pretrained/pardom_direct_rgb.yaml')
 bundle=eval_utils.expand_model_bundle([model,train,cfg,'cuda','pardom_direct_rgb'],train,False)
 return model,bundle,cfg,meta

def scene(name):
 rows=[r for r in MANIFEST['frames'] if r['scene']==name]
 arrays={}
 for key in ['front','follow']:
  ims=[]
  for r in rows:
   path=DATA/r['files'][key];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256'][key]
   ims.append(np.array(Image.open(path).convert('RGB')))
  arrays[key]=np.stack(ims)
 return arrays,rows

def batch_for(front,endpoint,bundle):
 ids=list(range(endpoint-13,endpoint+1));assert min(ids)>=0 and max(ids)==endpoint
 return eval_utils.construct_batch(front[ids].astype(np.float32).transpose(0,3,1,2)/255,0,0,0,14,10,127,.02,False,bundle,'cuda'),ids

def metrics(pred,gt):
 p=pred.astype(np.float32)/255;g=gt.astype(np.float32)/255
 return {'mae':float(np.abs(p-g).mean()),'psnr':float(-10*np.log10(np.mean((p-g)**2))), 'temporal_delta_mae':float(np.abs(np.diff(p,axis=0)-np.diff(g,axis=0)).mean())}
