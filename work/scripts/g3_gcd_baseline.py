"""Fixed zero-shot native offline-window baseline, preserved lossless predictions."""
import time,json,argparse,hashlib
from g3_gcd_common import *
import imageio.v2 as imageio
p=argparse.ArgumentParser();p.add_argument('--name',default='g3_gcd_offline_zero');p.add_argument('--adapter');a=p.parse_args()
out=ROOT/'runs'/a.name;out.mkdir(exist_ok=False);start=time.monotonic()
torch.manual_seed(1234);np.random.seed(1234);torch.cuda.reset_peak_memory_stats()
model,bundle,cfg,meta=load_model()
if a.adapter:
 from g3_gcd_lora import attach_lora
 attach_lora(model)
 state=torch.load(ROOT/a.adapter,map_location='cuda',weights_only=True)
 missing,unexpected=model.load_state_dict(state,strict=False);assert not unexpected
 model.eval()
report={};records=[]
for name in ['train0','train1','train2','val0','test0']:
 arrays,rows=scene(name);pred=[]
 for t in [13,27,41,55,63]:
  torch.manual_seed(1234);np.random.seed(1234)
  batch,ids=batch_for(arrays['front'],t,bundle);batch.pop('jpg',None)
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
   result=model.sample_video(batch,enter_ema=False)['sampled_video']
  assert torch.isfinite(result).all()
  window=(result.permute(0,2,3,1).float().cpu().numpy()*255).round().clip(0,255).astype('uint8')
  np.savez_compressed(out/f'{name}_window_{t-13:02d}.npz',prediction=window,input_indices=np.array(ids))
  pred.extend(window if t!=63 else window[-8:])
  records.append({'scene':name,'window_end':t,'input_indices':ids,'max_input_timestamp':rows[t]['timestamp'],'target_timestamp':rows[t]['timestamp']})
  del result,batch
 pred=np.stack(pred);gt=arrays['follow'];front=arrays['front'];assert len(pred)==64
 np.savez_compressed(out/f'{name}_raw.npz',prediction=pred,gt=gt,front=front)
 imageio.mimwrite(out/f'{name}_comparison.mp4',np.concatenate([front,gt,pred],axis=2),fps=10,codec='libx264',pixelformat='yuv420p',quality=8)
 Image.fromarray(np.concatenate([np.concatenate([front[i],gt[i],pred[i]],axis=1) for i in [0,26,63]],axis=0)).save(out/f'{name}_review.jpg')
 report[name]=metrics(pred,gt)
 if a.adapter and name in ['val0','test0']:
  donor,_=scene('train0');checks={}
  for label,alternative in [('zero',np.zeros_like(arrays['front'])),('wrong_training_scene',donor['front'])]:
   torch.manual_seed(1234);np.random.seed(1234)
   batch,ids=batch_for(alternative,13,bundle);batch.pop('jpg',None)
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
    generated=model.sample_video(batch,enter_ema=False)['sampled_video']
   altered=(generated.permute(0,2,3,1).float().cpu().numpy()*255).round().clip(0,255).astype('uint8')
   assert np.isfinite(altered).all()
   np.savez_compressed(out/f'{name}_{label}.npz',prediction=altered)
   checks[label]={'metrics':metrics(altered,gt[:14]),'output_change_mae':float(np.abs(altered.astype(float)-pred[:14]).mean()/255)}
   del generated,batch
  checks['correct_input_metrics']=metrics(pred[:14],gt[:14]);report[name]['input_checks']=checks
 print('Completed '+name,flush=True)
OmegaConf.save(cfg,out/'config.yaml')
(out/'result.json').write_text(json.dumps({'status':'INFERENCE_PASS; quality requires review','metrics':report,'elapsed_s':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'seed':1234,'steps':25,'guidance':[1.,1.5],'resolution':[384,256],'weights_sha256':meta['output_sha256'],'data_manifest_sha256':hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest(),'adapter':a.adapter,'temporal_protocol':'Native bidirectional 14-frame offline windows. Starts 0,14,28,42,50; final overlapping window contributes last8 frames. Raw windows preserved; no blending; GT excluded from inference.','evaluated_indices':list(range(64)),'records':records},indent=2)+'\n')
print(json.dumps(report),flush=True)
