"""Fresh-process six-view adapter loading and unchanged native GCD sampling."""
import argparse,time
from g3_six_adapter import *
import imageio.v2 as imageio
p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--adapter',required=True);p.add_argument('--probe-only',action='store_true');a=p.parse_args()
out=ROOT/'runs'/a.name;out.mkdir(exist_ok=False);start=time.monotonic();torch.manual_seed(1234);torch.cuda.reset_peak_memory_stats()
model,bundle,cfg,meta=load_model();attach_six(model);adapter_hash=restore_adapter(model,ROOT/a.adapter);model.eval();results={}
for name in (['val0'] if a.probe_only else ['val0','test0']):
 rows=[r for r in MANIFEST['frames'] if r['scene']==name];pred=[]
 for start_index in ([0] if a.probe_only else [0,14,28,42,50]):
  window_pred=sample_six(model,bundle,DATA,rows,start_index)
  np.savez_compressed(out/f'{name}_window_{start_index:02d}.npz',prediction=window_pred)
  pred.extend(window_pred if start_index!=50 else window_pred[-8:])
 pred=np.stack(pred);target=load_rgb(DATA,rows[:len(pred)],'follow');front=load_rgb(DATA,rows[:len(pred)],'front')
 np.savez_compressed(out/f'{name}_raw.npz',prediction=pred,gt=target,front=front)
 imageio.mimwrite(out/f'{name}_comparison.mp4',np.concatenate([front,target,pred],axis=2),fps=10,codec='libx264',pixelformat='yuv420p',quality=8)
 Image.fromarray(np.concatenate([np.concatenate([front[i],target[i],pred[i]],axis=1) for i in [0,len(pred)//2,len(pred)-1]],axis=0)).save(out/f'{name}_review.jpg')
 results[name]=metrics(pred,target)
 if not a.probe_only:
  repeated=sample_six(model,bundle,DATA,rows,0,mode='front_repeat')
  donor=[r for r in MANIFEST['frames'] if r['scene']=='train0'];wrong=sample_six(model,bundle,DATA,donor,0)
  np.savez_compressed(out/f'{name}_counterfactual.npz',front_repeat=repeated,wrong_scene=wrong)
  results[name]['input_checks']={'correct':metrics(pred[:14],target[:14]),'front_repeat':metrics(repeated,target[:14]),'wrong_scene':metrics(wrong,target[:14]),'nonfront_change':float(np.abs(repeated.astype(float)-pred[:14]).mean()/255)}
 print('Completed '+name,flush=True)
report={'status':'INFERENCE_PASS; quality requires review','adapter_sha256':adapter_hash,'weights_sha256':meta['output_sha256'],'metrics':results,'elapsed_s':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'seed':1234,'steps':25,'resolution':[384,256],'guidance':[1.,1.5],'temporal_protocol':'Original full14-frame offline windows; no history constraints or blending','views':VIEWS,'gt_conditioning':False,'probe_only':a.probe_only}
(out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
