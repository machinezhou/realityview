"""Small causal RGB-only paired learning, fixed smoke run and held-out evaluation."""
from pathlib import Path
import argparse,json,time,hashlib,random
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
import imageio.v2 as imageio
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--name',default='g3_six_rgb');p.add_argument('--views',type=int,choices=[1,3,6],default=6);p.add_argument('--steps',type=int,default=600);a=p.parse_args()
out=ROOT/'runs'/a.name;out.mkdir(exist_ok=False);start=time.monotonic()
torch.set_num_threads(4);torch.manual_seed(1234);np.random.seed(1234);random.seed(1234)
DATA=ROOT/'data/carla/g3_smoke_v1';manifest=json.loads((DATA/'manifest.json').read_text())
names=manifest['input_names'];selected={1:['front'],3:['front_left','front','front_right'],6:names}[a.views]
# All scenes kept separate; only training split is used for updates or mean-target baseline.
scenes={}
for spec in manifest['scene_specs']:
 name,split,*_=spec;rows=sorted([r for r in manifest['frames'] if r['scene']==name],key=lambda r:r['index']);assert len(rows)==64
 inputs=[];targets=[]
 for row in rows:
  inputs.append(np.concatenate([np.asarray(Image.open(DATA/row['files'][v])) for v in selected],axis=2))
  targets.append(np.asarray(Image.open(DATA/row['files']['follow'])))
 x=torch.from_numpy(np.array(inputs)).permute(0,3,1,2).float().div_(255)
 y=torch.from_numpy(np.array(targets)).permute(0,3,1,2).float().div_(255)
 scenes[name]=(split,x,y)
train=[n for n,(s,*_) in scenes.items() if s=='train'];val=[n for n,(s,*_) in scenes.items() if s=='val'];test=[n for n,(s,*_) in scenes.items() if s=='test'];assert set(train).isdisjoint(val+test)
from g3_model import RGBModel, causal_pair
model=RGBModel(a.views).cuda();params=sum(p.numel() for p in model.parameters());assert params<10_000_000
opt=torch.optim.Adam(model.parameters(),lr=1e-3);torch.cuda.reset_peak_memory_stats()
config={'views':selected,'history':[ -1,0],'future_frames':False,'steps':a.steps,'batch_size':4,'seed':1234,'lr':.001,'loss':'L1 + 0.1 temporal delta L1','params':params,'resolution':[384,256],'manifest_sha256':hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest(),'train_scenes':train,'val_scenes':val,'test_scenes':test,'model':'six-stage CNN + 256-wide global bottleneck + RGB decoder; no skips, geometry or pretrained weights'}
(out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
pair=causal_pair
@torch.no_grad()
def predict(x):
 model.eval();return torch.cat([model(pair(x,list(range(i,min(i+4,len(x))))).cuda()).cpu() for i in range(0,len(x),4)])
def validation():
 return float(np.mean([F.l1_loss(predict(scenes[n][1]),scenes[n][2]).item() for n in val]))
best=float('inf');curve=[]
for step in range(a.steps):
 model.train();n=random.choice(train);_,x,y=scenes[n];ids=torch.randint(1,64,(4,));prev=ids-1
 xp=pair(x,prev);xc=pair(x,ids);pred=model(torch.cat([xp,xc]).cuda());yp,yc=pred.chunk(2)
 targetprev=y[prev].cuda();targetcur=y[ids].cuda();pixel=(F.l1_loss(yp,targetprev)+F.l1_loss(yc,targetcur))*.5;temporal=F.l1_loss(yc-yp,targetcur-targetprev);loss=pixel+.1*temporal
 opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 if (step+1)%100==0 or step==0:
  vl=validation();entry={'step':step+1,'train_l1':pixel.item(),'train_temporal_l1':temporal.item(),'validation_l1':vl,'elapsed_s':time.monotonic()-start};curve.append(entry);print(json.dumps(entry),flush=True)
  if vl<best:best=vl;torch.save(model.state_dict(),out/'best.pt')
model.load_state_dict(torch.load(out/'best.pt',weights_only=True));model.eval()
mean_target=torch.cat([scenes[n][2] for n in train]).mean(0,keepdim=True)
def metrics(pred,y):
 mse=F.mse_loss(pred,y).item();return {'mae':F.l1_loss(pred,y).item(),'psnr':-10*np.log10(max(mse,1e-12)),'temporal_delta_mae':F.l1_loss(pred[1:]-pred[:-1],y[1:]-y[:-1]).item(),'predicted_motion_mae':torch.mean(torch.abs(pred[1:]-pred[:-1])).item(),'target_motion_mae':torch.mean(torch.abs(y[1:]-y[:-1])).item()}
results={}
for n,(split,x,y) in scenes.items():
 pred=predict(x);base=mean_target.expand_as(y);zero=predict(torch.zeros_like(x));shuffled=predict(x[(torch.arange(64)-8).clamp(min=0)])
 # Counterfactual donor is a fixed training-scene first frame, never a future frame.
 donor=next(k for k in train if k!=n);other=predict(scenes[donor][1][:1].expand_as(x))
 results[n]={'split':split,'normal':metrics(pred,y),'train_mean':metrics(base,y),'zero':metrics(zero,y),'past_lag8_input':metrics(shuffled,y),'other_scene_input':metrics(other,y),'zero_output_change':F.l1_loss(zero,pred).item(),'past_lag8_output_change':F.l1_loss(shuffled,pred).item(),'other_scene_output_change':F.l1_loss(other,pred).item()}
 if a.views==6 and split!='train':
  ablations={}
  for label,keep in [('front_only',['front']),('front_three',['front_left','front','front_right'])]:
   masked=x.clone()
   for j,v in enumerate(selected):
    if v not in keep:masked[:,j*3:(j+1)*3]=0
   ablated=predict(masked);ablations[label]={'metrics':metrics(ablated,y),'output_change':F.l1_loss(ablated,pred).item()}
  results[n]['inference_camera_ablation']=ablations
  results[n]['ablation_note']='Fixed six-view trained weights; masked inputs, NOT separately trained 1/3-view models.'
 def u8(t):return (t.permute(0,2,3,1).numpy()*255).round().clip(0,255).astype('uint8')
 # Presentation: front (if selected), paired target, model; no blending.
 idx=selected.index('front');front=x[:,idx*3:(idx+1)*3]
 imageio.mimwrite(out/f'{n}_comparison.mp4',np.concatenate([u8(front),u8(y),u8(pred)],axis=2),fps=10,codec='libx264',pixelformat='yuv420p',quality=8)
 np.savez_compressed(out/f'{n}_predictions.npz',prediction=u8(pred),target=u8(y))
(out/'curve.json').write_text(json.dumps(curve,indent=2)+'\n');(out/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')
(out/'result.json').write_text(json.dumps({'elapsed_s':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'best_val_l1':best,'checkpoint_sha256':hashlib.sha256((out/'best.pt').read_bytes()).hexdigest(),'status':'TRAINING_PIPELINE_PASS; quality requires review'},indent=2)+'\n');print('COMPLETE',flush=True)
