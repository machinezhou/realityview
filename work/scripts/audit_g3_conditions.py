"""Read-only cache audit and fixed-checkpoint replay. Run through bounded_run."""
import subprocess
import imageio.v2 as imageio
from g3_six_adapter import *

out=ROOT/'runs/g3_condition_replay'
out.mkdir(exist_ok=False)
base=ROOT/'runs/g3_six_expanded_eval'
contract=json.loads((ROOT/'reports/g3_controlled_v2/integrity.json').read_text())
info={'manifests':contract['data_manifests_unchanged'],'seed':1234,'cache':{},'windows':{},'metrics':{}}
def save():
 (out/'audit.json').write_text(json.dumps(info,indent=2)+'\n')

torch.manual_seed(1234)
model,bundle,cfg,meta=load_model()
attach_six(model)
info['adapter']=restore_adapter(model,ROOT/'runs/g3_six_expanded/adapter.pt')
assert info['adapter']==contract['baseline_sha256']
info['weights']=meta['output_sha256']
assert info['weights']==json.loads((base/'result.json').read_text())['weights_sha256']
model.eval()
assert all(e.ucg_rate==0 for e in model.conditioner.embedders)
starts=[0,14,28,42,50]
assert sum([list(range(i if i!=50 else 56,i+14)) for i in starts],[])==list(range(64))
for folder,digest in info['manifests'].items():
 root=ROOT/folder
 raw=(root/'manifest.json').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==digest
 m=json.loads(raw)
 assert m['input_names']==VIEWS and m['target_name']=='follow' and m['rig']==MANIFEST['rig']
 for name,split,town,*_ in m['scene_specs']:
  assert town in {'train':['Town01','Town04'],'val':['Town02'],'test':['Town03']}[split]
  rows=[r for r in m['frames'] if r['scene']==name]
  assert [r['index'] for r in rows]==list(range(64))
  assert np.allclose(np.diff([r['timestamp'] for r in rows]),.1,atol=1e-4)
  for i,r in enumerate(rows):
   assert r['split']==split and set(r['camera_frame_ids'].values())=={r['world_frame']}
   for v in VIEWS+['follow']:
    assert r['files'][v]==f'{name}/{v}/{i:04d}.png'
  if split=='test':continue
  path=ROOT/'data/carla/encoded_gcd_six'/digest[:16]/(name+'.pt')
  cached=torch.load(path,map_location='cpu',weights_only=True)
  assert cached['split']==split and cached['scene']==name
  fresh=encode_scene(model,bundle,root,rows)
  checks={k:torch.equal(v,cached['features'][k]) for k,v in fresh['features'].items()}
  checks['target']=torch.equal(fresh['target_latent'],cached['target_latent'])
  info['cache'][name]=checks
  save()
  assert all(checks.values()),(name,checks)
  if split=='val':val=cached
assert len(info['cache'])==19

for name in ['val0','test0']:
 rows=[r for r in MANIFEST['frames'] if r['scene']==name]
 # Remove GT paths and hashes before calling the live inference function.
 clean=[{k:{v:r[k][v] for v in VIEWS} for k in ('files','sha256')} for r in rows]
 preds=[]
 for i in starts:
  if name=='val0':
   ref,_=window(val,i)
   fixed=encode_inputs(model,bundle,DATA,clean,i,i+14)
   legacy={'concat':[],'crossattn':[]}
   for j,v in enumerate(VIEWS):
    b=condition_batch(load_rgb(DATA,clean[i:i+14],v),j,0,bundle)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
     c=model.conditioner(b)
    for k in ['concat','crossattn']:legacy[k].append(c[k])
    if not j:legacy['vector']=c['vector']
   for k in ['concat','crossattn']:legacy[k]=torch.stack(legacy[k])
   fixed={k:v.cuda() for k,v in fixed.items()}
   def diff(x):
    return {k:float((x[k].float()-ref[k].float()).abs().mean()) for k in ref}
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
    fused=model.six_fusion(ref)
    new=model.six_fusion(fixed)
   info['windows'][i]={'old_mae':diff(legacy),'new_mae':diff(fixed),'fusion_exact':all(torch.equal(fused[k],new[k]) for k in fused)}
   save()
   assert all(torch.equal(fixed[k],ref[k]) for k in ref) and info['windows'][i]['fusion_exact']
  pred=sample_six(model,bundle,DATA,clean,i)
  np.savez_compressed(out/f'{name}_window_{i:02d}.npz',prediction=pred)
  preds.extend(pred if i!=50 else pred[-8:])
 pred=np.stack(preds)
 old=np.load(base/f'{name}_raw.npz')
 gt=load_rgb(DATA,rows,'follow')
 assert np.array_equal(gt,old['gt']) and np.array_equal(pred[:14],old['prediction'][:14])
 np.savez_compressed(out/f'{name}_raw.npz',prediction=pred,gt=gt,previous=old['prediction'])
 panels=np.concatenate([gt,old['prediction'],pred],axis=2)
 imageio.mimwrite(out/f'{name}.mp4',panels,fps=10,codec='libx264',quality=8)
 Image.fromarray(np.concatenate(panels[[14,32,56,63]])).resize((720,640)).save(out/f'{name}.jpg')
 info['metrics'][name]={'old':metrics(old['prediction'],gt),'new':metrics(pred,gt),'output_change':float(np.abs(pred.astype(float)-old['prediction']).mean()/255)}
 save()
info['status']='PASS'
save()
