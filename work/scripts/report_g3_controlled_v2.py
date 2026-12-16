"""Archive completed controlled experiments and compare raw, unblended predictions."""
from pathlib import Path
import json,hashlib,shutil,subprocess,csv
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];O=R/'reports/g3_controlled_v2';C=json.loads((R/'work/configs/g3_controlled_v2.json').read_text())
C['arms'] = [arm for arm in C['arms'] if not arm.get('spatial')]
def read(p):return json.loads((R/p).read_text())
assert read('runs/g3_controlled_v2_sequence.json')['stage']=='COMPLETE'
assert hashlib.sha256((R/C['baseline']).read_bytes()).hexdigest()==C['baseline_sha256']
models={'Baseline':'g3_six_expanded_eval',**{a['name']:'g3_v2_'+a['name']+'_eval' for a in C['arms']}}
evals={k:read('runs/'+v+'/result.json') for k,v in models.items()};trains={a['name']:read('runs/g3_v2_'+a['name']+'/result.json') for a in C['arms']}
assert len({x['window_schedule_sha256'] for x in trains.values()})==1
assert all(x['steps_completed']==C['training_steps'] for x in trains.values())
summary={};arrays={}
for scene in ['val0','test0']:
 arrays[scene]={k:np.load(R/'runs'/v/f'{scene}_raw.npz') for k,v in models.items()};gt=arrays[scene]['Baseline']['gt']
 summary[scene]={}
 for label,d in arrays[scene].items():
  assert np.array_equal(d['gt'],gt);p=d['prediction'].astype(float)/255;g=gt.astype(float)/255
  delta=np.abs(np.diff(p,axis=0)-np.diff(g,axis=0)).mean(axis=(1,2,3));boundary=np.array([13,27,41,55]);inside=np.ones(len(delta),bool);inside[boundary]=False
  extra={'temporal_within_window':float(delta[inside].mean()),'temporal_boundary':float(delta[boundary].mean()),'predicted_frame_change':float(np.abs(np.diff(p,axis=0)).mean()),'gt_frame_change':float(np.abs(np.diff(g,axis=0)).mean())}
  summary[scene][label]={**evals[label]['metrics'][scene],**extra}
 # Each row is one timestamp, preserving original pixels; labels only.
 sheets=[]
 for i in [0,32,63]:
  canvas=Image.new('RGB',(384*6,288),(18,18,18));draw=ImageDraw.Draw(canvas)
  for j,(label,pixels) in enumerate([('Follow GT',gt)]+[(k,d['prediction']) for k,d in arrays[scene].items()]):
   draw.text((j*384+8,8),f'{label} | frame {i}',fill='white');canvas.paste(Image.fromarray(pixels[i]),(j*384,32))
  sheets.append(np.array(canvas))
 Image.fromarray(np.concatenate(sheets,axis=0)).save(O/f'{scene}_comparison.jpg')
# Raw 2x3-panel test video, with no visual blending or temporal processing.
media=R/'runs/g3_v2_comparison_media';media.mkdir(exist_ok=True);video=media/'controlled-test.mp4';gt=arrays['test0']['Baseline']['gt'];frames=[]
for i in range(64):
 canvas=Image.new('RGB',(1152,576),(18,18,18));draw=ImageDraw.Draw(canvas)
 for j,(label,pixels) in enumerate([('Follow GT',gt)]+[(k,d['prediction']) for k,d in arrays['test0'].items()]):
  x=(j%3)*384;y=(j//3)*288;draw.text((x+8,y+8),f'{label} | frame {i}',fill='white');canvas.paste(Image.fromarray(pixels[i]),(x,y+32))
 frames.append(np.array(canvas))
imageio.mimwrite(video,frames,fps=10,codec='libx264',pixelformat='yuv420p',quality=8)
assert imageio.get_reader(video).count_frames()==64
(O/'media.json').write_text(json.dumps({'path':str(video.relative_to(R)),'frames':64,'fps':10,'seconds':6.4,'no_blending':True},indent=2)+'\n')
(O/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(8,4.5))
for arm,t in trains.items():
 curve=read('runs/g3_v2_'+arm+'/curve.json');vals=[x for x in curve if 'validation_loss' in x];ax.plot([0]+[x['step'] for x in vals],[t['initial_validation_loss']]+[x['validation_loss'] for x in vals],marker='o',label=arm)
ax.set(xlabel='Additional optimizer steps',ylabel='Fixed-noise validation diffusion loss');ax.legend();fig.tight_layout();fig.savefig(O/'validation_curves.png',dpi=160);plt.close(fig)
resources=[]
for arm in C['arms']:
 for suffix in ['', '_eval']:
  name='g3_v2_'+arm['name']+suffix
  for monitor in ['', '_monitor']:
   src=R/'runs'/(name+monitor);dst=O/(name+monitor);dst.mkdir(exist_ok=True)
   for pattern in ['*.json','*.csv','stdout.log','*_review.jpg']:
    for p in src.glob(pattern):
     if p.suffix in ['.csv','.log']:(dst/p.name).write_text('\n'.join(x.rstrip() for x in p.read_text(errors='replace').splitlines())+'\n')
     else:shutil.copy2(p,dst/p.name)
  m=read('runs/'+name+'_monitor/execution.json')
  with (R/'runs'/f'{name}_monitor/resources.csv').open() as f:peak=max(float(x['gpu_used_mib']) for x in csv.DictReader(f) if x['gpu_used_mib'].strip())
  resources.append({'name':name,'elapsed_s':m['elapsed_s'],'peak_whole_gpu_mib':peak,'exit_code':m['exit_code']})
(O/'resources.json').write_text(json.dumps(resources,indent=2)+'\n')
p0=read('reports/gcd/baseline_integrity.json');assert all(hashlib.sha256((R/p).read_bytes()).hexdigest()==h for p,h in p0['files'].items())
old=read('runs/g3_six_expanded/result.json')['manifest_sha256'];assert all(hashlib.sha256((R/p/'manifest.json').read_bytes()).hexdigest()==h for p,h in old.items())
(O/'integrity.json').write_text(json.dumps({'baseline_unchanged':True,'baseline_sha256':C['baseline_sha256'],'p0_unchanged':True,'data_manifests_unchanged':old,'project_allocated_bytes':int(subprocess.check_output(['du','-sB1',str(R)]).split()[0]),'matched_steps':C['training_steps'],'matched_schedule_sha256':next(iter(trains.values()))['window_schedule_sha256']},indent=2)+'\n')
shutil.copy2(R/'work/configs/g3_controlled_v2.json',O/'experiment_contract.json')
print(json.dumps({'training':{k:{field:v[field] for field in ['steps_completed','selected_step','initial_validation_loss','best_validation_loss','elapsed_s']} for k,v in trains.items()},'evaluation':{scene:{k:{f:v[f] for f in ['mae','psnr','temporal_delta_mae']} for k,v in d.items()} for scene,d in summary.items()}},indent=2))
