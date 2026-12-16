"""Equal-final-step inference evidence, separate from validation-selected models."""
from pathlib import Path
import json,shutil,hashlib,csv
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio
R=Path(__file__).resolve().parents[2];O=R/'reports/g3_controlled_v2'
assert json.loads((R/'runs/g3_v2_final_sequence.json').read_text())['stage']=='COMPLETE'
names={'Baseline':'g3_six_expanded_eval',**{a:'g3_v2_'+a+('_eval' if a=='single' else '_last_eval') for a in ['six','single','three','crossview']}}
results={k:json.loads((R/'runs'/v/'result.json').read_text()) for k,v in names.items()};summary={};arrays={}
for scene in ['val0','test0']:
 arrays[scene]={k:np.load(R/'runs'/v/f'{scene}_raw.npz') for k,v in names.items()};gt=arrays[scene]['Baseline']['gt'];summary[scene]={}
 for k,d in arrays[scene].items():
  assert np.array_equal(d['gt'],gt);p=d['prediction'].astype(float)/255;g=gt.astype(float)/255;delta=np.abs(np.diff(p,axis=0)-np.diff(g,axis=0)).mean((1,2,3));inside=np.ones(63,bool);inside[[13,27,41,55]]=False
  summary[scene][k]={**results[k]['metrics'][scene],'temporal_within_window':float(delta[inside].mean()),'temporal_boundary':float(delta[~inside].mean()),'predicted_frame_change':float(np.abs(np.diff(p,axis=0)).mean()),'gt_frame_change':float(np.abs(np.diff(g,axis=0)).mean())}
 sheets=[]
 for i in [0,32,63]:
  c=Image.new('RGB',(2304,288),(18,18,18));draw=ImageDraw.Draw(c)
  for j,(k,pixels) in enumerate([('Follow GT',gt)]+[(k,d['prediction']) for k,d in arrays[scene].items()]):
   draw.text((j*384+8,8),f'{k} | '+('fixed reference' if k in ['Follow GT','Baseline'] else 'final step1800')+f' | frame{i}',fill='white');c.paste(Image.fromarray(pixels[i]),(j*384,32))
  sheets.append(np.array(c))
 Image.fromarray(np.concatenate(sheets,axis=0)).save(O/f'{scene}_final_comparison.jpg')
(O/'final_comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
video=R/'runs/g3_v2_comparison_media/controlled-final-test.mp4';gt=arrays['test0']['Baseline']['gt'];frames=[]
for i in range(64):
 c=Image.new('RGB',(1152,576),(18,18,18));draw=ImageDraw.Draw(c)
 for j,(k,pixels) in enumerate([('Follow GT',gt)]+[(k,d['prediction']) for k,d in arrays['test0'].items()]):
  x=(j%3)*384;y=(j//3)*288;draw.text((x+8,y+8),f'{k} | '+('fixed reference' if k in ['Follow GT','Baseline'] else 'step1800')+f' | frame{i}',fill='white');c.paste(Image.fromarray(pixels[i]),(x,y+32))
 frames.append(np.array(c))
imageio.mimwrite(video,frames,fps=10,codec='libx264',pixelformat='yuv420p',quality=8);assert imageio.get_reader(video).count_frames()==64
resources=[]
for arm in ['six','three','crossview']:
 name='g3_v2_'+arm+'_last_eval'
 for suffix in ['', '_monitor']:
  src=R/'runs'/(name+suffix);dst=O/(name+suffix);dst.mkdir(exist_ok=True)
  for pattern in ['*.json','*.csv','stdout.log','*_review.jpg']:
   for p in src.glob(pattern):
    if p.suffix in ['.csv','.log']:(dst/p.name).write_text('\n'.join(x.rstrip() for x in p.read_text(errors='replace').splitlines())+'\n')
    else:shutil.copy2(p,dst/p.name)
 m=json.loads((R/'runs'/(name+'_monitor')/'execution.json').read_text())
 with (R/'runs'/(name+'_monitor')/'resources.csv').open() as f:peak=max(float(x['gpu_used_mib']) for x in csv.DictReader(f) if x['gpu_used_mib'].strip())
 resources.append({'name':name,'elapsed_s':m['elapsed_s'],'peak_whole_gpu_mib':peak,'exit_code':m['exit_code']})
(O/'final_eval_resources.json').write_text(json.dumps(resources,indent=2)+'\n')
files=[*Path(R/'work/scripts').glob('*g3*v2*.py')]
(O/'final_code_manifest.json').write_text(json.dumps({str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
print(json.dumps({scene:{k:{f:v[f] for f in ['mae','temporal_delta_mae']} for k,v in d.items()} for scene,d in summary.items()},indent=2))
