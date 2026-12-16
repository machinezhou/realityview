"""Build paired evidence from untouched zero-shot and adapted RGB arrays."""
from pathlib import Path
import numpy as np,json,hashlib
from PIL import Image,ImageDraw
import imageio.v2 as imageio
root=Path(__file__).resolve().parents[2];report=root/'reports/g3_gcd_pretrained'
zero=json.loads((root/'runs/g3_gcd_offline_zero/result.json').read_text())
adapted=json.loads((root/'runs/g3_gcd_offline_adapted/result.json').read_text())
for key in ['seed','steps','guidance','resolution','weights_sha256','data_manifest_sha256','evaluated_indices','records']:
 assert zero[key]==adapted[key],key
summary={}
for name in zero['metrics']:
 a=np.load(root/f'runs/g3_gcd_offline_adapted/{name}_raw.npz');z=np.load(root/f'runs/g3_gcd_offline_zero/{name}_raw.npz')
 assert np.array_equal(a['gt'],z['gt']) and np.array_equal(a['front'],z['front'])
 summary[name]={'zero':zero['metrics'][name],'adapted':adapted['metrics'][name],'prediction_change_mae':float(np.abs(a['prediction'].astype(float)-z['prediction']).mean()/255),'mae_relative_reduction_pct':float((zero['metrics'][name]['mae']-adapted['metrics'][name]['mae'])/zero['metrics'][name]['mae']*100)}
 if name in ['val0','test0']:
  frames=[]
  for i in range(64):
   row=np.concatenate([a['front'][i],a['gt'][i],z['prediction'][i],a['prediction'][i]],axis=1)
   im=Image.new('RGB',(1536,288),'black');im.paste(Image.fromarray(row),(0,32));draw=ImageDraw.Draw(im)
   for j,label in enumerate(['Front input','CARLA Follow GT','GCD Direct zero-shot','GCD Direct + time LoRA (step20)']):draw.text((j*384+8,9),label,fill='white')
   frames.append(np.array(im))
  Image.fromarray(np.concatenate([frames[i] for i in [0,26,63]],axis=0)).save(report/f'{name}_before_after.jpg')
  if name=='test0':
   folder=root/'milestones/g3_pretrained';folder.mkdir(exist_ok=True)
   path=folder/'gcd-single-view-peft-comparison.mp4'
   imageio.mimwrite(path,frames,fps=10,codec='libx264',pixelformat='yuv420p',quality=8)
   cap=__import__('cv2').VideoCapture(str(path));count=int(cap.get(__import__('cv2').CAP_PROP_FRAME_COUNT));fps=cap.get(__import__('cv2').CAP_PROP_FPS);cap.release();assert count==64 and fps==10
   (report/'media_validation.json').write_text(json.dumps({'path':str(path.relative_to(root)),'frames':count,'fps':fps,'duration_s':count/fps,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'type':'paired comparison; engineering milestone only; no blending'},indent=2)+'\n')
(report/'comparison.json').write_text(json.dumps({'matched_protocol':'PASS','scenes':summary},indent=2)+'\n')
print(json.dumps({k:{'mae_relative_reduction_pct':v['mae_relative_reduction_pct']} for k,v in summary.items()}))
