"""Archive G2.1 control checks and make unblended inspection media."""
from pathlib import Path
import cv2, numpy as np, json, hashlib, shutil
from PIL import Image,ImageDraw
import imageio.v2 as imageio
r=Path(__file__).resolve().parents[2];d=r/'reports/gcd_history';a=r/'runs/gcd_direct_av2_64';b=r/'runs/gcd_history_av2_64'
def read(p):
 cap=cv2.VideoCapture(str(p));out=[]
 while True:
  ok,f=cap.read()
  if not ok:break
  out.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
 fps=cap.get(cv2.CAP_PROP_FPS);cap.release();assert fps==10
 return np.asarray(out)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
x=read(a/'output.mp4');y=read(b/'output.mp4');assert x.shape==y.shape==(64,256,384,3)
base=json.loads((a/'result.json').read_text());new=json.loads((b/'result.json').read_text())
keys=['input','input_indices','input_sha256','timestamps_ns','crop','original_shape','fps_id','frames','resolution','seed','steps','dtype','attention','ema','decode_chunk','weights_sha256']
assert all(base[k]==new[k] for k in keys)
assert (a/'config.yaml').read_bytes()==(b/'config.yaml').read_bytes()
assert sha(a/'window_00.mp4')==sha(b/'window_00.mp4')
assert not (b/'output_blended.mp4').exists()
imageio.mimwrite(b/'baseline_vs_history.mp4',np.concatenate([x,y],axis=2),fps=10,codec='libx264',pixelformat='yuv420p',quality=8)
for name,ids in [('overview',[0,10,20,30,40,50,60,63]),('new_frames',[14,19,24,29,34,39,44,49,54,59,63])]:
 sheet=Image.new('RGB',(768,280*len(ids)),'white');draw=ImageDraw.Draw(sheet)
 for row,i in enumerate(ids):
  sheet.paste(Image.fromarray(x[i]),(0,row*280+24));sheet.paste(Image.fromarray(y[i]),(384,row*280+24));draw.text((5,row*280+4),f'Frame {i}: G2 baseline LEFT | G2.1 history RIGHT',fill='black')
 sheet.save(d/f'{name}.jpg')
checks={'identical_control_fields':keys,'config_byte_identical':True,'window0_byte_identical':True,'frames':64,'fps':10,'duration_s':6.4,'no_blended_output':True,'baseline_sha256':sha(a/'output.mp4'),'history_sha256':sha(b/'output.mp4'),'note':'same timestamp pixel MAE measures change, not quality','same_timestamp_mae':float(np.abs(x.astype(float)-y.astype(float)).mean())}
(d/'control_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
for f in ['result.json','config.yaml','window_review.json']:shutil.copy2(b/f,d/f)
for f in ['execution.json','resources.csv','stdout.log']:
 p=d/f;shutil.copy2(r/'runs/gcd_history_av2_64_monitor'/f,p)
 if f.endswith('.csv'):p.write_text(p.read_text())
print(json.dumps(checks,indent=2))
