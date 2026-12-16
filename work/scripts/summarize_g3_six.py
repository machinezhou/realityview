"""Produce reproducible raw-output comparison and metric summary."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];out=R/'reports/g3_six_adapter';media=R/'milestones/g3_six_adapter';media.mkdir(exist_ok=True)
names={'Direct':'g3_gcd_offline_zero','Six smoke':'g3_six_adapter_smoke_eval','Six expanded':'g3_six_expanded_eval'}
results={k:json.loads((R/'runs'/v/'result.json').read_text()) for k,v in names.items()}
(out/'comparison.json').write_text(json.dumps({k:v['metrics'] for k,v in results.items()},indent=2)+'\n')
arrays={k:np.load(R/'runs'/v/'test0_raw.npz') for k,v in names.items()}
gt=arrays['Six expanded']['gt'];assert all(np.array_equal(d['gt'],gt) for d in arrays.values())
frames=[]
for i in range(len(gt)):
 panels=[gt[i]]+[d['prediction'][i] for d in arrays.values()]
 canvas=Image.new('RGB',(384*4,304),(16,16,16));draw=ImageDraw.Draw(canvas)
 for j,(title,panel) in enumerate(zip(['Follow GT']+list(arrays),panels)):
  draw.text((j*384+8,8),title,fill='white');canvas.paste(Image.fromarray(panel),(j*384,40))
 draw.text((1100,24),f'Frame {i:02d} | raw window cuts',fill='white');frames.append(np.array(canvas))
video=media/'gcd-six-view-adaptation-test.mp4';imageio.mimwrite(video,frames,fps=10,codec='libx264',pixelformat='yuv420p',quality=8)
Image.fromarray(np.concatenate([frames[i] for i in [0,32,63]],axis=0)).save(out/'test_comparison.jpg')
curve=json.loads((R/'runs/g3_six_expanded/curve.json').read_text());train=json.loads((R/'runs/g3_six_expanded/result.json').read_text())
v=[x for x in curve if 'validation_loss' in x]
fig,ax=plt.subplots(figsize=(7,4));ax.plot([0]+[x['step'] for x in v],[train['initial_validation_loss']]+[x['validation_loss'] for x in v],marker='o');ax.set(xlabel='Expanded fine-tuning step',ylabel='Fixed-noise validation diffusion loss');ax.axvline(train['selected_step'],color='gray',linestyle='--',label='Selected adapter');ax.legend();fig.tight_layout();fig.savefig(out/'validation_curve.png',dpi=160);plt.close(fig)
r=imageio.get_reader(video);count=r.count_frames();assert count==64
(out/'media_validation.json').write_text(json.dumps({'frames':count,'fps':10,'seconds':6.4,'panels':['Follow GT']+list(arrays),'no_blending':True,'video':str(video.relative_to(R))},indent=2)+'\n')
print('Comparison, curve and raw milestone video saved')
