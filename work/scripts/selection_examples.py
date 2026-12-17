"""Matched validation frames with checkpoint and boundary controls."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
R=Path('runs/selection')
O=Path('reports/g3_selection')
for scene,frames,case in [('001',[22,23,24,25],'traffic'),('024',[5,6,7,8],'trail'),('026',[40,41,42,43],'cut')]:
    name='val_scale'+scene
    images=[np.stack([np.array(Image.open(p)) for p in sorted((Path('data/carla/g3_scale')/name/'follow').glob('*.png'))])[frames]]
    labels=['Follow GT','Step 2700','Step 7200']
    for step in [2700,7200]:
        w=np.load(R/f'{step}_{name}.npz')['windows']
        images.append(np.concatenate([*w[:4],w[4,-8:]])[frames])
        if step==2700 and case=='cut':shifted=w[7,np.array(frames)-35]
    if case=='cut':
        images.append(shifted)
        labels.append('Step 2700 shifted')
    canvas=Image.new('RGB',(384*len(labels),4*280),'#101419')
    draw=ImageDraw.Draw(canvas)
    for j,x in enumerate(images):
        for i,f in enumerate(frames):
            canvas.paste(Image.fromarray(x[i]),(384*j,280*i+24))
            draw.text((384*j+8,280*i+4),f'{scene}  frame {f}    {labels[j]}',fill='white')
    canvas.save(O/f'{case}.jpg',quality=94)
    canvas.thumbnail((900,680))
    canvas.save(R/f'{case}.jpg')
