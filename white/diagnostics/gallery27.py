"""Inspect original time-aligned supervision, white model IDs and four source cameras."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw

from collect24 import read,write,digest
from diagnostics.geometry26 import PALETTE3
from expand.inputs import ExpandedClip,ASSETS
from rebuild.scene import survey_reader
from rebuild.codec import decode_rgb


def render(out,items):
    reader=survey_reader(ASSETS)
    for dst in items:
        spec=read(dst/'clip.json')
        assert spec['split']!='blind'
        clip=ExpandedClip(spec)
        labels=read(dst/'supervision.json')
        canvas=Image.new('RGB',(1600,3*314))
        names=', '.join(a['model'] for a in clip.rig['fleet'][1:])
        for j,t in enumerate((48,49,50)):
            gt=decode_rgb((clip.src/f'{t:03}_gt.png').read_bytes(),(720,1280,3),labels[t]['gt'])
            _,_,c,k,_,a=reader.read(clip,t)
            color=PALETTE3[c]
            color[a[:,:,1]>0]=[240,220,100]
            for i,clr in enumerate([[90,160,248],[238,119,83],[124,246,177]],1):
                color[k==i]=clr
            fish=clip.fish(t)
            for i,pixels in enumerate([gt,color]):
                canvas.paste(Image.fromarray(pixels).resize((520,293)),(520*i,314*j))
            for i,pixels in enumerate(fish):
                canvas.paste(Image.fromarray(pixels).resize((140,140)),(1040+i*140,314*j+68))
            draw=ImageDraw.Draw(canvas)
            draw.text((1046,314*j+20),f'{spec["name"]}  t={t}  {names}',fill='white')
            draw.text((1046,314*j+223),'Front                         Rear                         Left                          Right',fill='white')
        canvas.save(out/(spec['name']+'.jpg'),quality=94)
    reader.close()
    write(out/'selection.json',dict(code=digest(Path(__file__)),times=[48,49,50],paths=list(map(str,items))))


if __name__=='__main__':
    render(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
