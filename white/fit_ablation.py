"""Visual controls on fitted clips, inference only, under the bounded launcher."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from fit_data import Clips,read,sha,to_device
from fit_review import write_video,rgb8
from temporal import Temporal

@torch.no_grad()
def render(root,out):
    cfg=read(root/'result.json')
    w=root/f"epoch{cfg['epochs']}.pt"
    assert sha(w)==cfg['weights']
    net=Temporal(cfg['rig']).cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(w,weights_only=True))
    net.eval()
    for name in ('turn','occlusion','07_straight'):
        clip=next(c for c in read(root/'fit.json') if Path(c['source']).name==name)
        loader=torch.utils.data.DataLoader(Clips([clip],1),batch_size=None,num_workers=2,pin_memory=True)
        proc=write_video(out,name,'1920x1080')
        state=None
        for i,(inp,target) in enumerate(loader):
            x=to_device(inp)
            with torch.autocast('cuda',torch.bfloat16):
                blank,_,state,_,_=net((torch.zeros_like(x[0]),*x[1:]),state)
                reset=net(x)[0]
            full=np.load(root/'review'/name/f'{i:03}.npy')
            canvas=Image.new('RGB',(1920,1080))
            for j,(label,image) in enumerate(zip(['Full','CARLA','Reset every frame','Gray surround'],
                    [full,target[0][0].numpy(),rgb8(reset),rgb8(blank)])):
                a,b=j%2*960,j//2*540
                canvas.paste(Image.fromarray(image).resize((960,540)),(a,b))
                ImageDraw.Draw(canvas).text((a+8,b+8),f'{label}   {i}',stroke_width=2,stroke_fill='black')
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        assert proc.wait()==0

if __name__=='__main__':render(*map(Path,sys.argv[1:]))
