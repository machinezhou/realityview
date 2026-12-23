"""Finite difference of the unchanged RGB objective along projected high frequencies."""
import sys,torch,numpy as np
from pathlib import Path
from torch.nn import functional as F
from fit import loss
from detail_probe import CLIPS,Clips,to_device,model,project,rays
from fit_review import rgb8,write_video
from PIL import Image,ImageDraw

@torch.no_grad()
def run(dst,masks):
    torch.set_num_threads(2)
    net=model().eval()
    ray=rays()
    for name in ('straight','turn'):
        clip=next(c for c in CLIPS if c['event']==name and not c['variant'])
        rows=[]
        movie=write_video(dst,name,'1440x360')
        for j,(inp,target) in enumerate(torch.utils.data.DataLoader(Clips([clip]),batch_size=None,num_workers=2)):
            x=to_device(inp)
            with torch.autocast('cuda',torch.bfloat16):output=net(x)
            proj,view,_=project(x,ray)
            low=F.avg_pool2d(proj,5,1,2,count_include_pad=False)
            good=(view>=0) & (x[3]>=3)
            camera=view.float()[:,None]
            interior=F.max_pool2d(camera,5,1,2)==-F.max_pool2d(-camera,5,1,2)
            hp=(proj-low)*.5*good[:,None]*interior
            mm=np.stack([np.load(masks/name/f'{4*j+k:03}.npy') for k in range(4)])
            ms=torch.tensor(np.unpackbits(mm,axis=1,count=3),device='cuda',dtype=torch.float)
            gt=target[0].cuda().permute(0,3,1,2)/255.
            vals=[]
            imgs=[]
            for scale in (-.1,0,.1,.5,1.):
                rgb=(output[0]+hp*scale).clamp(0,1)
                losses=loss((rgb,*output[1:]),target)
                err=(rgb-gt).diff(dim=3).abs().mean(1)*255
                sums=(err[:,None]*ms).sum((0,2,3))
                vals.append(torch.cat([losses,ms.sum((0,2,3)),sums]).cpu().numpy())
                if scale in (0,.5):imgs.append(rgb)
            rows.append(vals)
            for k in range(4):
                frame=Image.new('RGB',(1440,360))
                l=740 if name=='straight' else 0
                for i,img in enumerate([gt,*imgs]):
                    frame.paste(Image.fromarray(rgb8(img[k:k+1])[140:500,l:l+480]),(480*i,0))
                    ImageDraw.Draw(frame).text((480*i+5,5),f'{4*j+k} '+['CARLA','Baseline','+0.5 projected high pass'][i],stroke_width=2,stroke_fill='black')
                movie.stdin.write(frame.tobytes())
        movie.stdin.close()
        assert not movie.wait()
        np.save(dst/(name+'.npy'),rows)
        r=np.mean(rows,axis=0,dtype=float)
        print(name,r[:,[0,1,3,9]],r[:,13:]/r[:,10:13],flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
