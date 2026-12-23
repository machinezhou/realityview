"""Paired edge diagnostics on fixed sequences; evaluation masks never enter the model."""
import sys
from pathlib import Path
import json,torch,numpy as np
from PIL import Image,ImageDraw
from fit_data import Clips,to_device,read,sha
from fit_review import write_video,rgb8
from detail_trial import ARMS,CLIPS,Trial
from detail_probe import project,rays

@torch.no_grad()
def run(root,dst,masks):
    torch.set_num_threads(2)
    arms=['start','base','long','edge','smooth','fine','smooth_edge','both']
    models={}
    for key in arms:
        m=Trial(ARMS.get(key,('none',False))[0])
        if key!='start':
            p=root/(key+'.pt')
            assert sha(p)==read(root/'hashes.json')[p.name]
            m.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
        models[key]=m.eval()
    labels=arms+['fine_muted','both_muted','CARLA','projection']
    regions=['all','aligned','clear','top','intersection','flat']
    results={'areas':regions,'arms':labels,'columns':['n','contrast','gradient_error','signed_response','mae'],
             'mask_dir':str(masks),'review_hash':sha(Path(__file__)),'clips':{}}
    ray=rays()
    for name in ('straight','turn'):
        clip=next(c for c in CLIPS if c['event']==name and not c['variant'])
        loader=torch.utils.data.DataLoader(Clips([clip],1),batch_size=None,num_workers=2,pin_memory=True)
        movies=[write_video(dst,name,'1440x1080'),write_video(dst,name+'_full','1920x1080')]
        state={}
        frames=[]
        for t,(inp,target) in enumerate(loader):
            x=to_device(inp)
            preds=[]
            with torch.autocast('cuda',torch.bfloat16):
                for label in labels[:-2]:
                    model=models[label.removesuffix('_muted')]
                    rgb,_,state[label],_,_=model(x,state.get(label),label.endswith('_muted'))
                    preds.append(rgb)
            gt=target[0].cuda().permute(0,3,1,2)/255.
            proj=(project(x,ray)[0]+1)*.5
            images=torch.cat(preds+[gt,proj])*255
            diff=images.diff(dim=3)
            val=diff.abs().mean(1)
            gd=gt.diff(dim=3)*255
            ge=(diff-gd).abs().mean(1)
            signed=diff.mean(1)*gd.mean(1).sign()
            mae=(images-gt*255).abs().mean(1)
            mm=np.unpackbits(np.load(masks/name/f'{t:03}.npy'),axis=0,count=5).astype(bool)
            masks_gpu=list(torch.tensor(mm,device='cuda').unbind())
            masks_gpu.append((gd.abs().mean(1)[0]<2))
            # Sum over each frame using a single matrix product.
            weights=torch.stack(masks_gpu).float().flatten(1)
            values=torch.stack([val,ge,signed,mae[:,:,:-1]],1)
            agg=(weights@values.flatten(2).flatten(0,1).T).reshape(len(regions),len(labels),4)
            counts=weights.sum(1)[:,None,None].expand(-1,len(labels),1)
            metrics=torch.cat([counts,agg],2)
            frames.append((metrics.cpu().numpy(),mae.mean((1,2)).cpu().numpy()))
            for k,order in enumerate([['CARLA','projection','start','base','long','edge','smooth','fine','both'],
                                       ['CARLA','base','fine','both']]):
                tile=(480,360) if not k else (960,540)
                canvas=Image.new('RGB',(1440 if not k else 1920,1080))
                for j,label in enumerate(order):
                    pos=j%(3-k)*tile[0],j//(3-k)*tile[1]
                    a=Image.fromarray(rgb8(images[labels.index(label):labels.index(label)+1]/255))
                    l=740 if name=='straight' else 0
                    canvas.paste(a.crop((l,140,l+480,500)) if not k else a.resize(tile),pos)
                    ImageDraw.Draw(canvas).text((pos[0]+4,pos[1]+5),str(t)+' '+label,stroke_width=2,stroke_fill='black')
                movies[k].stdin.write(canvas.tobytes())
                if t in (20,41,80):canvas.save(dst/(name+f'_{k}_{t}.png'))
        for v in movies:
            v.stdin.close()
            assert v.wait()==0
        scores,errors=map(np.stack,zip(*frames))
        np.savez(dst/(name+'.npz'),scores=scores,mae=errors)
        data=scores.sum(0,dtype=float)
        data[:,:,1:]/=np.maximum(1,data[:,:,:1])
        results['clips'][name]=dict(stats=data.tolist(),mae=errors.mean(0).tolist())
        print(name,data[2].round(3),flush=True)
    (dst/'results.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
