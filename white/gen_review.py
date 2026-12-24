"""Native ten-second causal replay. Only model inputs cross the forward boundary."""
import sys
from pathlib import Path
import numpy as np
import torch
from fit_data import Clips,to_device,sha,read
from fit_review import write_video
from gen_trial import model,save


def lamps(out,clips,crops):
    result={}
    for ev,k in [('brake',0),('left',1),('right',2)]:
        rows=read(Path('runs/light_eval01')/(ev+'.json'))
        for actor in range(2):
            response=[]
            for r in rows:
                if r['actor']!=actor or r['channel']!='BLR'[k] or r['state'] is None:
                    continue
                t=r['t']
                y0=270 if actor else 450
                diffs=[]
                for part in r['regions']['target'].values():
                    if part['status']!='visible':continue
                    x,y,a,b=part['box']
                    roi=np.s_[:,int(y)-y0-2:int(np.ceil(b))-y0+2,int(x)-540-2:int(np.ceil(a))-540+2]
                    left=crops[ev][actor][t][roi]
                    ref=crops['straight'][actor][t][roi]
                    if left.size:diffs.append(np.abs(left.astype('i2')-ref).max((1,2,3)))
                if diffs:
                    response.append([t,int(r['state']),*np.max(diffs,0).tolist()])
            result[f'{ev}_{actor}']=response
    save(out/'lamp.json',result)


@torch.no_grad()
def replay(out,root,mode):
    folder=out/mode
    folder.mkdir()
    cfg=read(root/'config.json')
    clips=cfg['clips'][:10]
    assert len(set(c['event'] for c in clips))==10
    net=model(cfg['rig'],mode).eval()
    assert sha(root/(mode+'.pt'))==read(root/(mode+'.json'))['weights']
    net.load_state_dict(torch.load(root/(mode+'.pt'),weights_only=True))
    summary={}
    crops={}
    for c in clips:
        ev=c['event']
        data=Clips([c])
        history=prev=None
        total=0
        video=write_video(folder,ev,'2560x720')
        crops[ev]=[[],[]]
        for i,(inp,target) in enumerate(torch.utils.data.DataLoader(data,batch_size=None,
                                                     num_workers=2,pin_memory=True)):
            x=to_device(inp)
            with torch.autocast('cuda',torch.bfloat16):
                rgb,aux,history,_,_=net(x,history)
            gt=target[0].cuda().permute(0,3,1,2)/255.
            err=rgb-gt
            car=target[1].cuda()>0
            lamp=target[3].cuda()>0
            diff=err.abs().mean(1)
            seq=err if prev is None else torch.cat([prev,err])
            prev=err[-1:]
            a=rgb.diff(dim=3).mean(1)*255
            b=gt.diff(dim=3).mean(1)*255
            strong=b.abs()>20
            fake=(a.abs()>20)&(b.abs()<5)
            total=total+torch.stack([diff.sum(),diff.new_tensor(diff.numel()),diff[car].sum(),car.sum(),
                diff[lamp].sum(),lamp.sum(),seq.diff(dim=0).abs().sum(),(a-b).abs().sum(),
                a.abs().sum(),b.abs().sum(),strong.sum(),(strong*a*b.sign()).sum(),fake.sum(),
                ((aux[:,:4].argmax(1)>0)&car).sum(),((aux[:,:4].argmax(1)>0)|car).sum()]).double()
            frames=(torch.stack([gt,rgb],1)*255).round().byte().permute(0,1,3,4,2).cpu().numpy()
            video.stdin.write(np.concatenate([frames[:,0],frames[:,1]],2).tobytes())
            if ev in ('straight','brake','left','right'):
                for j,y in enumerate([450,270]):
                    crops[ev][j].extend(frames[:,:,y:y+150,540:740].copy())
            if i in (5,10,12,13,20) and ev in ('turn','straight','cut','occlusion','left'):
                np.save(folder/f'{ev}_{i*4}.npy',frames[:,1])
        video.stdin.close()
        assert video.wait()==0
        a,b,d,e,f,g,h,l,m,n,p,q,r,u,v=total.tolist()
        summary[ev]=dict(mae=a/b*255,vehicle=d/max(1,e)*255,lamp=f/max(1,g)*255,
            time_delta=h/(99*720*1280*3)*255,gradient=l/(100*720*1279),contrast=m/n,
            response=q/max(p,1),false_edges=r/100,aux_iou=u/max(v,1))
    save(folder/'scores.json',summary)
    lamps(folder,clips,crops)


if __name__=='__main__':
    torch.set_num_threads(2)
    out=Path(sys.argv[1])
    save(out/'eval_source.json',{str(p):sha(p) for p in Path('white').glob('*.py')})
    for mode in sys.argv[3:]:
        replay(out,Path(sys.argv[2]),mode)
