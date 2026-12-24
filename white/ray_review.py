"""Continuous replay, same-camera correspondence and RGB audit."""
import sys,subprocess
from pathlib import Path
import torch
import torch.nn.functional as F
from fit_data import read,sha,to_device,Clips
from ray_trial import CL,MODES,save,labels,network


def baseline(net,x,cache):
    base,ok=net.surround.project(x[1][:,None,4::8,4::8])
    params=cache['q'].float().reshape(-1,4,4,3,90,160)
    grid=base+.05*params[:,:,:,:2].permute(0,1,2,4,5,3).tanh()
    good=ok&(grid.square().sum(-1)<1)
    score=cache['m'].float().reshape_as(ok)+params[:,:,:,2]
    score=score.masked_fill(~good,-1e4)
    weights=F.softmax(F.pad(score.flatten(1,2),(0,0,0,0,0,1)),1)
    return base,ok,grid,good,grid,weights


def audit(trace,target,depth):
    base,ok,grid,good,chosen,w=trace[:6]
    z,truth,vis,sem=target
    def distance(grid,mask):
        err=(grid-truth[:,:,None]).norm(dim=-1)*320
        return err.masked_fill(~(mask&vis[:,:,None]),1e5).flatten(1,2)
    start=distance(base,ok).amin(1)
    best=distance(grid,good).amin(1)
    if chosen.ndim==5:
        chosen=chosen[:,:,None]
        good=chosen.square().sum(-1)<1
    final=distance(chosen,good)
    idx=w.argmax(1,keepdim=True)
    hit=F.pad(final,(0,0,0,0,0,1),value=1e5).gather(1,idx)[:,0]
    # Preserve the selected camera and hypothesis, remove only its displacement.
    initial=distance(base,ok)
    if len(trace)>6:
        initial=initial.reshape_as(ok).gather(2,trace[6].argmax(2,keepdim=True)).squeeze(2)
    fixed=F.pad(initial,(0,0,0,0,0,1),value=1e5).gather(1,idx)[:,0]
    null=idx[:,0]==final.shape[1]
    mass=(w[:,:-1]*(final<=4)).sum(1)
    valid=(z>0)&(z<60)
    known=depth[:,4::8,4::8]>0
    static=(sem==3)|(sem==9)
    count=vis.sum(1)
    masks=[valid,valid&static&known,valid&static&~known,valid&(sem==14),
           valid&(count==1),valid&(count>1),valid&(sem==1)]
    values=[count==0,(count==0)&null,count>0,(count>0)&null,mass]
    for err in (start,best,hit):
        values.extend([err<=t for t in (2,4,8)])
    values.extend([fixed<=4,(fixed>4)&(hit<=4),(fixed<=4)&(hit>4)])
    return torch.stack(masks).flatten(1).float()@torch.stack(values).flatten(1).float().T


@torch.no_grad()
def replay(out,root,mode,all_labels):
    net=network(mode).eval()
    assert sha(root/(mode+'.pt'))==read(root/(mode+'.json'))['weights']
    net.load_state_dict(torch.load(root/(mode+'.pt'),weights_only=True))
    cache={}
    if mode=='base':
        for key,module in [('q',net.surround.query),('m',net.surround.match)]:
            module.register_forward_hook(lambda m,x,y,k=key:cache.update({k:y}))
    summary={}
    for j,c in enumerate(CL):
        name=c['event']
        data=Clips([c])
        history=prev=None
        sums=rgbstats=0
        video=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','2560x720',
            '-r','10','-i','-','-c:v','libx264','-threads','4','-crf','14','-pix_fmt','yuv420p',
            str(out/f'{name}_{mode}.mp4')],stdin=subprocess.PIPE)
        for step in range(len(data)):
            inp,target=data[step]
            x=to_device(inp)
            with torch.autocast('cuda',torch.bfloat16):
                rgb,_,history,_,_=net(x,history)
            trace=baseline(net,x,cache) if mode=='base' else net.surround.trace
            i=j*100+step*4
            sums=sums+audit(trace,[a[i:i+4] for a in all_labels],x[1])
            gt=target[0].cuda().permute(0,3,1,2)/255.
            err=rgb-gt
            diff=err.abs().mean(1)
            car=target[1].cuda()>0
            lamp=target[3].cuda()>0
            seq=err if prev is None else torch.cat([prev,err])
            prev=err[-1:]
            rgbstats=rgbstats+torch.stack([diff.sum(),diff.new_tensor(diff.numel()),diff[car].sum(),
                car.sum(),diff[lamp].sum(),lamp.sum(),seq.diff(dim=0).abs().sum(),
                err.diff(dim=3).abs().sum(),rgb.diff(dim=3).abs().sum(),gt.diff(dim=3).abs().sum()]).double()
            video.stdin.write((torch.cat([gt,rgb],3)*255).round().byte().permute(0,2,3,1).cpu().numpy().tobytes())
        video.stdin.close()
        assert video.wait()==0
        keys='none refused visible missed mass init2 init4 init8 refined2 refined4 refined8 top2 top4 top8 fixed4 gain4 lost4'.split()
        summary[name]={k:dict(zip(keys,v)) for k,v in zip('all static missing cars single multi road'.split(),sums.tolist())}
        a,b,d,e,f,g,h,l,m,n=rgbstats.tolist()
        summary[name]['rgb']=dict(mae=a/b,car=d/e,lamp=f/max(g,1),lamp_pixels=g,
            temporal=h/(99*720*1280*3),gradient=l/(100*720*1279*3),contrast=m/n)
    save(out/(mode+'.json'),summary)


if __name__=='__main__':
    torch.set_num_threads(2)
    out=Path(sys.argv[1])
    root=Path(sys.argv[2])
    save(out/'source.json',{str(p):sha(p) for p in Path('white').glob('*.py')})
    targets=labels(out)
    assert sha(out/'labels.json')==sha(root/'labels.json')
    for mode in MODES:replay(out,root,mode,targets)
