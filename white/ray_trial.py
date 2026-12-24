"""Bounded matched-budget screen on the two available depth replays."""
import json,sys,time,random
from pathlib import Path
import numpy as np
import torch
from fit import loss,check
from fit_data import Clips,sha,read,pair,to_device
from detail_probe import RIG,CLIPS,visible,uv,rays
from temporal import Temporal
from ray_search import Search,correspondence

CL=[c for c in CLIPS if c['event'] in ('straight','turn') and not c['variant']]
assert [c['event'] for c in CL]==['straight','turn']
MODES=['base','A','B','B0']


def save(path,data):
    path.write_text(json.dumps(data,indent=2))


def labels(out):
    digest={}
    ray=rays()[:,4::8,4::8]
    rows=[]
    for c in CL:
        name=c['event']
        src=Path(c['source'])
        manifest=read(pair(name)/'manifest.json')
        for t,record in enumerate(c['frames']):
            stem=f'{t:03}'
            path=src/(stem+'.json')
            assert sha(path)==record[2]
            for key,val in record[3].items():
                assert sha(src/(stem+'_'+key))==val
            assert sha(pair(name)/'input'/(stem+'.npz'))==manifest['frames'][t]['geometry']
            files=[Path('runs')/p/name/(stem+'.npz') for p in ('blur_depth02','visibility02')]
            for file in files:digest[str(file)]=sha(file)
            with np.load(files[0]) as a,np.load(files[1]) as b:
                for f in (a,b):
                    np.testing.assert_allclose(f['poses'],read(path)['poses'],atol=.0001,rtol=0)
                z=torch.tensor(a['target'][4::8,4::8].astype('f4'),device='cuda')*.01
                sem=torch.tensor(b['semantic'][4::8,4::8],device='cuda')
                points,seen=[],[]
                for i,(label,*_) in enumerate(RIG):
                    p,fr,rt,h=uv(z[None],i,ray)
                    v=visible(a,label,fr[0],rt[0],h[0])&(p[0].square().sum(-1)<1)
                    points.append(p[0])
                    seen.append(v)
                rows.append((z,torch.stack(points),torch.stack(seen),sem))
    save(out/'labels.json',digest)
    return tuple(torch.stack(x) for x in zip(*rows))


def network(mode):
    net=Temporal(RIG)
    if mode!='base':
        net.surround=Search(RIG,mode!='A')
        # Verify shared projection convention independently.
        z=torch.ones(1,1,90,160,device='cuda')*12
        p,_=net.surround.cuda().project_depth(z)
        for i in range(4):
            expected,fr,_,_=uv(z[:,0],i,rays()[:,4::8,4::8])
            torch.testing.assert_close(p[:,i,0][fr>0],expected[fr>0],atol=2e-6,rtol=0)
    return net.cuda().to(memory_format=torch.channels_last)


class Indexed(Clips):
    def __getitem__(self,i):
        return i,*super().__getitem__(i)


def train(out,mode,seed,targets,epochs):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net=network(mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01,fused=True)
    loader=torch.utils.data.DataLoader(Indexed(CL),batch_size=None,shuffle=True,num_workers=3,
        generator=torch.Generator().manual_seed(seed),pin_memory=True,persistent_workers=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00035,total_steps=epochs*len(loader),
            pct_start=.06,div_factor=10,final_div_factor=5)
    start=time.monotonic()
    with (out/(mode+'.csv')).open('x') as log:
        print('epoch,index,loss,mae,aux,grad,seconds',file=log)
        for epoch in range(epochs):
            for step,(i,inp,target) in enumerate(loader):
                x=to_device(inp)
                if not epoch and not step:delta=check(net,x)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',torch.bfloat16):
                    pred=net(x)
                losses=loss(pred,target)
                aux=losses.new_zeros(())
                if mode in ('A','B'):
                    aux=correspondence(net.surround.trace,[a[4*i:4*i+4] for a in targets],mode=='B')
                (losses[0]+.025*aux).backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                sched.step()
                print(epoch,i,float(losses[0].detach()),float(losses[1].detach()),float(aux.detach()),
                      float(norm),time.monotonic()-start,sep=',',file=log,flush=True)
                del x,pred,losses,aux
    path=out/(mode+'.pt')
    torch.save(net.state_dict(),path)
    save(out/(mode+'.json'),dict(seed=seed,epochs=epochs,steps=epochs*len(loader),
         params=sum(p.numel() for p in net.parameters()),seconds=time.monotonic()-start,
         peak=torch.cuda.max_memory_allocated(),prefix_delta=delta,weights=sha(path)))


if __name__=='__main__':
    torch.set_num_threads(2)
    out=Path(sys.argv[1])
    save(out/'config.json',dict(clips=CL,rig=RIG,torch=torch.__version__,device=torch.cuda.get_device_name(),
         source={str(p):sha(p) for p in Path('white').glob('*.py')}))
    for mode in MODES:network(mode)
    targets=labels(out)
    for mode in MODES:train(out,mode,4127,targets,10)
