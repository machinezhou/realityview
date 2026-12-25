"""Stage 2.2. One bounded run, best validation and final checkpoints kept separate."""
import sys,random,time
from pathlib import Path
import numpy as np
import torch
from multi_data import index,Windows
from fit import loss,check
from fit_data import sha,read,to_device
from fit_review import write_video
from gen_trial import model,structure,paired,save
from overfit import truth,pixels,metrics

SEED=4127
NAMES=['mae','gradient','edge_ratio','contrast','false_per_million','vehicle','lamp','temporal']


class Schedule:
    def __init__(self,size):
        self.size=size
        self.epoch=1

    def __len__(self):return self.size

    def __iter__(self):
        ids=list(range(self.size))
        random.Random(SEED+self.epoch).shuffle(ids)
        return iter([self.epoch*self.size+i for i in ids])


def loader(clips,workers,sampler=None):
    return torch.utils.data.DataLoader(Windows(clips),batch_size=None,sampler=sampler,
        num_workers=workers,pin_memory=True,persistent_workers=True,prefetch_factor=2)


@torch.no_grad()
def evaluate(net,clips,batches,folder=None):
    net.eval()
    scores={}
    if folder:folder.mkdir()
    for j,(pair,inp,target) in enumerate(batches):
        assert not pair
        c=clips[j//25]
        name=c['name']
        step=j%25
        if step==0:
            history=prev=None
            frames=[]
            regions=0
            if folder:video=write_video(folder,name,'2560x720')
        x=to_device(inp)
        with torch.autocast('cuda',torch.bfloat16):
            rgb,_,history,_,_=net(x,history)
        gt=truth([target[0].cuda()])
        vals=metrics(rgb,gt)
        err=rgb-gt
        diff=err.abs().mean(1)*255
        car=target[1].cuda()>0
        lamp=target[3].cuda()>0
        seq=err if prev is None else torch.cat([prev,err])
        prev=err[-1:]
        regions=regions+torch.stack([(diff*car).sum(),car.sum(),(diff*lamp).sum(),lamp.sum(),
                        seq.diff(dim=0).abs().sum()*255]).double()
        frames.extend(vals.tolist())
        if folder:
            video.stdin.write(pixels(torch.cat([gt,rgb],3)).tobytes())
            if name in ('avenue','avenue_left','cross','cross_right'):
                # Preserve the uncompressed comparison at native pixel resolution.
                np.save(folder/f'{name}_{step:02}.npy',pixels(rgb))
            elif len(clips)<=12 and step in (0,10,15,22):
                np.save(folder/f'{name}_{step:02}.npy',pixels(rgb))
        if step==24:
            if folder:
                video.stdin.close()
                assert video.wait()==0
            a,b,d,e,f=regions.tolist()
            v=np.mean(frames,0).tolist()+[a/max(1,b),d/max(1,e),f/(99*720*1280*3)]
            scores[name]=dict(zip(NAMES,v))
    net.train()
    return scores


def summary(rows,clips,split):
    subset=[rows[c['name']] for c in clips if c['split']==split]
    return {k:float(np.mean([r[k] for r in subset])) for k in NAMES}


def supervised(pred,target,sem):
    # The auxiliary instance head has slots for the scripted cars only.
    # Suppress its gradient on other vehicles; their original RGB stays supervised.
    rgb,aux,h,grid,valid=pred
    other=((sem==14)&(target[1]==0)).cuda()[:,None]
    logits=torch.where(other,aux[:,:4].detach(),aux[:,:4])
    return loss((rgb,torch.cat([logits,aux[:,4:]],1),h,grid,valid),target)


def verify_control(clips,rig,stage24=False):
    base=read(Path('runs/s23train/config.json'))
    reference=clips[:110] if stage24 else clips
    assert base['clips']==reference and base['rig']==rig and base['seed']==SEED
    assert base['torch']==torch.__version__ and base['device_cuda']==torch.version.cuda
    for clip in clips:
        dst,src=Path(clip['dst']),Path(clip['src'])
        audit=read(dst/'audit.json')
        assert audit['optical']==sha(dst/'optical_hashes.json')
        assert audit['review']==sha(dst/'review.json')
        optical=read(dst/'optical_hashes.json')
        review=read(dst/'review.json')
        for t in range(100):
            for suffix,digest in [('gt.npy',review[t]['gt']),('fish.npy',review[t]['fish']),
                                  ('labels.json',review[t]['labels']),('ego2.json',optical[t]['ego2']),
                                  ('optical2.json',optical[t]['optical2'])]:
                assert sha(src/f'{t:03}_{suffix}')==digest,(src,t,suffix)


def train(out,root,expanded=False,width=32,stage24=False):
    if stage24:
        assert expanded and width==48
        execution=read(out/'execution.json')
        deadline=execution['started_unix']+execution['timeout_s']
        prepared=read(root.parent/'prepared.json')
        assert sha(root.parent/'plan.json')==prepared['plan']
        assert sha(root.parent/'coverage.json')==prepared['coverage']
        assert sha(root.parent/'collected.json')==prepared['collected']
        assert len(prepared['clips'])==300
        for name,row in prepared['clips'].items():
            assert sha(root/name/'audit.json')==row['audit']
            assert sha(root/name/'supervision.json')==row['supervision']
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    np.random.seed(SEED)
    random.seed(SEED)
    clips,rig=index(root,expanded,Path('runs/s23/pairs') if stage24 else None)
    if width==48:verify_control(clips,rig,stage24)
    train_clips=[c for c in clips if c['split']=='train']
    plan=Schedule(25*len(train_clips))
    train_batches=loader(train_clips,3,plan)
    monitor=clips
    if expanded:
        monitor=[c for c in clips if c['split']=='validation' or c['name'] in
                 ('avenue','avenue_left','cross','cross_right','occlusion','bend','open','trial01','trial02','trial03','trial04','grove')]
    eval_batches=loader(monitor,2)
    net=model(rig,'full',width)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01,fused=True)
    cfg=dict(width=width,seed=SEED,clips=clips,rig=rig,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        device_cuda=torch.version.cuda,parameters=sum(p.numel() for p in net.parameters()),
        source={str(p):sha(p) for p in Path('white').glob('*.py')})
    if stage24:
        cfg.update(stage='2.4',init='random',max_epochs=25,train_frames=len(train_clips)*100,
                   prepared=sha(root.parent/'prepared.json'),validation_frames=1000)
    save(out/'config.json',cfg)
    best=float('inf')
    best_epoch=0
    history=[]
    start=time.monotonic()
    reason='budget'
    with (out/'curve.csv').open('x') as log:
        print('epoch,step,lr,total,mae,structure,pair,pixels,grad,time',file=log)
        for epoch in range(1,26 if stage24 else (101 if expanded else 301)):
            plan.epoch=epoch
            for j,(is_pair,inp,target) in enumerate(train_batches):
                step=(epoch-1)*len(plan)+j+1
                lr=np.interp(step,[1,1000,12500,25000,40000,55000,75000],
                             [3e-5,3e-4,1.5e-4,5e-5,2e-5,1e-5,4e-6])
                if expanded:
                    lr=np.interp(step/len(plan),[0,1,15,30,60,90],[3e-5,3e-4,1.5e-4,7.5e-5,3e-5,1e-5])
                opt.param_groups[0]['lr']=float(lr)
                x=to_device(inp)
                if step==1:
                    cfg['prefix_delta']=check(net,x)
                    save(out/'checked.json',cfg)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',torch.bfloat16):
                    size=2 if is_pair else 4
                    preds=[net([a[t:t+size] for a in x]) for t in range(0,4,size)]
                targets=target[:4]
                terms=torch.stack([supervised(p,[a[t*size:t*size+size] for a in targets],target[4][t*size:t*size+size])
                                   for t,p in enumerate(preds)]).mean(0)
                rgb=torch.cat([p[0] for p in preds])
                ss=structure(rgb,target[0],target[4])
                lamp,count=terms.new_zeros(()),terms.new_zeros(())
                if is_pair:
                    for k in ((0,1,2) if expanded else (1,2)):
                        delta,num=paired(rgb,targets,k)
                        lamp=lamp+delta
                        count=count+num
                value=terms[0]+.1*(ss+lamp)
                value.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                vals=torch.stack([value,terms[1],ss,lamp,count,grad]).detach().tolist()
                print(epoch,step,lr,*vals,time.monotonic()-start,sep=',',file=log)
                del preds,x,value,terms,rgb,ss,lamp
            log.flush()
            if epoch%(5 if expanded else 10) and not (expanded and epoch==1):continue
            scores=evaluate(net,monitor,eval_batches)
            tr=summary(scores,monitor,'train')
            va=summary(scores,monitor,'validation')
            metric=va['mae']+va['gradient']
            if metric<best:
                best=metric
                best_epoch=epoch
                # Preserve improved checkpoints, including optimizer and sampler epoch.
                torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),epoch=epoch),out/f'best{epoch}.pt')
            history.append(dict(epoch=epoch,train=tr,validation=va,score=metric,best=best,clips=scores))
            save(out/f'eval{epoch}.json',history[-1])
            if stage24:
                # Reserve time for both full causal rollouts. All stops here have a validation score.
                elapsed=time.monotonic()-start
                next_block=5*elapsed/epoch
                if epoch<25 and time.time()+1.15*next_block+5400>deadline:
                    reason='time_reserve'
                    break
            if epoch>=(15 if stage24 else (30 if expanded else 100)):
                before=history[-4]
                stable=best>=.99*before['best']
                training=tr['mae']+tr['gradient']
                if stable and all(r['score']>best*1.05 for r in history[-3:]) and tr['mae']<before['train']['mae']:
                    reason='overfit'
                    break
                if expanded:
                    stable=stable and all(va[k]>=before['validation'][k]*.99 for k in ('vehicle','lamp','temporal','gradient'))
                if stable and training>=.99*(before['train']['mae']+before['train']['gradient']):
                    reason='plateau'
                    break
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),epoch=epoch),out/'final.pt')
    result=dict(epoch=epoch,steps=step,reason=reason,best_epoch=best_epoch,train_s=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),history=history)
    save(out/'result.json',result)
    if expanded:eval_batches=loader(clips,2)
    for tag,fn in [('final','final.pt'),('best',f'best{best_epoch}.pt')]:
        result[tag+'_sha']=sha(out/fn)
        net.load_state_dict(torch.load(out/fn,map_location='cpu',weights_only=True)['net'])
        result[tag]=evaluate(net,clips,eval_batches,out/tag)
        save(out/'result.json',result)


if __name__=='__main__':
    train(Path(sys.argv[1]),Path(sys.argv[2]),'--expanded' in sys.argv[3:],
          48 if '--medium' in sys.argv[3:] else 32,'--stage24' in sys.argv[3:])
