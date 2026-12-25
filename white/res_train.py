"""Paired high resolution experiment. Same optimizer, order and schedule at matched steps."""
from res_fit import *

def experiment(out,batches,rig,kind,minimum):
    folder=out/kind
    folder.mkdir()
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    net=adapted(rig)
    one=kind=='one'
    data=batches if kind=='video' else [device(batches[10],one)]
    if not one:check(net,device(batches[10])[0])
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01,fused=True)
    base=read(old/kind/'result.json')['steps']
    end=base if kind=='video' else read(tail/kind/'result.json')['steps']
    assert (base,end)==dict(one=(6000,11000),four=(8000,12500),video=(10000,10000))[kind]
    with (old/kind/'curve.csv').open() as f:ref=list(csv.DictReader(f))
    if end>base:
        with (tail/kind/'curve.csv').open() as f:ref+=list(csv.DictReader(f))
    assert len(ref)==end
    start=time.monotonic()
    order=[]
    scores={}
    progress=[]
    with (folder/'curve.csv').open('x') as log:
        print('step,clip,lr,loss,mae,grad,seconds',file=log)
        for step in range(1,end+6001):
            if step<=base or kind=='video' and step<=17000:
                lr=3e-5+2.7e-4*(1+math.cos(math.pi*min(1,step/minimum)))/2
                lr*=min(1,.1+.9*step/100)
            else:
                i=step-base
                if i==1:
                    torch.manual_seed(SEED)
                    opt=torch.optim.AdamW(net.parameters(),lr=1.5e-5,weight_decay=.01,fused=True)
                    progress=[]
                lr=1.5e-5 if i<=3000 else (6e-6 if i<=5500 else 2e-6)
            if not order:
                order=list(range(len(data)))
                random.shuffle(order)
            j=order.pop()
            if step<=end:
                r=ref[step-1]
                assert int(r['step'])==step and float(r['lr'])==lr and int(r.get('clip',j))==j
            opt.param_groups[0]['lr']=lr
            x,target,sem=data[j] if len(data)==1 else device(data[j])
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',torch.bfloat16):
                pred=net(x)
            val=objective(pred,target,sem,False)
            val.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            mae=(pred[0].detach()-truth(target)).abs().mean()*255
            print(step,j,lr,float(val.detach()),float(mae),float(norm),round(time.monotonic()-start,3),sep=',',file=log)
            del x,target,sem,pred,val
            if step%500==0 or step==1300:
                log.flush()
                score=evaluate(net,data,kind,folder,f'step{step}')
                scores[step]=score
                save(folder/'scores.json',scores)
                if step%500==0:progress.append(sum(score['mean'][:2]))
                if step==end:
                    torch.save(net.state_dict(),folder/'matched.pt')
                    save(folder/'matched.json',evaluate(net,data,kind,folder,'matched',True))
                if step>=end and len(progress)>=4 and min(progress[-3:])>=.99*min(progress[:-3]):break
    plateau=min(progress[-3:])>=.99*min(progress[:-3])
    torch.save(net.state_dict(),folder/'final.pt')
    save(folder/'final.json',evaluate(net,data,kind,folder,'final',True))
    save(folder/'result.json',dict(steps=step,matched=end,plateau=plateau,seconds=time.monotonic()-start,
         peak=torch.cuda.max_memory_allocated(),weights=sha(folder/'final.pt'),matched_sha=sha(folder/'matched.pt')))
    print(kind,step,plateau,scores[step]['mean'],flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    out=Path(sys.argv[1])
    verified=Path('runs/res_verify01')
    assert set(read(verified/'verified.json'))==set(kinds)
    batches,rig=dataset(out,True)
    cfg=read(out/'config.json')
    prev=read(verified/'config.json')
    assert all(cfg[k]==prev[k] for k in ('archive','records','seed','rig','torch','gpu'))
    assert all(cfg['source'][p]==h for p,h in prev['source'].items())
    for kind,minimum in [('one',3000),('four',4000),('video',8500)]:
        experiment(out,batches,rig,kind,minimum)
