"""Refine non-plateau fits at lower LR; compare matched 4-frame and persistent replay."""
import sys,time,random
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from overfit import inputs,model,read,sha,save,device,objective,truth,evaluate,latent_test,metrics,pixels,SEED
from fit_review import write_video


def restore(root,name,rig):
    file=root/name/'final.pt'
    assert sha(file)==read(root/name/'result.json')['weights']
    net=model(rig,'full')
    net.load_state_dict(torch.load(file,weights_only=True))
    return net


def extend(out,root,name,batches,rig):
    torch.manual_seed(SEED)
    folder=out/name
    folder.mkdir()
    net=restore(root,name,rig)
    batch=device(batches[10],name!='four')
    x,target,sem=batch
    opt=torch.optim.AdamW(net.parameters(),lr=1.5e-5,weight_decay=.01,fused=True)
    offset=read(root/name/'result.json')['steps']
    results={}
    start=time.monotonic()
    hist=[]
    plateau=False
    with (folder/'curve.csv').open('x') as log:
        print('step,lr,loss,mae,grad',file=log)
        for i in range(1,8001):
            lr=1.5e-5 if i<=3000 else (6e-6 if i<=5500 else 2e-6)
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',torch.bfloat16):
                pred=net(x)
            val=objective(pred,target,sem,name=='rgb')
            val.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            mae=(pred[0].detach()-truth(target)).abs().mean()*255
            print(i+offset,lr,float(val.detach()),float(mae),float(norm),sep=',',file=log)
            del pred,val
            if i%500==0:
                r=evaluate(net,[batch],name,folder,f'step{i+offset}')
                results[i+offset]=r
                hist.append(sum(r['mean'][:2]))
                if i>=4000 and min(hist[-3:])>=.99*min(hist[:-3]):
                    plateau=True
                    break
    save(folder/'scores.json',results)
    torch.save(net.state_dict(),folder/'final.pt')
    save(folder/'result.json',dict(steps=i+offset,plateau=plateau,seconds=time.monotonic()-start,
                                   weights=sha(folder/'final.pt')))
    save(folder/'final.json',evaluate(net,[batch],name,folder,'final',True))
    if name=='one':
        latent_test(net,batch,folder)
    if name=='four':
        save(folder/'reset.json',evaluate(net,[batch],name,folder,'reset',True,True))


@torch.no_grad()
def study(out,root,batches,rig):
    net=restore(root,'video',rig).eval()
    summary={}
    for mode in ('train_window','without_detail','neutral_fish','first_frame_only'):
        hist=None
        rows=[]
        if mode=='train_window':
            v=write_video(out,mode,'2560x720')
        net.mode='no_skip' if mode=='without_detail' else 'full'
        for j,batch in enumerate(batches):
            x,target,sem=device(batch)
            if mode=='neutral_fish':x=(torch.zeros_like(x[0]),*x[1:])
            if mode=='train_window':hist=None
            if mode=='first_frame_only':
                x=(x[0][:1].expand_as(x[0]),*x[1:])
            with torch.autocast('cuda',torch.bfloat16):
                pred,_,hist,_,_=net(x,hist)
            gt=truth(target)
            rows.extend(metrics(pred,gt).tolist())
            if j==10:Image.fromarray(pixels(pred)[1]).save(out/(mode+'.png'))
            if mode=='train_window':v.stdin.write(pixels(torch.cat([gt,pred],3)).tobytes())
        if mode=='train_window':
            v.stdin.close()
            assert v.wait()==0
        summary[mode]=dict(mean=np.mean(rows,0).tolist(),anchor=rows[41],frames=rows)
    save(out/'study.json',summary)


if __name__=='__main__':
    torch.set_num_threads(2)
    out,root=map(Path,sys.argv[1:3])
    batches,rig=inputs(out)
    assert read(out/'config.json')['clip']==read(root/'config.json')['clip']
    assert sha(Path('white/overfit.py'))==read(root/'config.json')['source']['white/overfit.py']
    study(out,root,batches,rig)
    for mode in ('one','four','rgb'):extend(out,root,mode,batches,rig)
