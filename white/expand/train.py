"""One bounded 96k continuation, with locked splits and native playback of both checkpoints."""
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch

from collect24 import read,digest,write,guard
from expand.objective import PARENT,WEIGHTS,START,STEPS,ROUNDS,SEED,resume,rate,step_loss
from expand.selection import PROTOCOL,regions,choose
from expand.validate import catalog,trial
from expand.windows import order,loader
from fit import check
from fit_data import to_device
from multi_train import evaluate,summary


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)


class Sampler:
    def __init__(self,plans):
        self.plans=plans
        self.index=0

    def __len__(self):
        return len(self.plans[self.index])

    def __iter__(self):
        return iter(self.plans[self.index])


def validation(net,monitor,probe,valid,dev):
    rows=evaluate(net,valid,monitor)
    values=summary(rows,valid,'validation')
    metrics=regions(net,dev,probe)
    return dict(clips=rows,validation=values,dev=metrics,guard=values['mae']+values['gradient'],
                score=metrics['score'])


def by_map(rows):
    def key(s):
        parking=Path(s['dst']).parent==Path('runs/sideCap01/pairs')
        return s['map'],parking,s['name']
    return sorted(rows,key=key)


def freeze(out,folder,index,cfg,train,plans):
    np.save(out/'schedule.npy',np.array(plans,'i8'),allow_pickle=False)
    source=dict(cfg['source'])
    source.update({str(p):digest(p) for d in ['white/rebuild','white/expand'] for p in Path(d).glob('*.py')})
    write(out/'config.json',dict(stage='2.7',init='M best15 + AdamW',checkpoint=WEIGHTS,
          seed=SEED,rig=cfg['rig'],width=48,parameters=21060913,start_step=START,rounds=ROUNDS,
          steps_per_round=STEPS,lr=[rate(1),rate(STEPS*ROUNDS)],state_entries=93,source=source,
          catalog=str(index),catalog_sha=digest(index),sealed=digest(folder/'sealed.json'),
          train=[c['name'] for c in train],order=digest(out/'schedule.npy'),selection=PROTOCOL,
          gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda))
    return source


def select(out,history,base,start):
    chosen=choose(history)
    last=history[-1]['epoch']
    final=out/'final.pt'
    shutil.copyfile(out/f'epoch{last}.pt',final)
    assert digest(final)==digest(out/f'epoch{last}.pt')
    result=dict(epoch=last,steps=history[-1]['step'],updates=history[-1]['step']-START,
                best_epoch=None,best_sha=None,history=history,baseline=base,final_sha=digest(final),
                within_tolerance=bool(chosen),config=digest(out/'config.json'),train_s=time.monotonic()-start,
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    if chosen:
        epoch=chosen['epoch']
        best=out/f'best{epoch}.pt'
        shutil.copyfile(out/f'epoch{epoch}.pt',best)
        assert digest(best)==digest(out/f'epoch{epoch}.pt')
        result.update(best_epoch=epoch,best_sha=digest(best))
    write(out/'selected.json',result)
    return result


def run(out,folder):
    execution=read(out/'execution.json')
    assert execution['kind']=='model'
    guard(65*10**9)
    seed()
    print('Verifying source, inputs, train/validation splits and single-factor pairs.',flush=True)
    cfg,index,specs=catalog(folder)
    train=[c for c in specs if c['split']=='train']
    valid=by_map(c for c in specs if c['split']=='validation')
    dev=by_map(c for c in specs if c['split']=='dev')
    assert len(train)==960 and len(valid)==len(dev)==10
    assert all(c['map']=='Town05' for c in valid)
    assert all(s['split'] not in ('blind','development') for s in train+valid+dev)
    plans=[order(train,epoch,SEED) for epoch in range(16,16+ROUNDS)]
    assert all(len(p)==STEPS for p in plans)
    source=freeze(out,folder,index,cfg,train,plans)
    net,opt=resume(cfg['rig'])
    print('Verified M and all AdamW moment tensors at 115000.',flush=True)
    step_seconds=trial(net,opt,train,index,out)
    monitor=loader(valid,index,2)
    probe=loader(dev,index,2)
    trial_start=time.monotonic()
    baseline=validation(net,monitor,probe,valid,dev)
    validation_seconds=time.monotonic()-trial_start
    # Include complete historical playback and the measured mixed-reader floor.
    prior=read(PARENT.parent/'execution.json')['elapsed_s']-read(PARENT.parent/'result.json')['train_s']
    replay_estimate=max(prior*len(specs)/452,2*25*len(specs)*.169)
    spent=time.time()-execution['started_unix']
    estimate=spent+STEPS*ROUNDS*(step_seconds+.005)+ROUNDS*validation_seconds+replay_estimate
    write(out/'forecast.json',dict(elapsed=spent,step=step_seconds,validation=validation_seconds,
          replay=replay_estimate,estimated_total=estimate,limit=execution['timeout_s']))
    if estimate>=execution['timeout_s']:
        raise RuntimeError('Projected duration exceeds inclusive experiment budget')
    write(out/'baseline.json',baseline)
    cap=baseline['guard']*1.02
    sampler=Sampler(plans)
    batches=loader(train,index,3,sampler)
    history=[]
    start=time.monotonic()
    with (out/'curve.csv').open('x') as log:
        print('epoch,step,lr,total,mae,structure,pair,pixels,grad,time',file=log)
        for r in range(ROUNDS):
            epoch=r+16
            sampler.index=r
            for j,(paired,inputs,target) in enumerate(batches):
                step=START+r*STEPS+j+1
                lr=rate(step-START)
                opt.param_groups[0]['lr']=lr
                x=to_device(inputs)
                if step==START+1:
                    write(out/'checked.json',dict(prefix_delta=check(net,x),config=digest(out/'config.json')))
                opt.zero_grad(set_to_none=True)
                result=step_loss(net,x,target,paired)
                result[0].backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                vals=torch.stack([*result,grad]).detach().tolist()
                print(epoch,step,lr,*vals,time.monotonic()-start,sep=',',file=log)
                if j%100==0:
                    log.flush()
                del result,x
            log.flush()
            assert step==START+(r+1)*STEPS and all(int(v['step'].item())==step for v in opt.state.values())
            rows=validation(net,monitor,probe,valid,dev)
            entry=dict(rows,epoch=epoch,step=step,eligible=rows['guard']<=cap)
            write(out/f'eval{epoch}.json',entry)
            history.append(entry)
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),epoch=epoch),out/f'epoch{epoch}.pt')
            print('Evaluated',epoch,entry['eligible'],entry['score'],flush=True)
    del batches,monitor,probe,opt
    guard(53*10**9)
    result=select(out,history,baseline,start)
    print('Selection sealed. Starting complete replays.',flush=True)
    replays=by_map(specs)
    stream=loader(replays,index,2)
    roles=[('final','final.pt')]
    if result['within_tolerance']:
        roles.insert(0,('best',"best%d.pt"%result['best_epoch']))
    for role,filename in roles:
        net.load_state_dict(torch.load(out/filename,map_location='cpu',weights_only=True)['net'],strict=True)
        result[role]=evaluate(net,replays,stream,out/role)
        assert len(result[role])==len(list((out/role).glob('*.mp4')))==len(replays)
        write(out/(role+'.json'),result[role])
    assert digest(PARENT)==WEIGHTS and all(digest(Path(p))==h for p,h in source.items())
    write(out/'result.json',result)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
