"""Bounded continuation of the selected M, with complete route-family rehearsal."""
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from collect24 import digest, guard, read, write
from fit import check
from fit_data import to_device
from gen_trial import model, structure, paired
from multi_data import index
from multi_train import Schedule, loader, supervised, evaluate, summary, verify_control
from side.dataset import BASE, BASE_HASH, SEED, replay_blocks, seal

PARENT = BASE.parent/'best10.pt'
WEIGHTS = '450f6bd20d312ec6aa51fe75c149d918c747b71376f50168c87d52e47658f6c5'
START = 100000
ROUNDS = 5
STEPS = 3000


def resume(rig):
    assert digest(PARENT)==WEIGHTS==read(BASE.parent/'result.json')['best_sha']
    state = torch.load(PARENT,map_location='cpu',weights_only=True)
    assert state['epoch']==10
    net = model(rig,'full',48)
    net.load_state_dict(state['net'],strict=True)
    assert sum(p.numel() for p in net.parameters())==21060913
    assert all(torch.equal(v.cpu(),state['net'][k]) for k,v in net.state_dict().items())
    opt = torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01,fused=True)
    opt.load_state_dict(state['opt'])
    assert len(opt.param_groups)==1 and opt.param_groups[0]['fused']
    assert len(opt.state)==len(state['opt']['state'])==93
    assert all(int(v['step'].item())==START for v in opt.state.values())
    for key,param in zip(state['opt']['param_groups'][0]['params'],opt.param_groups[0]['params'],strict=True):
        for field in ('exp_avg','exp_avg_sq'):
            assert torch.equal(opt.state[param][field].cpu(),state['opt']['state'][key][field])
    return net,opt


def step_loss(net,batch,targets,is_pair):
    # Same full M forward, causal sequence boundaries, supervision and coefficients as 2.4.
    size = 2 if is_pair else 4
    with torch.autocast('cuda',torch.bfloat16):
        preds = [net([x[t:t+size] for x in batch]) for t in range(0,4,size)]
    terms = torch.stack([supervised(p,[a[t*size:t*size+size] for a in targets[:4]],
                                    targets[4][t*size:t*size+size]) for t,p in enumerate(preds)]).mean(0)
    rgb = torch.cat([p[0] for p in preds])
    ss = structure(rgb,targets[0],targets[4])
    lamp,count = terms.new_zeros(()),terms.new_zeros(())
    if is_pair:
        for k in (0,1,2):
            delta,num = paired(rgb,targets[:4],k)
            lamp = lamp+delta
            count = count+num
    return terms[0]+.1*(ss+lamp),terms[1],ss,lamp,count


def view_mask(dst,start,instance):
    side = torch.zeros_like(instance,dtype=torch.bool)
    for j in range(len(instance)):
        sr = read(dst/'input'/f'{start+j:03}.json')
        for index,actor in enumerate(sr['actors'][1:],2):
            x,y,_ = actor['bottom']
            if 70<=abs(np.degrees(np.arctan2(y,x)))<=100:
                side[j] |= instance[j]==index
    return side


def scores(pred,gt,mask):
    # Inputs NHWC in 0..255. Signed luminance gradients include the silhouette.
    mae = (pred-gt).abs().mean(3)
    values = [(mae*mask).sum(),mask.sum()]
    for dim in [1,2]:
        a,b = (torch.diff(x.mean(3),dim=dim) for x in (pred,gt))
        m = mask.transpose(0,dim)
        nearby = (m[1:]|m[:-1]).transpose(0,dim)
        strong = nearby&(b.abs()>20)
        values.extend([((a-b).abs()*nearby).sum(),nearby.sum(),(a*b.sign()*strong).sum(),
                       (b.abs()*strong).sum()])
    return torch.stack(values).double()


@torch.inference_mode()
def side_metrics(net,clips,batches):
    net.eval()
    regions = {}
    for j,(flag,inputs,target) in enumerate(batches):
        assert not flag
        clip = clips[j//25]
        if j%25==0:
            history = None
            counts = torch.zeros(10,device='cuda',dtype=torch.float64)
        x = to_device(inputs)
        with torch.autocast('cuda',torch.bfloat16):
            rgb,_,history,_,_ = net(x,history)
        mask = view_mask(Path(clip['dst']),4*(j%25),target[1])
        counts += scores(rgb.permute(0,2,3,1).float()*255,target[0].float().cuda(),mask.cuda())
        if j%25==24:
            v = counts.tolist()
            regions[clip['name']] = dict(mae=v[0]/v[1],gradient=(v[2]+v[6])/(v[3]+v[7]),
                                           edge_ratio=(v[4]+v[8])/(v[5]+v[9]),pixels=int(v[1]))
    net.train()
    keys = ['mae','gradient','edge_ratio']
    return dict(clips=regions,**{k:float(np.mean([r[k] for r in regions.values()])) for k in keys})


def selection(row):
    va,side = row['validation'],row['side']
    assert all(math.isfinite(x) for x in [va['mae'],va['gradient'],side['mae'],side['gradient']])
    return va['mae']+va['gradient'],side['mae']+side['gradient']


def rate(step):
    assert 1<=step<=STEPS*ROUNDS
    return 4e-6+8e-6*(1+math.cos(math.pi*(step-1)/(STEPS*ROUNDS-1)))


def train(out,roots):
    execution = read(out/'execution.json')
    assert execution['kind']=='model'
    guard(32*10**9)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    np.random.seed(SEED)
    random.seed(SEED)
    base = read(BASE)
    assert digest(BASE)==BASE_HASH and base['seed']==SEED
    assert all(digest(Path(k))==v for k,v in base['source'].items())
    prepared = Path('runs/s24r1/prepared.json')
    assert digest(prepared)==base['prepared']
    coverage = prepared.parent/'coverage.json'
    assert digest(coverage)==read(prepared)['coverage']
    blocks = replay_blocks(base['clips'],read(coverage)['records'])
    extra,record = seal(roots,base)
    write(out/'coverage.json',record)
    print('Supplement sealed. Checking parent clips, supervision and input hashes.',flush=True)
    old,rig = index(Path('runs/s24r1/pairs'),True,Path('runs/s23/pairs'))
    assert old==base['clips'] and rig==base['rig']
    clips = old+extra
    verify_control(clips,rig,stage24=True)
    valid = [c for c in old if c['split']=='validation']
    add = [c for c in extra if c['split']=='train']
    dev = [c for c in extra if c['split']=='development']
    by_name = {c['name']:c for c in old}
    assert len(valid)==10 and len(add)==40 and len(dev)==2 and len(clips)==452
    assert len({c['name'] for c in clips})==len(clips)
    net,opt = resume(rig)
    source = dict(base['source'])
    source.update({str(p):digest(p) for p in Path('white/side').glob('*.py')})
    cfg = dict(stage='supplement',init='best10 + AdamW',checkpoint=WEIGHTS,parent=BASE_HASH,
               seed=SEED,width=48,parameters=21060913,rig=rig,source=source,clips=clips,blocks=blocks,
               start_step=START,rounds=ROUNDS,steps_per_round=STEPS,lr=[rate(1),rate(STEPS*ROUNDS)],
               parent_lr=opt.param_groups[0]['lr'],optimizer_entries=len(opt.state),torch=torch.__version__,
               device_cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),coverage=digest(out/'coverage.json'),
               selection='lowest mean side MAE + gradient within 2% Town05 MAE + gradient, otherwise report failure')
    write(out/'config.json',cfg)
    monitor = loader(valid,2)
    probe = loader(dev,2)
    baseline = dict(validation=read(BASE.parent/'eval10.json')['validation'],side=side_metrics(net,dev,probe))
    cap = selection(baseline)[0]*1.02
    write(out/'baseline.json',baseline)
    print('Loaded all model parameters and optimizer moments at step',START,flush=True)
    start = time.monotonic()
    history = []
    with (out/'curve.csv').open('x') as log:
        print('epoch,step,lr,total,mae,structure,pair,pixels,grad,time',file=log)
        for r,names in enumerate(blocks,1):
            epoch = 10+r
            train_clips = add+[by_name[k] for k in names]
            sampler = Schedule(25*len(train_clips))
            sampler.epoch = epoch
            assert len(sampler)==STEPS
            batches = loader(train_clips,3,sampler)
            for j,(is_pair,inp,target) in enumerate(batches):
                step = START+(r-1)*STEPS+j+1
                lr = rate(step-START)
                opt.param_groups[0]['lr'] = lr
                x = to_device(inp)
                if step==START+1:
                    write(out/'checked.json',dict(prefix_delta=check(net,x),config=digest(out/'config.json')))
                opt.zero_grad(set_to_none=True)
                result = step_loss(net,x,target,is_pair)
                result[0].backward()
                grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                vals = torch.stack([*result,grad]).detach().tolist()
                print(epoch,step,lr,*vals,time.monotonic()-start,sep=',',file=log)
                del result,x
            del batches
            log.flush()
            assert step==START+r*STEPS and all(int(v['step'].item())==step for v in opt.state.values())
            rows = evaluate(net,valid,monitor)
            entry = dict(epoch=epoch,step=step,clips=rows,validation=summary(rows,valid,'validation'),
                         side=side_metrics(net,dev,probe))
            value,side = selection(entry)
            entry.update(eligible=value<=cap,score=side)
            write(out/f'eval{epoch}.json',entry)
            history.append(entry)
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),epoch=epoch),out/f'epoch{epoch}.pt')
            print('Evaluated round',r,flush=True)
    del monitor,probe
    guard(25*10**9)
    # A failing tolerance can still be reviewed, but cannot be promoted as a successful update.
    chosen = min(history,key=lambda x:(not x['eligible'],x['score']))
    import shutil
    best = f"best{chosen['epoch']}.pt"
    for name,e in [('final.pt',epoch),(best,chosen['epoch'])]:
        shutil.copyfile(out/f'epoch{e}.pt',out/name)
        assert digest(out/name)==digest(out/f'epoch{e}.pt')
    result = dict(epoch=epoch,steps=step,updates=step-START,best_epoch=chosen['epoch'],history=history,
                  best_sha=digest(out/best),final_sha=digest(out/'final.pt'),baseline=baseline,
                  within_tolerance=chosen['eligible'],train_s=time.monotonic()-start,
                  peak=torch.cuda.max_memory_allocated(),config=digest(out/'config.json'))
    write(out/'selected.json',result)
    print('Selection sealed, starting full replays.',flush=True)
    batches = loader(clips,2)
    for tag,name in [('best',best),('final','final.pt')]:
        net.load_state_dict(torch.load(out/name,map_location='cpu',weights_only=True)['net'],strict=True)
        result[tag] = evaluate(net,clips,batches,out/tag)
        assert len(result[tag])==len(list((out/tag).glob('*.mp4')))==len(clips)
        write(out/(tag+'.json'),result[tag])
    assert digest(PARENT)==WEIGHTS and all(digest(Path(p))==h for p,h in source.items())
    write(out/'result.json',result)


if __name__=='__main__':
    train(Path(sys.argv[1]),[Path(p) for p in sys.argv[2:]])
