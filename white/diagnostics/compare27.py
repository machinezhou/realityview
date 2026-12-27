"""After selection only. Evaluate identical clocks in parent V2, parent V3 and continuation V3."""
from pathlib import Path
import sys

import numpy as np
import torch

from collect24 import read,write,digest,guard
from diagnostics import detail27
from diagnostics.report27 import verify
from expand.objective import PARENT,SEED
from expand.selection import lookup
from expand.windows import loader
from fit_data import to_device
from fit_review import write_video
from gen_trial import model
from overfit import pixels
from rebuild.reader import FrameReader
from side.train_side import scores
from temporal import sample


def fields(v):
    if not v[1]:
        return None
    return dict(mae=v[0]/v[1],pixels=int(v[1]),gradient=(v[2]+v[6])/max(v[3]+v[7],1),
                signed_strong_ratio=(v[4]+v[8])/max(v[5]+v[9],1),
                motion_residual=v[10]/max(v[11],1),motion_support=int(v[11]))


def measure(pred,truth,mask,diff,valid):
    metrics=scores(pred,truth,mask)
    selected=mask&valid
    return torch.cat((metrics,torch.stack([(diff*selected).sum(),selected.sum()]).double()))


def motion(err,grid,valid,previous):
    source=err if previous is None else torch.cat([previous,err])
    if previous is None:
        valid=valid.clone()
        valid[0]=False
        source=torch.cat([err[:1],err])
    prior=sample(source[:-1].permute(0,3,1,2),grid)
    return (prior.permute(0,2,3,1)-err).abs().mean(3),valid


def masks(tags,targets):
    _,inst,line,_,sem,_=targets
    indices=inst.cuda().long()
    cat=torch.from_numpy(tags).cuda()[torch.arange(len(tags),device='cuda')[:,None,None],indices]
    sem=sem.cuda()
    return dict(ego=indices==1,scripted=indices>1,near_side=cat==1,lead=cat==2,far=cat==3,rare=cat==4,
                background=~((sem>=12)&(sem<=19))&(sem!=11),markings=line.cuda(),sidewalk=sem==2,
                building=sem==3,vegetation=sem==9,guardrail=sem==28,wall=sem==4)


@torch.inference_mode()
def compare(stage,out):
    guard(13*10**9)
    assert read(out/'execution.json')['kind']=='model'
    cfg,result=verify(stage)
    assert result['within_tolerance']
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    catalog=Path(cfg['catalog'])
    clips=sorted([c for c in read(catalog) if c['split'] in ('validation','development','blind')],
                 key=lambda c:c['map'])
    assert len(clips)==22
    before=model(cfg['rig'],'full',48)
    after=model(cfg['rig'],'full',48)
    for net,path in [(before,PARENT),(after,stage/('best%d.pt'%result['best_epoch']))]:
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['net'],strict=True)
        net.eval()
    streams=loader(clips,catalog,2)
    totals={}
    blind_records={}
    with FrameReader('legacy') as legacy:
        for j,(pair,batch,target) in enumerate(streams):
            assert not pair
            clip=clips[j//25]
            name=clip['name']
            t=j%25*4
            if t==0:
                tags=lookup(clip)
                roles=['parent','continued']
                if 'input_sha' not in clip:
                    roles.insert(0,'legacy')
                history=dict.fromkeys(roles)
                last=dict.fromkeys(roles)
                rows={k:{} for k in roles}
                interior=[]
                video=write_video(out,name,str(1280*(len(roles)+1))+'x720')
            x=to_device(batch)
            views={'parent':x,'continued':x}
            if 'legacy' in roles:
                old=legacy.window(name,t)
                assert np.array_equal(old[0],batch[0].numpy()) and np.array_equal(old[-1],batch[-1].numpy())
                views['legacy']=to_device([torch.from_numpy(a) for a in old])
            outputs={}
            with torch.autocast('cuda',torch.bfloat16):
                for key in roles:
                    network=after if key=='continued' else before
                    outputs[key],_,history[key],grid,valid=network(views[key],history[key])
            # Use one V3 motion field and shared truth masks for all three systems.
            labels=masks(tags[t:t+4],target)
            truth=target[0].cuda().float()
            visual=[target[0].numpy()]
            for key in roles:
                pred=outputs[key].permute(0,2,3,1).float()*255
                err=pred-truth
                delta,common=motion(err,grid,valid,last[key])
                last[key]=err[-1:]
                for region,mask in labels.items():
                    value=measure(pred,truth,mask,delta,common)
                    rows[key][region]=rows[key].get(region,0)+value
                visual.append(pixels(outputs[key]))
            if clip['split']=='blind':
                for i,(mask,ids) in enumerate(zip(target[1].numpy(),batch[4].numpy(),strict=True)):
                    rgb=[f[i] for f in visual]
                    interior.append({str(k):detail27.detail(rgb,(mask==k)&(ids==k))
                                     for k in np.unique(mask) if k>1})
            strip=np.concatenate(visual,axis=2)
            video.stdin.write(strip.tobytes())
            if t==48:
                np.save(out/(name+'.npy'),strip)
            if t==96:
                video.stdin.close()
                assert video.wait()==0
                for key in roles:
                    tag=clip['split']+'/'+key
                    q=totals.setdefault(tag,{})
                    for region,values in rows[key].items():
                        v=values.cpu().numpy()
                        q[region]=q.get(region,0)+v
                        rows[key][region]=fields(v.tolist())
                write(out/(name+'.json'),dict(split=clip['split'],order=['reference',*roles],interior=interior,
                      metrics=rows,sha=digest(out/(name+'.mp4')),middle=digest(out/(name+'.npy'))))
                if clip['split']=='blind':
                    assert len(interior)==100
                    blind_records[name]=digest(out/(name+'.json'))
    groups={k:{r:fields(x.tolist()) for r,x in values.items()} for k,values in totals.items()}
    write(out/'result.json',dict(baseline=cfg['checkpoint'],selected=result['best_sha'],
          catalog=cfg['catalog_sha'],groups=groups,code=digest(Path(__file__)),updates=0,
          blind_records=blind_records,detail_code=digest(Path(detail27.__file__))))


if __name__=='__main__':
    compare(*map(Path,sys.argv[1:]))
