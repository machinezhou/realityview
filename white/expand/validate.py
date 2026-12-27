"""Integrity checks for a sealed mixed catalog, including all original training sources."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from collect24 import read,digest
from expand.objective import PARENT_CONFIG,PARENT
from multi_train import verify_control


def validate_clip(spec):
    src,dst=Path(spec['src']),Path(spec['dst'])
    assert digest(dst/'audit.json')==spec['audit']
    audit=read(dst/'audit.json')
    assert audit['inputs']==spec['input_sha']==digest(dst/'inputs.json')
    assert audit['labels']==spec['labels']==digest(dst/'supervision.json')
    assert audit['raw']==digest(src/'raw.json')
    raw=read(src/'raw.json')
    assert raw['job']==digest(src/'job.json') and raw['rig']==digest(src/'rig.json')
    records=read(dst/'inputs.json')['frames']
    labels=read(dst/'supervision.json')
    assert len(records)==len(labels)==len(raw['frames'])==len(spec['times'])==100
    for i,(x,y,z) in enumerate(zip(records,labels,raw['frames'],strict=True)):
        assert [x['frame'],x['ns']]==spec['times'][i]
        assert digest(dst/'input'/f'{i:03}.json')==x['sr_sha']
        assert digest(dst/f'{i:03}.npz')==y['mask']
        assert z['raw']['fish']==x['fish'] and z['raw']['gt']==y['gt']
        assert z['source']==digest(src/f'{i:03}.json') and z['controls']==digest(src/f'{i:03}_labels.json')
    return spec['name']


def variants(specs):
    by_name={s['name']:s for s in specs}
    assert len(by_name)==len(specs)
    for spec in specs:
        if spec['name']==spec['group']:
            continue
        other=by_name[spec['group']]
        assert other['map']==spec['map'] and other['split']==spec['split']=='train'
        src,base=map(lambda s:Path(s['src']),(spec,other))
        a,b=[read(p/'job.json') for p in (src,base)]
        assert a['index']==b['index'] and a['road']==b['road'] and a['sign']==b['sign']
        assert a['variant']==b['variant']
        if a['variant']=='lamp':
            assert spec['paired_with']==other['name'] and a['lamp']=='off' and a['weather']==b['weather']
        elif a['variant']=='sun':
            assert a['weather'][0]!=b['weather'][0] and a['weather'][1:]==b['weather'][1:]
        elif a['variant']=='empty':
            assert a['vacant'] and a['weather']==b['weather']
        else:
            raise ValueError(a['variant'])
        for i in range(100):
            x,y=[read(p/f'{i:03}.json') for p in (src,base)]
            assert x['ego_request']==y['ego_request']
            assert len(y['poses'])-len(x['poses'])==int(a['variant']=='empty')
            np.testing.assert_allclose(x['poses'],y['poses'][:len(x['poses'])],atol=.0002,rtol=0)


def catalog(folder):
    index=folder/'catalog.json'
    meta=read(folder/'sealed.json')
    assert meta['stage']=='full' and digest(index)==meta['catalog']
    assert all(digest(Path(root)/'receipt.json')==h for root,h in meta['receipts'].items())
    assert digest(folder/'coverage.json')==meta['coverage']
    assert PARENT_CONFIG==meta['config']==digest(PARENT.parent/'config.json')
    cfg=read(PARENT.parent/'config.json')
    assert all(digest(Path(k))==v for k,v in cfg['source'].items())
    specs=read(index)
    assert specs[:452]==cfg['clips'] and len(specs)==len(set(s['name'] for s in specs))==992
    verify_control(specs[:452],cfg['rig'],stage24=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(list(pool.map(validate_clip,specs[452:])))==540
    variants(specs[452:])
    return cfg,index,specs


def trial(net,opt,train,index,out):
    """Time full backward passes on shuffled windows without applying an optimizer update."""
    import time
    import torch
    from expand.objective import START,STEPS,ROUNDS,step_loss
    from expand.windows import loader,order
    from fit_data import to_device
    from collect24 import write
    from collections import Counter
    active=[]
    seen=Counter()
    for idx in order(train,16):
        clip=train[idx%STEPS//25]
        key=clip['map'],'input_sha' in clip
        if seen[key]<12:
            active.append(idx)
            seen[key]+=1
    state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    before=time.monotonic()
    stream=loader(train,index,3,active)
    times=[]
    previous=before
    for i,(pair,inp,target) in enumerate(stream):
        x=to_device(inp)
        opt.zero_grad(set_to_none=True)
        loss=step_loss(net,x,target,pair)[0]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        torch.cuda.synchronize()
        now=time.monotonic()
        times.append(now-previous)
        previous=now
        del loss,x
    del stream
    opt.zero_grad(set_to_none=True)
    assert len(times)==len(active)
    assert all(torch.equal(v.cpu(),state[k]) for k,v in net.state_dict().items())
    assert all(int(v['step'].item())==START for v in opt.state.values())
    write(out/'backward.json',dict(indices=active,elapsed=times,median=float(np.median(times)),
          mean=float(np.mean(times)),projected_steps=STEPS*ROUNDS,peak_allocated=torch.cuda.max_memory_allocated(),
          peak_reserved=torch.cuda.max_memory_reserved(),updates=0))
    return float(np.median(times))
