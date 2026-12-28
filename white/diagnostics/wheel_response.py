"""Frozen, paired replays with and without non-ego wheel geometry, without weight changes."""
from pathlib import Path
import argparse

import numpy as np
import torch
from PIL import Image

from collect24 import digest, guard, read, write
from diagnostics.compare24 import checkpoint
from diagnostics.scene_evidence import STAGE, verify_sources
from fit_data import to_device
from multi_train import loader
from overfit import pixels


def update(inputs,patches,rows):
    copy=list(inputs)
    for j in range(1,7):
        copy[j]=copy[j].clone()
    mask=np.zeros((4,720,1280),bool)
    for i,(path,rec) in enumerate(zip(patches,rows,strict=True)):
        assert digest(path)==rec['digest']
        with np.load(path) as changes:
            indices=changes['indices']
            mask[i].flat[indices]=changes['changed']
            assert int(mask[i].sum())==rec['support']
            y,x=np.unravel_index(indices,(720,1280))
            for k,field in enumerate(['z','n','c','k','m','a'],1):
                copy[k][i].numpy()[y,x]=changes[field]
    assert torch.equal(copy[1]!=inputs[1],torch.from_numpy(mask))
    assert torch.equal(copy[1]>0,copy[3]>0)
    return copy,mask


def keep(out,key,img):
    Image.fromarray(img).save(out/(key+'.webp'),lossless=True)
    assert np.array_equal(img,np.array(Image.open(out/(key+'.webp'))))


def stats(a,b,gt,area):
    colors=np.stack([a[area],b[area],gt[area]]).astype('i2')
    return [int(area.sum()),*[int(abs(colors[i]-colors[j]).sum()) for i,j in ((0,1),(0,2),(1,2))]]


def average(rows):
    n,*counts=map(int,np.sum(rows,axis=0))
    return dict(pixels=n,delta=counts[0]/(3*n),baseline=counts[1]/(3*n),removed=counts[2]/(3*n)) if n else dict(pixels=0)


@torch.inference_mode()
def run(baseline,geometry,out):
    guard(500_000_000)
    assert read(out/'execution.json')['kind']=='model'
    assert all(read(p/'execution.json')['exit_code']==0 for p in (baseline,geometry))
    changes=read(geometry/'report.json')
    plan=read(baseline/'plan.json')
    assert changes['plan']==digest(baseline/'plan.json')==read(baseline/'report.json')['plan']
    assert all(digest(Path(k))==v for k,v in changes['files'].items())
    assert digest(STAGE/'config.json')==plan['base']
    cfg=read(STAGE/'config.json')
    assert all(digest(Path(k))==v for k,v in cfg['source'].items())
    assert all(digest(Path('white/diagnostics')/k)==v for k,v in plan['source'].items())
    assert plan['seed']==4127 and cfg['torch']==torch.__version__
    torch.set_num_threads(2)
    torch.manual_seed(plan['seed'])
    net,info=checkpoint(STAGE,cfg['rig'])
    assert info['best_sha']==plan['weights'] and not net.training
    assert not any(p.requires_grad for p in net.parameters())
    for c in plan['clips']:
        assert verify_sources(c,cfg['rig'])==plan['inputs'][c['name']]
    write(out/'plan.json',dict(seed=plan['seed'],weights=plan['weights'],updates=0,source=digest(Path(__file__)),
        baseline=changes['plan'],patches=digest(geometry/'report.json'),keys=['pixels','sum_abs_delta','sum_abs_normal_error','sum_abs_removed_error']))
    result={}
    for step,(paired,inputs,targets) in enumerate(loader(plan['clips'],2)):
        assert not paired
        i,w=divmod(step,25)
        start=w*4
        name=plan['clips'][i]['name']
        if w==0:
            normal=removed=None
            groups={key:[] for key in ['wheel','wheel_on_target_vehicle','other_vehicle','rest']}
        paths=[geometry/name/f'{t:03}.npz' for t in range(start,start+4)]
        edited,mask=update(inputs,paths,changes['clips'][name][start:start+4])
        with torch.autocast('cuda',torch.bfloat16):
            first,_,normal,_,_=net(to_device(inputs),normal)
            second,_,removed,_,_=net(to_device(edited),removed)
        assert torch.isfinite(first).all() and torch.isfinite(second).all()
        a,b=pixels(first),pixels(second)
        if w==14:
            assert np.array_equal(a,np.load(baseline/(name+'.npy'),mmap_mode='r')[0])
            np.save(out/(name+'.npy'),b)
        gt=targets[0].numpy()
        car=targets[1].numpy()
        area=(car>1)&(car==inputs[4].numpy())
        for j in range(4):
            for key,region in zip(groups,[mask[j],mask[j]&area[j],area[j]&~mask[j],~area[j]&~mask[j]],strict=True):
                groups[key].append(stats(a[j],b[j],gt[j],region))
        if name=='side4p059' and w==14:
            keep(out,'without',b[0])
            diff=np.abs(a[0].astype('i2')-b[0]).mean(2)
            keep(out,'delta',np.uint8(np.clip(diff[:,:,None]*np.array([5.,3.,1.]),0,255)))
            z=edited[1][0].numpy()
            n=edited[2][0].numpy().astype('f4')
            gray=np.clip(.45+.38*n[:,:,2]-.24*n[:,:,0]+.13*n[:,:,1],.12,1)*(.45+.55*np.exp(-z/26))
            keep(out,'geometry',np.where((z>0)[:,:,None],np.round(255*gray[:,:,None]),[8,15,28]).astype('u1'))
            write(out/'example.json',dict(wheel=average(groups['wheel'][56:57]),original=a[0,532,892].tolist(),
                removed=b[0,532,892].tolist(),reference=gt[0,532,892].tolist(),changed=bool(mask[0,532,892])))
        if w==24:
            result[name]=dict(groups=groups,totals={k:average(r) for k,r in groups.items()})
            print(name,result[name]['totals']['wheel'],flush=True)
    write(out/'report.json',dict(plan=digest(out/'plan.json'),clips=result,
        artifacts={p.name:digest(p) for p in out.iterdir() if p.suffix in ['.npy','.webp'] or p.name=='example.json'}))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ('baseline','geometry','out'):
        ap.add_argument(key,type=Path)
    run(*vars(ap.parse_args()).values())
