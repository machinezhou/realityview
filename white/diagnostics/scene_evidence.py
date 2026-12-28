"""Audit frozen CARLA inputs, visibility, line hints and retained detail with no learning.

Run under bounded_run.py. Archived replay depths and GT are opened only for scoring.
"""
from collections import defaultdict
from pathlib import Path
import argparse

import numpy as np
import torch
from torch.nn import functional as F

from collect24 import digest, guard, read, write
from diagnostics.compare24 import checkpoint
from diagnostics.layer_readout import Recorder, STAGE
from diagnostics.side_validation import verify
from fit_data import to_device
from multi_train import loader
from overfit import pixels
from temporal import target_rays
from trace_layers import depth_visibility

NAMES = ('side4p059', 'side4p069', 'validation', 'valcurve', 'm5r02')
DEPTH = Path('runs/trace_depth01')
VERSIONS = ('normal', 'no_marking_channels', 'no_detail_injection')


def verify_sources(c, rig):
    verify(c)
    dst, src = Path(c['dst']), Path(c['src'])
    assert digest(dst/'inputs.json') == read(dst/'audit.json')['inputs']
    meta = read(dst/'inputs.json')
    assert meta['rig'] == rig == read(src.parent/'rig.json')['rig']
    for t, (f, item) in enumerate(zip(read(dst/'manifest.json')['frames'], meta['frames'], strict=True)):
        raw = src/f'{t:03}.json'
        assert digest(raw) == f['source']
        a = read(raw)
        assert a['exposure_ns'] == [a['ns']]*4
        assert c['times'][t] == [a['frame'], a['ns']] == [item['frame'], item['ns']]
        for field, path in [('sr', dst/'input'/raw.name), ('geometry', dst/'input'/f'{t:03}.npz'),
                            ('fish', src/f'{t:03}_fish.npy')]:
            assert Path(item[field]).resolve() == path.resolve()
        assert digest(Path(item['sr'])) == item['sr_sha']
    return digest(dst/'inputs.json')


def check_tensors(inp, x, r, reset):
    fish, z, n, sem, ids, motion, attr, signals = x
    assert fish.shape == (4,4,3,640,640) and z.shape == (4,720,1280)
    assert torch.equal(((fish+1)*127.5).round().byte().permute(0,1,3,4,2),inp[0].cuda())
    for i in (1,2,3,4,5,6,7):
        v = x[i].permute(0,2,3,1) if i in (2,5,6) else x[i]
        assert torch.equal(v,inp[i].cuda()) and torch.isfinite(v).all()
    good = z > 0
    assert z.min()>=0 and torch.equal(good,sem>0) and torch.equal(good,attr[:,3]&1>0)
    assert torch.equal(sem==2,(ids>0)&(ids<1024))
    valid = attr[:,3]&2>0
    assert not (reset and valid[0].any()) and not ((motion!=0)&~valid[:,None]).any()
    assert ((n.square().sum(1)-1).abs()*good).max()<.005
    assert torch.equal(r['B3'][:,10:12],attr[:,1:3]/attr.new_tensor([3,255])[None,:,None,None])
    assert r['B3'].shape==(4,24,720,1280) and torch.isfinite(r['B3']).all()
    assert (signals[:,:3]<=signals[:,3:]).all()


def range_from_ego(rays, depth):
    """Horizontal distance to ego ground centre from optical-axis z."""
    return torch.hypot(rays[0]*depth-8, rays[1]*depth)


def measure(sums, name, region, rgb, gt, line=None):
    """For surfaces require both pixels inside. For stripes require a transition to road."""
    box = sums[name]
    box['pixels'] += region.sum().double()
    error = (rgb-gt).abs().mean(2)
    box['error'] += (error*region).sum((1,2,3)).double()
    intensity, ref = rgb.mean(2), gt.mean(1)
    for dim in (-1,-2):
        edge = ref.diff(dim=dim)
        def ends(m):
            return m.narrow(dim,0,m.size(dim)-1),m.narrow(dim,1,m.size(dim)-1)
        a,b = ends(region)
        support = a&b
        if line is not None:
            l,r = ends(line)
            support = (a&r)|(b&l)
        strong = (edge.abs()>20)&support
        box['edges'] += strong.sum().double()
        box['contrast'] += (edge.abs()*strong).sum().double()
        box['signed'] += (intensity.diff(dim=dim)*(edge.sign()*strong)).sum((1,2,3)).double()


def grouped(sums):
    return {k:{n:v.tolist() for n,v in vals.items()} for k,vals in sums.items()}


def distances(net, rig, c, start, r, hashes):
    # The projection uses the archived sensor geometry only as an independent evaluator.
    depth, visible = [], []
    for t in range(start,start+4):
        path = DEPTH/c['name']/f'{t:03}.npz'
        hashes.append(digest(path))
        with np.load(path) as db:
            a = read(Path(c['src'])/f'{t:03}.json')
            assert int(db['frame'])==a['frame'] and np.array_equal(db['poses'],a['poses'])
            z = torch.as_tensor(db['target'].astype('f4'),device='cuda')*.01
            depth.append(z)
            visible.append(depth_visibility(db,rig,net.fine_rays,z[2::4,2::4],{}))
    z = torch.stack(depth)
    uv,front = net.surround.project_depth(z[:,None,2::4,2::4],net.fine_rays)
    vis = torch.stack(visible)&front[:,:,0]&(uv[:,:,0].square().sum(-1)<.99)
    best = r['mass'].argmax(1,keepdim=True)
    error = (r['fineGrid']-uv[:,:,0]).norm(dim=-1)*320
    close = (vis & (error<=2) & (r['mass']>0)).gather(1,best).squeeze(1)
    return z, vis.any(1), close


def collect(sums, net, rig, c, t, r, x, outputs, targets, rays, hashes):
    gt = targets[0].cuda().permute(0,3,1,2).float()
    sem, car, line_label = [targets[i].cuda() for i in (4,1,2)]
    covered = (x[6][:,2]>0)&(sem==24)
    white = covered & (gt.amax(1)-gt.amin(1)<20) & (gt.mean(1)>100)
    measure(sums,'white',white,outputs,gt,sem==1)
    measure(sums,'ego',car==1,outputs,gt)
    measure(sums,'others',car>1,outputs,gt)
    sums['white']['label'] += (white & line_label).sum().double()
    if c['split']=='development':
        side = torch.zeros_like(car,dtype=torch.bool)
        for j in range(4):
            for k,item in enumerate(read(Path(c['dst'])/'input'/f'{t+j:03}.json')['actors'][1:],2):
                u,v,_ = item['bottom']
                if 70<=abs(np.degrees(np.arctan2(v,u)))<=100:
                    side[j] |= car[j]==k
        measure(sums,'side',side,outputs,gt)
        sums['side']['intersection'] += (side & (car==x[4])).sum().double()
        return
    z,vis,hit = distances(net,rig,c,t,r,hashes)
    radius = range_from_ego(rays,z)
    for title,lo,hi in [('near',0,15),('middle',15,30),('far',30,60)]:
        area = (radius>=lo)&(radius<hi)&(z>0)&(z<655.35)
        for code,label in [(3,'building'),(9,'vegetation')]:
            mask = (sem==code)&area
            key = label+'_'+title
            measure(sums,key,mask,outputs,gt)
            fine = mask[:,2::4,2::4]
            sums[key]['sites'] += fine.sum().double()
            sums[key]['visible'] += (fine&vis).sum().double()
            sums[key]['hit'] += (fine&hit).sum().double()
            sums[key]['missing'] += (mask&(x[1]==0)).sum().double()


def tail(net, r, skip):
    low = F.interpolate(r['G1'],size=skip.shape[-2:],mode='bilinear',align_corners=False)
    return net.rgb(net.up4(torch.cat((low,skip),1))).float().sigmoid()


@torch.inference_mode()
def run(out):
    assert read(out/'execution.json')['kind']=='model'
    guard(1_000_000_000)
    cfg = read(STAGE/'config.json')
    assert all(digest(Path(k))==v for k,v in cfg['source'].items())
    assert cfg['seed']==4127 and cfg['torch']==torch.__version__
    torch.manual_seed(4127)
    torch.set_num_threads(2)
    clips = [next(c for c in cfg['clips'] if c['name']==k) for k in NAMES]
    assert [c['split'] for c in clips]==['development']*2+['validation']*3
    rig = cfg['rig']
    net,record = checkpoint(STAGE,rig)
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    assert record['config']==digest(STAGE/'config.json') and record['best_epoch']==15
    paths = [Path(__file__),*[Path('white/diagnostics')/(k+'.py') for k in
             ('layer_readout','side_validation','compare24','trace_layers','trace_inputs')]]
    write(out/'plan.json',dict(source={p.name:digest(p) for p in paths},seed=4127,updates=0,
          weights=record['best_sha'],base=record['config'],precision='BF16 autocast',
          inputs={c['name']:verify_sources(c,rig) for c in clips},order=VERSIONS,
          distances=[0,15,30,60],clips=clips))
    rays = target_rays(1).cuda()
    reader = Recorder(net)
    results = {}
    for step,(paired,inp,targets) in enumerate(loader(clips,2)):
        assert not paired
        idx,window = divmod(step,25)
        c = clips[idx]
        name = c['name']
        if not window:
            normal = erased = None
            sums = defaultdict(lambda:defaultdict(int))
            hashes = []
        x = to_device(inp)
        r,normal = reader(x,normal)
        check_tensors(inp,x,r,window==0)
        # Two independent interventions. Neither edits the model or its saved parameters.
        erased_input = list(x)
        erased_input[6] = x[6].clone()
        erased_input[6][:,1:3] = 0
        with torch.autocast('cuda',torch.bfloat16):
            if window==14:
                assert torch.equal(tail(net,r,r['G3']),r['H2'])
            no_detail = tail(net,r,r['B5'])
            no_paint,_,erased,_,_ = net(erased_input,erased)
        outputs = torch.stack((r['H2'],no_paint,no_detail))*255
        collect(sums,net,rig,c,window*4,r,x,outputs,targets,rays,hashes)
        if window==14:
            stored = np.load(Path('runs/sideVal01')/(name+'_14.npy'),mmap_mode='r')
            assert np.array_equal(pixels(r['H2']),stored[:,:,2560:])
            assert np.array_equal(targets[0].numpy(),stored[:,:,:1280])
            np.save(out/(name+'.npy'),outputs.round().byte().permute(0,1,3,4,2).cpu().numpy())
            if c['split']=='development':
                np.savez(out/(name+'_grids.npz'),**{k:r[k][0].float().cpu().numpy()
                    for k in ['mass','G2','coarseGrid','weights','fineGrid','fineOK']})
        if window==24:
            results[name]=dict(frames=100,depth=hashes,sums=grouped(sums))
            print(name,'PASS',flush=True)
    write(out/'report.json',dict(plan=digest(out/'plan.json'),clips=results,
        artifacts={p.name:digest(p) for p in out.glob('*.np*')},peak=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    run(ap.parse_args().out)
