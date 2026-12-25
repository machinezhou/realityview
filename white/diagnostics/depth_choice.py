"""Offline seven-depth inventory. No model, fitting, simulation or new inputs.

Run from the repository root after sourcing white/env.sh, via bounded_run.py.
Only choose() proposes a camera and depth. All witnesses stay in evaluate().
"""
from collections import deque
from pathlib import Path
import json
import math
import subprocess
import sys

import numpy as np
import torch

from fit_data import read, sha
from temporal import target_rays
from trace_inputs import CASES, DEPTH
from trace_layers import depth_visibility, sample


STEPS = (0, -1, 1, -2, 2, -3, 3)
LAG = 3
DEVICE = 'cuda'


def project(xyz, rig):
    """Ego-relative forward, left, up to normalized equidistant pixels."""
    x, left, height = xyz.unbind(0)
    ox, oy, oz, yaw = rig.T[:, :, None, None, None]
    x, left, height = x-ox, left+oy, height-oz
    a = yaw.deg2rad()
    front = x*a.cos() - left*a.sin()
    right = -x*a.sin() - left*a.cos()
    rho = torch.hypot(right, height).clamp_min(1e-6)
    k = (2/math.pi)*torch.atan2(rho, front)/rho
    uv = torch.stack((right*k, -height*k), -1)
    return uv, (front > 0) & (uv.square().sum(-1) < 1)


def take(values, index):
    """Per-site selection on the first dimension of [choices, ..., H, W]."""
    return values.gather(0, index.expand(1, *values.shape[1:])).squeeze(0)


def colors(fish, grid, camera):
    n, slots, h, w, _ = grid.shape
    sampled = sample(fish, grid.reshape(n, slots*h, w, 2))
    return take(sampled.view(n, 3, slots, h, w), camera).transpose(0, 1)


def choose(fish, ego, d, eligible, history, rays, origin, rig):
    inv = 1/d.clamp_min(.01) + d.new_tensor(STEPS)[:, None, None]/600
    points = origin + rays[:, None]/inv.clamp_min(1e-6)
    uv, valid = project(points, rig)
    valid &= (inv > 0) & eligible
    radius = uv.square().sum(-1)
    # Lock the camera before searching. No visibility labels or target semantics.
    camera = radius[:, 0].masked_fill(~valid[:, 0], torch.inf).argmin(0)
    # argmin returns zero for an all-invalid column. No camera is selected there.
    usable = take(valid, camera) & valid[:, 0].any(0)
    raw = colors(fish, uv, camera)
    pick = control = torch.zeros_like(camera)
    if len(history) == LAG:
        prior, old_pose = history[0]
        transform = d.new_tensor(np.linalg.solve(old_pose, ego))
        old = torch.einsum('ij,jkhw->ikhw', transform[:3, :3], points)
        old += transform[:3, 3, None, None, None]
        prev, in_view = project(old, rig)
        # The two costs see exactly the same slots and camera. Guard patch borders.
        ok = valid & in_view & (radius < .98) & (prev.square().sum(-1) < .98)
        mask = take(ok, camera) & usable
        cost = torch.zeros_like(inv)
        null_motion = torch.zeros_like(inv)
        for x, y in ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)):
            off = d.new_tensor([x, y])/320
            cur = raw if x == y == 0 else colors(fish, uv+off, camera)
            cost += (cur-colors(prior, prev+off, camera)).abs().mean(1)
            null_motion += (cur-colors(prior, uv+off, camera)).abs().mean(1)
        # Equal costs prefer the centre. Without a usable comparison retain it.
        pick = cost.masked_fill(~mask, torch.inf).argmin(0)
        control = null_motion.masked_fill(~mask, torch.inf).argmin(0)
    return camera, uv, valid, usable, raw, pick, control


def evaluate(proposal, src, name, t, rays, origin, rig, extrinsics):
    camera, uv, valid, usable, raw, pick, control = proposal
    with np.load(DEPTH/name/f'{t:03}.npz') as db:
        z = torch.as_tensor(db['target'][2::4, 2::4].astype('f4'), device=DEVICE)*.01
        ref, front = project(origin+rays[:, None]*z, rig)
        vis = depth_visibility(db, extrinsics, rays, z, {})
        vis &= front[:, 0] & (ref[:, 0].square().sum(-1) < .99)
    with np.load(src/f'{t:03}_seg.npz') as seg:
        sem = torch.as_tensor(seg['semantic'][2::4, 2::4].astype('i4'), device=DEVICE)
    rgb = np.load(src/f'{t:03}_gt.npy')[2::4, 2::4]
    target = torch.as_tensor(rgb, device=DEVICE).float().permute(2, 0, 1)
    dist = ((uv-ref).norm(dim=-1)*320).masked_fill(~valid | ~vis[:, None], torch.inf)
    gap = take(dist, camera).masked_fill(~usable, torch.inf)
    base = gap[0]
    best = gap.argmin(0)
    after = take(gap, pick)
    # Offline counterfactual only. Can a colour-only label identify the right slot?
    l1 = (raw-target).abs().mean(1)
    label = l1.masked_fill(~usable, torch.inf).argmin(0)
    verified = usable[0] & take(vis, camera)
    dom = ((sem == 3) | (sem == 9)) & (z > 0) & (z < 60) & vis.any(0)
    mono = vis.sum(0) == 1
    rows = {}
    def record(prefix, mask, items):
        rows[prefix+'.n'] = mask.sum()
        for key, val in items.items():
            rows[prefix+'.'+key] = torch.where(mask, val, 0).sum(dtype=torch.float64)

    indicators = dict(verified=verified, no_center=valid.any((0, 1)) & ~usable[0],
                      in_frame_many=valid[:, 0].sum(0) >= 2,
                      center_any=(dist[:, 0] <= 2).any(0), seven_any=(dist <= 2).any((0, 1)),
                      center=base <= 2, ceiling=(gap <= 2).any(0), temporal=after <= 2,
                      stationary=take(gap, control) <= 2, rgb_label=take(gap, label) <= 2,
                      gain=(base > 2) & (after <= 2), loss=(base <= 2) & (after > 2),
                      center1=base <= 1, temporal1=after <= 1, ceiling1=(gap <= 1).any(0))
    for group, mask in [('bg', dom), ('one', dom & mono), ('many', dom & ~mono),
                        ('building', dom & (sem == 3)), ('trees', dom & (sem == 9))]:
        record(group, mask, indicators)

    count = usable.sum(0).clamp_min(1)
    avg = (raw*usable[:, None]).sum(0)/count
    outputs = dict(center=raw[0], mean=avg, temporal=take(raw, pick), nearest=take(raw, best))
    mae = {k: (v-target).abs().mean(0) for k, v in outputs.items()}
    mae['mean_of_errors'] = (l1*usable).sum(0)/count
    ref_dx = target.mean(0).diff(dim=1)
    edge = (ref_dx.abs() > 20) & (sem[:, :-1] == sem[:, 1:]) & (camera[:, :-1] == camera[:, 1:])
    contrast = {k: v.mean(0).diff(dim=1)*ref_dx.sign() for k, v in outputs.items()}
    contrast['target'] = ref_dx.abs()
    for group, subset in [('all', dom & verified), ('one', dom & verified & mono)]:
        record(group+'_pixels', subset, mae)
        record(group+'_edges', edge & subset[:, :-1] & subset[:, 1:], contrast)
    return rows


def save(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=1, allow_nan=False)


@torch.inference_mode()
def main(out):
    torch.set_num_threads(2)
    cfg_path = Path('runs/s23train/config.json')
    cfg = read(cfg_path)
    rays = target_rays(4).to(DEVICE)
    origin = rays.new_tensor([-8, 0, 6])[:, None, None, None]
    rig = rays.new_tensor([r[1:] for r in cfg['rig']])
    paths = [cfg_path, Path(__file__), Path('white/temporal.py'),
             Path('white/diagnostics/trace_layers.py'), Path('white/diagnostics/trace_inputs.py')]
    meta = dict(sha={str(p): sha(p) for p in paths}, lag=LAG, steps=STEPS,
                torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                base=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
    save(out/'config.json', meta)
    for clip in cfg['clips']:
        name = clip['name']
        if name not in CASES:
            continue
        src, dst = Path(clip['src']), Path(clip['dst'])
        assert sha(dst/'audit.json') == clip['audit']
        audit = read(dst/'audit.json')
        for k in ['manifest', 'inputs', 'review']:
            assert sha(dst/(k+'.json')) == audit[k]
        assert sha(dst/'supervision.json') == clip['labels']
        review = read(dst/'review.json')
        labels = read(dst/'supervision.json')
        frames = read(dst/'manifest.json')['frames']
        old_path = Path('runs/blur_range01', name+'.json')
        inventory = read(old_path)
        history = deque(maxlen=LAG)
        stats = []
        for t, item in enumerate(read(dst/'inputs.json')['frames']):
            sr, geom, fish = (Path(item[k]) for k in ('sr', 'geometry', 'fish'))
            assert sha(sr) == item['sr_sha'] and sha(geom) == frames[t]['geometry']
            assert sha(fish) == review[t]['fish']
            pose = read(sr)
            assert [pose['frame'], pose['ns']] == clip['times'][t]
            ego = np.array(pose['ego'])
            image = torch.as_tensor(np.load(fish), device=DEVICE).float().permute(0, 3, 1, 2)
            with np.load(geom) as g:
                d = torch.as_tensor(g['z'][2::4, 2::4], device=DEVICE).float()
                ids = torch.as_tensor(g['instance'].astype('i4'), device=DEVICE)
            same = ids[2::4, 2::4] == ids[4::8, 4::8].repeat_interleave(2, 0).repeat_interleave(2, 1)
            pred = choose(image, ego, d, same & (d > 0), history, rays, origin, rig)
            history.append((image, ego))
            pd = DEPTH/name/f'{t:03}.npz'
            assert sha(pd) == inventory['depth'][str(pd)]
            assert sha(src/f'{t:03}_gt.npy') == review[t]['gt']
            assert sha(src/f'{t:03}_seg.npz') == labels[t]['raw']
            stats.append(evaluate(pred, src, name, t, rays, origin, rig, cfg['rig']))
        assert len(stats) == 100
        keys = list(stats[0])
        values = torch.stack([torch.stack(list(s.values())) for s in stats]).cpu().numpy()
        totals = dict(zip(keys, values.sum(0)))
        for new, old in [('n', 'n'), ('center_any', 'center'), ('seven_any', 'bracket')]:
            assert abs(totals['bg.'+new]-inventory['stats']['bg.'+old]) <= 10
        for group in ('bg', 'one', 'many', 'building', 'trees'):
            r = {k.split('.')[1]: v for k, v in totals.items() if k.startswith(group+'.')}
            assert r['temporal'] == r['center']+r['gain']-r['loss']
            assert r['temporal'] <= r['ceiling'] <= r['seven_any'] <= r['n']
            assert r['ceiling'] <= r['verified']
        save(out/(name+'.json'), dict(split=clip['split'], inventory=sha(old_path), totals=totals,
                                      keys=keys, frames=values.tolist()))
        print(name, totals['bg.n'], totals['one.n'], flush=True)
    assert all((out/(n+'.json')).exists() for n in CASES)
    print('PASS', torch.cuda.max_memory_allocated())


if __name__ == '__main__':
    main(Path(sys.argv[1]))
