"""Fixed-budget isolated selector trial. Run via bounded_run.py from the repository root."""
import argparse
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from depth_choice import DEPTH, LAG, STEPS, depth_visibility, project, read, save, sha, target_rays
from depth_selector import REJECT, Selector, observe, permutation, predict


TRAIN = ('city', 'cross')
VALIDATION = ('validation', 'valcurve', 'm5r02')
REFERENCE = Path('runs/depth_choice02')
CONFIG = Path('runs/s23train/config.json')
SEED = 4127
EPOCHS = 10
BATCH = 2048
LR = .002
GROUPS = ('bg', 'one', 'many', 'building', 'trees')


@dataclass
class Witness:
    gap: torch.Tensor
    groups: dict
    verified: torch.Tensor

    def labels(self, valid):
        # Missing verification and 1 < gap <= 2 carry no training signal.
        supervised = (self.groups['bg'] & self.verified)[:, None] & valid
        known = supervised & ((self.gap <= 1) | (self.gap > 2))
        return torch.where(known, (self.gap <= 1).to(torch.int8), -1)


class Dataset:
    def __init__(self):
        cfg = read(CONFIG)
        prior = read(REFERENCE/'config.json')
        for path, digest in prior['sha'].items():
            assert sha(Path(path)) == digest, path
        assert list(STEPS) == prior['steps'] and LAG == prior['lag']
        self.clips = {c['name']: c for c in cfg['clips'] if c['name'] in TRAIN+VALIDATION}
        assert len(self.clips) == len(TRAIN+VALIDATION)
        for name, c in self.clips.items():
            expected = ('train', 'Town03') if name in TRAIN else ('validation', 'Town05')
            assert (c['split'], c['map']) == expected and len(c['times']) == 100
        self.rays = target_rays(4).cuda()
        self.origin = self.rays.new_tensor([-8, 0, 6])[:, None, None, None]
        self.rig = self.rays.new_tensor([r[1:] for r in cfg['rig']])
        self.extrinsics = cfg['rig']

    def frames(self, name):
        """Yield input observations before opening any corresponding target arrays."""
        clip = self.clips[name]
        dst = Path(clip['dst'])
        assert sha(dst/'audit.json') == clip['audit']
        audit = read(dst/'audit.json')
        for key in ('manifest', 'inputs', 'review'):
            assert sha(dst/(key+'.json')) == audit[key]
        frames = read(dst/'manifest.json')['frames']
        review = read(dst/'review.json')
        history = deque(maxlen=LAG)
        items = read(dst/'inputs.json')['frames']
        assert len(items) == 100
        for t, item in enumerate(items):
            sr, geom, fish = [Path(item[k]) for k in ('sr', 'geometry', 'fish')]
            assert sha(sr) == item['sr_sha'] and sha(geom) == frames[t]['geometry']
            assert sha(fish) == review[t]['fish']
            pose = read(sr)
            assert [pose['frame'], pose['ns']] == clip['times'][t] and item['t'] == t
            if t:
                assert abs(pose['ns']-clip['times'][t-1][1]-100_000_000) <= 2
            ego = np.array(pose['ego'])
            image = torch.as_tensor(np.load(fish), device='cuda').float().permute(0, 3, 1, 2)
            with np.load(geom) as g:
                d = torch.as_tensor(g['z'][2::4, 2::4], device='cuda').float()
                ids = torch.as_tensor(g['instance'].astype('i4'), device='cuda')
            same = ids[2::4, 2::4] == ids[4::8, 4::8].repeat_interleave(2, 0).repeat_interleave(2, 1)
            obs = observe(image, ego, d, same & (d > 0), history, self.rays, self.origin, self.rig)
            history.append((image, ego))
            yield t, obs

    def witnesses(self, name):
        clip = self.clips[name]
        src = Path(clip['src'])
        path = Path(clip['dst'])/'supervision.json'
        assert sha(path) == clip['labels']
        labels = read(path)
        old_path = Path('runs/blur_range01', name+'.json')
        base = read(REFERENCE/(name+'.json'))
        assert sha(old_path) == base['inventory']
        inventory = read(old_path)['depth']
        for t in range(100):
            pd = DEPTH/name/f'{t:03}.npz'
            seg = src/f'{t:03}_seg.npz'
            assert sha(pd) == inventory[str(pd)] and sha(seg) == labels[t]['raw']
            with np.load(pd) as db:
                assert int(db['frame']) == clip['times'][t][0]
                z = torch.as_tensor(db['target'][2::4, 2::4].astype('f4'), device='cuda')*.01
                ref, front = project(self.origin+self.rays[:, None]*z, self.rig)
                vis = depth_visibility(db, self.extrinsics, self.rays, z, {})
                vis &= front[:, 0] & (ref[:, 0].square().sum(-1) < .99)
            with np.load(seg) as data:
                sem = torch.as_tensor(data['semantic'][2::4, 2::4].astype('i4'), device='cuda')
            yield t, ref[:, 0], vis, z, sem, dict(zip(base['keys'], base['frames'][t]))


def score_reference(obs, record, t):
    index, ref, vis, z, sem, baseline = record
    assert index == t
    sites = torch.arange(len(obs.camera), device=z.device)
    visible = vis.flatten(1)[obs.camera, sites]
    verified = obs.valid[:, 0] & visible
    reference = ref.flatten(1, 2)[obs.camera, sites]
    distance = (obs.uv-reference[:, None]).norm(dim=-1)*320
    gap = distance.masked_fill(~(obs.valid & verified[:, None]), torch.inf)
    dom = ((sem == 3) | (sem == 9)) & (z > 0) & (z < 60) & vis.any(0)
    mono = vis.sum(0) == 1
    groups = dict(bg=dom, one=dom & mono, many=dom & ~mono,
                  building=dom & (sem == 3), trees=dom & (sem == 9))
    groups = {k: v.flatten() for k, v in groups.items()}
    # Exact equality with the frozen denominator, baseline and ceiling at both radii.
    counts = dict(n=torch.ones_like(verified), verified=verified,
                  center1=gap[:, 0] <= 1, center=gap[:, 0] <= 2,
                  ceiling1=(gap <= 1).any(1), ceiling=(gap <= 2).any(1))
    checks = {g+'.'+k: (v & mask).sum() for g, mask in groups.items() for k, v in counts.items()}
    for k, n in zip(checks, torch.stack(list(checks.values())).tolist()):
        assert n == baseline[k], (t, k, n, baseline[k])
    return Witness(gap, groups, verified)


def training_cache(data):
    parts = []
    summary = {}
    for name in TRAIN:
        refs = data.witnesses(name)
        counts = Counter()
        for t, obs in data.frames(name):
            truth = score_reference(obs, next(refs), t)
            y = truth.labels(obs.valid)
            used = (y >= 0).any(1)
            assert not (used & ~truth.verified).any()
            counts.update(frames=1, verified=int((truth.groups['bg'] & truth.verified).sum()),
                          sites=int(used.sum()), positive=int((y == 1).sum()), negative=int((y == 0).sum()))
            parts.append(tuple(x[used].cpu() for x in (obs.rgb, obs.geometry, y)))
        summary[name] = dict(counts)
    rgb, geo, labels = [torch.cat(column).cuda() for column in zip(*parts)]
    return rgb, geo, labels, summary


def fit(model, data, out):
    rgb, geo, labels, counts = training_cache(data)
    weight = (labels == 0).sum().float()/(labels == 1).sum()
    assert 0 < weight.item() < float('inf')
    save(out/'training.json', dict(counts=counts, pos_weight=weight.item(), sites=len(labels)))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    steps = (len(labels)+BATCH-1)//BATCH
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps*EPOCHS, eta_min=LR/10)
    order = torch.Generator().manual_seed(SEED)
    model.train()
    with (out/'curve.jsonl').open('x') as stream:
        for epoch in range(1, EPOCHS+1):
            start = time.monotonic()
            ids = torch.randperm(len(labels), generator=order)
            digest = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
            totals = torch.zeros(5, device='cuda', dtype=torch.float64)
            for idx in ids.cuda().split(BATCH):
                y = labels[idx]
                known = y >= 0
                opt.zero_grad(set_to_none=True)
                scores = model(rgb[idx], geo[idx])
                losses = F.binary_cross_entropy_with_logits(scores, (y == 1).float(),
                                                           pos_weight=weight, reduction='none')
                value = (losses*known).sum()/known.sum()
                value.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                schedule.step()
                totals += torch.stack((value.detach()*known.sum(), known.sum(),
                                       ((scores >= 0) & (y == 1)).sum(),
                                       ((scores >= 0) & (y == 0)).sum(), norm))
            loss, n, tp, fp, grad = totals.tolist()
            assert n == sum(v['positive']+v['negative'] for v in counts.values())
            row = dict(epoch=epoch, order=digest, loss=loss/n, tp=tp, fp=fp, grad=grad/steps,
                       lr_next=opt.param_groups[0]['lr'], elapsed=time.monotonic()-start)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    with (out/'final.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), epoch=EPOCHS, seed=SEED), stream)


def outcomes(truth, picked, shuffled, scores, obs, order):
    """Keep invalid and rejected sites in every applicable denominator."""
    gap = truth.gap
    def distance(slot):
        d = gap.gather(1, slot.clamp_min(0)[:, None]).squeeze(1)
        return d.masked_fill(slot == REJECT, torch.inf)
    selected = distance(picked)
    moved = distance(shuffled)
    top = scores.masked_fill(~obs.valid, -torch.inf).argmax(1)
    reject = picked == REJECT
    result = dict(n=torch.ones_like(reject), keep=picked == 0, change=picked > 0,
                  reject=reject, no_camera=~obs.valid[:, 0], verified=truth.verified,
                  no_witness=~truth.verified & ~reject, permuted=order != torch.arange(len(order), device=order.device),
                  decision_changed=shuffled != picked)
    for radius in (1, 2):
        center = gap[:, 0] <= radius
        hit = selected <= radius
        covered = (gap <= radius).any(1)
        events = dict(center=center, hit=hit, preserved=center & hit, gain=~center & hit,
                      loss=center & ~hit, loss_reject=center & reject,
                      loss_change=center & ~hit & ~reject, still_wrong=~center & ~hit,
                      covered=covered, reject_covered=covered & reject,
                      shuffled=moved <= radius, top=distance(top) <= radius)
        result.update({k+str(radius): v for k, v in events.items()})
    grouped = torch.stack([torch.stack([(v & mask).sum() for v in result.values()])
                           for mask in truth.groups.values()]).tolist()
    rows = {g: dict(zip(result, counts)) for g, counts in zip(truth.groups, grouped)}
    for r in rows.values():
        assert r['keep'] + r['change'] + r['reject'] == r['n']
        for k in ('1','2'):
            assert r['hit'+k] == r['preserved'+k]+r['gain'+k]
            assert r['loss'+k] == r['loss_reject'+k]+r['loss_change'+k]
            assert r['center'+k] == r['preserved'+k]+r['loss'+k]
            assert r['hit'+k]+r['loss'+k]+r['still_wrong'+k] == r['n']
            assert r['hit'+k] <= r['covered'+k]-r['reject_covered'+k]
    return rows


def aggregate(items):
    groups = {g: Counter() for g in GROUPS}
    for item in items:
        for g in groups:
            groups[g].update(item[g])
    for k, v in groups['bg'].items():
        assert groups['one'][k]+groups['many'][k] == v
        assert groups['building'][k]+groups['trees'][k] == v
    return groups


def verdict(clips):
    train = aggregate([clips[n] for n in TRAIN])
    val = aggregate([clips[n] for n in VALIDATION])
    one = val['one']
    checks = {}
    for k in ('1','2'):
        # Compare integer counts, without rounding the baseline or the deltas.
        checks['one_gain_'+k] = 100*(one['hit'+k]-one['center'+k]) >= 5*one['n']
        checks['many_no_loss_'+k] = val['many']['hit'+k] >= val['many']['center'+k]
        for n in VALIDATION:
            row = clips[n]['one']
            checks[n+'_one_no_loss_'+k] = row['hit'+k] >= row['center'+k]
    checks['permutation'] = 100*(one['hit1']-one['shuffled1']) >= 2*one['n']
    return dict(train=train, validation=val, clips=clips, checks=checks,
                selection='PASS' if all(checks.values()) else 'FAIL')


@torch.no_grad()
def replay(data, model, out):
    clips = {}
    for i, name in enumerate(TRAIN+VALIDATION):
        rng = np.random.default_rng(SEED+1+i)
        refs = data.witnesses(name)
        rows, decisions = [], []
        for t, obs in data.frames(name):
            # Both decisions are final before the evaluation witness is read.
            pick, scores = predict(model, obs)
            order = permutation(obs, rng)
            shuffled, _ = predict(model, obs, order)
            if t == 0:
                identity = torch.arange(len(pick), device=pick.device)
                assert torch.equal(predict(model, obs, identity)[1], scores)
            truth = score_reference(obs, next(refs), t)
            rows.append(outcomes(truth, pick, shuffled, scores, obs, order))
            camera = obs.camera.masked_fill(~obs.valid[:, 0], -1)
            decisions.append(torch.stack([camera, pick, shuffled]).view(3, 180, 320).to(torch.int8).cpu())
        clips[name] = aggregate(rows)
        save(out/(name+'.json'), dict(frames=rows, totals=clips[name]))
        with (out/(name+'.npy')).open('xb') as stream:
            np.save(stream, torch.stack(decisions).numpy())
        print(name, 'done', flush=True)
    return verdict(clips)


@torch.no_grad()
def preflight(data, model):
    # Test the complete path, with zero optimizer steps and no validation clips.
    toy = torch.tensor([[0., 1., 1.01, 2., 2.01, 4., 5.]], device='cuda')
    yes = torch.ones(1, dtype=torch.bool, device='cuda')
    valid = torch.ones_like(toy, dtype=torch.bool)
    valid[0, -1] = False
    w = Witness(toy, {'bg': yes}, yes)
    assert w.labels(valid).tolist() == [[1, 1, -1, -1, 0, 0, -1]]
    w.verified = ~yes
    assert (w.labels(valid) == -1).all()
    for name in TRAIN:
        rng = np.random.default_rng(SEED)
        refs = data.witnesses(name)
        for t, obs in data.frames(name):
            assert bool(obs.past_valid.any()) == (t >= LAG)
            order = permutation(obs, rng)
            pick, s = predict(model, obs)
            shuffled, _ = predict(model, obs, order)
            truth = score_reference(obs, next(refs), t)
            outcomes(truth, pick, shuffled, s, obs, order)
            # Even destroying every label must have no effect on forward decisions.
            truth.gap.fill_(torch.inf)
            truth.verified.zero_()
            assert torch.equal(s, predict(model, obs)[1])
            if t == LAG:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    out = args.out
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()
    paths = [CONFIG, Path('reports/white/depth_choice.md'), REFERENCE/'config.json',
             *[REFERENCE/(n+'.json') for n in TRAIN+VALIDATION],
             *sorted(Path('white').glob('*.py')), *sorted(Path('white/diagnostics').glob('*.py')),
             Path('white/tests/test_depth_selector.py')]
    files = {str(p): sha(p) for p in paths}
    weights = {}
    for size in 'sm':
        folder = Path('runs', size+'23train')
        path = folder/'best15.pt'
        weights[str(path)] = sha(path)
        assert weights[str(path)] == read(folder/'result.json')['best_sha']
    data = Dataset()
    model = Selector().cuda().eval()
    with (out/'initial.pt').open('xb') as stream:
        torch.save(model.state_dict(), stream)
    config = dict(base=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                  sha=files, weights=weights, seed=SEED, batch=BATCH, epochs=EPOCHS, lr=LR,
                  steps=STEPS, lag=LAG, train=TRAIN, validation=VALIDATION,
                  times={n:c['times'] for n,c in data.clips.items()},
                  parameters=sum(p.numel() for p in model.parameters()), initial=sha(out/'initial.pt'),
                  torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  check_only=args.check_only)
    save(out/'config.json', config)
    preflight(data, model)
    save(out/'checked.json', dict(engineering='PASS', time=time.monotonic()-start))
    if args.check_only:
        print('PASS: training-free path and supervision checks', flush=True)
        return
    fit(model, data, out)
    fitted = time.monotonic()-start
    state = torch.load(out/'final.pt', map_location='cpu', weights_only=True)
    assert state['epoch'] == EPOCHS and state['seed'] == SEED
    frozen = Selector().cuda()
    frozen.load_state_dict(state['model'], strict=True)
    frozen.requires_grad_(False).eval()
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(), frozen.parameters()))
    result = replay(data, frozen, out)
    assert all(sha(Path(p)) == h for p,h in {**files, **weights}.items())
    result.update(engineering='PASS', final=sha(out/'final.pt'), fitted_s=fitted,
                  elapsed_s=time.monotonic()-start, allocated=torch.cuda.max_memory_allocated())
    save(out/'result.json', result)
    print('Engineering PASS, selection', result['selection'], flush=True)


if __name__ == '__main__':
    main()
