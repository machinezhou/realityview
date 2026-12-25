"""Frozen M inference and an SR-only editing mask. Never reads target images or labels."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

import cv2
import numpy as np
from PIL import Image
import torch
from trace_inputs import batch, load, pixels


SAMPLES = (('valcurve', 58), ('m5r04', 84), ('m5r01_right', 89),
           ('validation', 89), ('validation', 90))
SEED = 4127
MODEL = Path('runs/m23train')
MASK = dict(allow_white_classes=[3, 7], minimum_z=12., minimum_height=2., protect_classes=[2, 5, 6],
            protect_radius=20., road_radius=10., inset=3., feather=8.)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=1, allow_nan=False)


def alpha_for(geom):
    """Permit texture changes only inside distant building/vegetation estimates."""
    def distance(mask):
        return cv2.distanceTransform(mask.astype('u1'), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    with np.load(geom) as g:
        s, z, a = g['semantic'], g['z'], g['attributes']
    # The white geometry is approximate. Keep a guard band even outside observed outlines.
    critical = np.isin(s, MASK['protect_classes']) | (a[..., 0] > 0)
    road = (s == 1) | (a[..., 1] > 0)
    # A gap in the floor can expose a distant box below the car. Exclude that surface.
    from temporal import target_rays
    height = 6. + z*target_rays(1)[2].numpy()
    ok = np.isin(s, MASK['allow_white_classes']) & (z >= MASK['minimum_z'])
    ok &= height >= MASK['minimum_height']
    ok &= distance(~critical) > MASK['protect_radius']
    ok &= distance(~road) > MASK['road_radius']
    blend = np.clip((distance(ok) - MASK['inset']) / MASK['feather'], 0, 1)
    alpha = np.rint(blend * 255).astype('u1')
    assert not np.any(alpha[~ok | critical | road])
    return alpha


def verify_input(c, end):
    folder, src = Path(c['dst']), Path(c['src'])
    assert c['split'] == 'validation' and c['map'] == 'Town05'
    audit = read(folder/'audit.json')
    assert sha(folder/'audit.json') == c['audit']
    for key in ('inputs', 'manifest', 'review'):
        assert audit[key] == sha(folder/(key+'.json'))
    items = read(folder/'inputs.json')['frames']
    manifest = read(folder/'manifest.json')['frames']
    review = read(folder/'review.json')
    lines = []
    for i in range(end+1):
        q = items[i]
        assert q['t'] == i == review[i]['t']
        assert [q['frame'], q['ns']] == c['times'][i]
        if i:
            assert abs(q['ns']-items[i-1]['ns']-100000000) < 1000
        assert Path(q['fish']) == src/f'{i:03}_fish.npy'
        assert Path(q['geometry']) == folder/f'input/{i:03}.npz'
        assert sha(q['sr']) == q['sr_sha']
        assert sha(q['geometry']) == manifest[i]['geometry']
        assert sha(q['fish']) == review[i]['fish']
        lines.append(dict(**q, fish_sha=review[i]['fish'], geometry_sha=manifest[i]['geometry'],
                          ego_signal=c['signals'][i]))
    return lines


@torch.inference_mode()
def prepare(out):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    files = [Path(__file__), Path(__file__).with_name('trace_inputs.py'),
             *(Path('white')/f'{k}.py' for k in ('fit_data','temporal','generator','gen_trial')),
             MODEL/'best15.pt', MODEL/'config.json']
    inputs = {str(p.relative_to(Path.cwd()) if p.is_absolute() else p): sha(p) for p in files}
    prior = read('runs/gt_sample01/config.json')['files']
    assert all(inputs[p] == prior[p] for p in inputs if 'diagnostics/' not in p)
    save(out/'config.json', dict(files=inputs, seed=SEED, samples=SAMPLES, mask=MASK,
        head=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
        torch=torch.__version__, device=torch.cuda.get_device_name(), precision='autocast bf16'))
    net, config = load('m')
    assert config['width'] == 48 and not net.training
    result = []
    for name in dict.fromkeys(c for c, _ in SAMPLES):
        c = next(c for c in config['clips'] if c['name'] == name)
        frames = [t for n, t in SAMPLES if n == name]
        last = max(frames)
        rows = verify_input(c, last)
        save(out/(name+'_input.json'), rows)
        h = None
        for start in range(0, last+1, 4):
            length = min(4, last+1-start)
            x = batch(c, start, length)
            with torch.autocast('cuda',torch.bfloat16):
                rgb, _, h, _, _ = net(x, h)
            for i in range(length):
                t = start+i
                if t not in frames:
                    continue
                assert torch.isfinite(rgb[i]).all()
                key = f'{name}_{t:03}'
                base = pixels(rgb[i:i+1]*255)[0]
                alpha = alpha_for(rows[t]['geometry'])
                assert base.shape == (720,1280,3) and alpha.shape == (720,1280)
                Image.fromarray(base).save(out/(key+'_m.png'))
                Image.fromarray(alpha).save(out/(key+'_alpha.png'))
                result.append(dict(name=name, t=t, key=key, ns=rows[t]['ns'], frame=rows[t]['frame'],
                    editable=int((alpha > 0).sum()), full=int((alpha == 255).sum()),
                    geometry=rows[t]['geometry'], geometry_sha=rows[t]['geometry_sha']))
                print(key, 'editable %', round(100*(alpha>0).mean(),2), flush=True)
    assert [(r['name'], r['t']) for r in result] == list(SAMPLES)
    assert all(sha(p)==v for p,v in inputs.items())
    hashes = {p.name:sha(p) for p in out.iterdir() if p.suffix in ('.png','.json')
              and p.name != 'execution.json'}
    save(out/'sealed.json', dict(frames=result, files=hashes,
                                peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    prepare(parser.parse_args().out)
