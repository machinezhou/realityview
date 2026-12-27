"""Time the training dataset through PyTorch workers without constructing a model."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from rebuild.windows import StreamWindows


def audit(out, assets):
    config = json.loads(Path('runs/m25train01/config.json').read_bytes())
    names = ('avenue', 'avenue_left', 'm4r00', 't4r12')
    lookup = {s['name']: s for s in config['clips'] if s['split'] == 'train'}
    clips = [lookup[name] for name in names]
    rng = random.Random(config['seed'])
    order = []
    for start in (100, 150):
        block = list(range(start, start + 50))
        rng.shuffle(block)
        order.extend(block)
    start = last = time.monotonic()
    pairs, intervals = 0, []
    with StreamWindows(clips, assets) as dataset:
        loader = torch.utils.data.DataLoader(dataset, batch_size=None, sampler=order,
                                             num_workers=2, prefetch_factor=2)
        for paired, inputs, targets in loader:
            if inputs[0].shape != (4, 4, 640, 640, 3) or targets[0].shape != (4, 720, 1280, 3):
                raise ValueError('Batch layout')
            if inputs[3].dtype != torch.float32 or not torch.isfinite(inputs[1]).all():
                raise ValueError('Invalid geometry')
            pairs += int(paired)
            now = time.monotonic()
            intervals.append(now - last)
            last = now
    elapsed = time.monotonic() - start
    if len(intervals) != 100 or pairs != 24:
        raise ValueError('Incomplete schedule')
    report = dict(assets=str(assets), names=names, seed=config['seed'], order=order,
                  elapsed=elapsed, seconds_per_window=elapsed / len(intervals), paired=pairs,
                  durations=intervals, p95=float(np.percentile(intervals, 95)))
    with (out / 'timing.json').open('x') as f:
        json.dump(report, f, indent=2)
    print('PASS', elapsed, report['seconds_per_window'], report['p95'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('assets', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit(args.out, args.assets)
