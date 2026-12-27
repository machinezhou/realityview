"""PyTorch dataset for the sealed 452 clips, without persistent G-buffers.

Keep the frozen multi_data and training programs byte-identical. The renderer
receives only the sequence name and time. Labels are joined here afterwards.
"""
import json
from pathlib import Path

import numpy as np
import torch

from fit_data import sha, supervision
from multi_data import Windows
from rebuild.reader import FrameReader, model_tuple


def frame_indices(index, size, pairs):
    if index < 0:
        raise IndexError(index)
    epoch, local = divmod(index, size)
    clip, window = divmod(local, 25)
    start = 4 * window
    if epoch and (epoch + window) % 2 == 0 and clip in pairs:
        first, second = pairs[clip]
        start += 2 * (clip == second)
        return True, [(c, t) for c in (first, second) for t in (start, start + 1)]
    return False, [(clip, start + t) for t in range(4)]


def stack(items):
    return tuple(torch.from_numpy(np.stack(x)) for x in zip(*items, strict=True))


class StreamWindows(Windows):
    """Same indexing and tuple order as multi_data.Windows. Open lazily per worker."""
    def __init__(self, clips, version):
        super().__init__(clips)
        names = [s['name'] for s in clips]
        if not names or len(names) != len(set(names)):
            raise ValueError('Expected unique clip names')
        # The worker validates this same full configuration against its pinned digest.
        config = json.loads(Path('runs/m25train01/config.json').read_bytes())
        sealed = {s['name']: s for s in config['clips']}
        for spec, labels in zip(clips, self.regions, strict=True):
            path = Path(spec['dst']) / 'supervision.json'
            if spec != sealed[spec['name']] or len(labels) != 100 or sha(path) != spec['labels']:
                raise ValueError(path)
        self.pairs = {}
        for a, b in self.partner.items():
            if a in self.pairs or b in self.pairs or a == b or clips[a]['map'] != clips[b]['map']:
                raise ValueError('Invalid paired route')
            self.pairs[a] = self.pairs[b] = (a, b)
        self.reader = FrameReader(version)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.reader.close()

    def __getitem__(self, index):
        paired, items = frame_indices(index, len(self), self.pairs)
        inputs, targets = [], []
        for j, t in items:
            clip = self.clips[j]
            src, dst = Path(clip['src']), Path(clip['dst']).resolve()
            frame = self.reader.read(clip['name'], t)
            if self.reader.version != 'legacy':
                frame = model_tuple(frame)
            inputs.append(frame)
            row = self.regions[j][t]
            path = dst / f'{t:03}.npz'
            if sha(path) != row['mask']:
                raise ValueError(path)
            target = supervision(src, dst, t, row['labels'])
            with np.load(path, allow_pickle=False) as data:
                targets.append((*target, data['semantic']))
        return paired, stack(inputs), stack(targets)
