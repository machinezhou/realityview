"""Exercise actual paired and sequential PyTorch batches, with no model."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from fit_data import sha
from multi_data import Windows
from rebuild.windows import StreamWindows, frame_indices


def hashes(batch):
    paired, inputs, targets = batch
    def signature(x):
        h = hashlib.sha256(str((x.dtype, tuple(x.shape))).encode())
        h.update(x.contiguous().numpy().data)
        return h.hexdigest()
    return [paired, [signature(x) for x in inputs], [signature(x) for x in targets]]


def audit(out, assets, reference, upgrade=False):
    if upgrade and not reference:
        raise ValueError('A map upgrade needs a previous window baseline')
    config = json.loads(Path('runs/m25train01/config.json').read_bytes())
    train = [c for c in config['clips'] if c['split'] == 'train']
    lookup = {c['name']: c for c in config['clips']}
    with StreamWindows(train, 'legacy') as data:
        for epoch in (1, 2):
            visits = set()
            for i in range(len(data)):
                paired, items = frame_indices(epoch * len(data) + i, len(data), data.pairs)
                if paired:
                    assert items[0][0] != items[2][0] and items[0][1] == items[2][1]
                visits.update(items)
            assert len(visits) == 44000
    names = ['avenue', 'avenue_left', 't1r25_missing', 'side4p068', 'm5r00']
    clips = [lookup[n] for n in names]
    # First/second halves of a same-time pair, followed by independent windows.
    ids = [0, 126, 151, 68, 83, 124]
    baseline = Windows(clips)
    results = {}
    if reference is None:
        results['legacy'] = [hashes(baseline[i]) for i in ids]
    else:
        expected = json.loads(reference.read_bytes())['windows']
        results['legacy'] = expected['legacy']
    for version in ('legacy', str(assets)):
        with StreamWindows(clips, version) as data:
            rows = [hashes(data[i]) for i in ids]
            for i, (new, old) in enumerate(zip(rows, results['legacy'], strict=True)):
                assert new[0] == old[0] == (i in (1, 2))
                assert new[2] == old[2] and new[1][::7] == old[1][::7]
                if version == 'legacy':
                    assert new == old
            results[version] = rows
    if reference and not upgrade:
        assert results == expected
    with (out / 'windows.json').open('x') as f:
        json.dump(dict(status='PASS', windows=results, indices=ids, names=names,
                       source=sha(Path('white/rebuild/windows.py'))), f, indent=2)
    print('PASS', len(ids), 'windows x 2 versions, two complete index schedules')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('assets', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--upgrade', action='store_true', help='Only the new map version changes')
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit(args.out, args.assets, args.reference, args.upgrade)
