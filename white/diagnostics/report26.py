"""Independently reconcile the final full survey with the sealed population and cache receipt."""
from pathlib import Path
import json
import sys

import numpy as np

from diagnostics.geometry26 import report
from diagnostics.visibility26 import summarize
from rebuild.replay import checked, clips, CONFIG_SHA, digest, require
from rebuild.scene import sources


def read(path):
    return json.loads(path.read_bytes())


def ratio(matrix, label):
    total = matrix.sum(1)
    return float(matrix[label, 0].sum() / total[label].sum())


def reconcile(out):
    root = Path('runs')
    folder = root / 's26geo05'
    cfg = clips()
    meta = read(folder / 'metrics.json')
    monitor = read(folder / 'execution.json')
    require(monitor['exit_code'] == 0 and monitor['elapsed_s'] < monitor['timeout_s']
            and (folder/'stdout.log').read_text().splitlines()[-1].startswith('PASS 452 '), 'incomplete audit')
    require(meta['config'] == CONFIG_SHA and not meta['sample'] and meta['code'] == sources(),
            'changed map or population')
    require(meta['diagnostic'] == digest(Path('white/diagnostics/geometry26.py').read_bytes()), 'audit code')
    rt2 = json.loads(checked(folder / 'rt2.json', meta['rt2']))
    require(len(rt2) == len(cfg) == 452 and all(len(rt2[s['name']]) == 100 for s in cfg), 'missing frames')
    prior = root / 's26geo04'
    prior_meta = read(prior / 'metrics.json')
    prior_codes = json.loads(checked(prior / 'rt2.json', prior_meta['rt2']))
    for spec in cfg:
        if spec['map'] not in ('Town01', 'Town03'):
            require(prior_codes[spec['name']] == rt2[spec['name']], 'changed unrelated map')
    checked(folder / 'pixels.npz', meta['measurement'])
    counts = np.load(folder / 'pixels.npz', allow_pickle=False)
    initial = np.load(root / 's26geo03/pixels.npz', allow_pickle=False)
    require(np.array_equal(initial['old'], counts['old']), 'V2 population changed')
    require(np.array_equal(counts['old'].sum(2), counts['new'].sum(2)), 'label totals')
    require(np.all(counts['new'].sum((1, 2)) == 100 * 1280 * 720), 'incomplete clip')
    info = read(folder / 'observations.json')
    require(info['reference'] == meta['rt2'] and info['config'] == CONFIG_SHA, 'mismatched observations')
    require(info['code'] == digest(Path('white/diagnostics/visibility26.py').read_bytes()), 'instance code')
    checked(folder / 'observations.npy', info['data'])
    data = np.load(folder / 'observations.npy', allow_pickle=False)
    previous = np.load(root / 's26visibility01/observations.npy', allow_pickle=False)
    require(np.array_equal(data[:, :7], previous[:, :7]), 'changed car labels')
    require(len(np.unique(data[:, :3], axis=0)) == len(data) == 87500, 'duplicate observations')
    car = data[:, 1:]
    ego = car[:, 1] == 1
    near = np.hypot(car[:, 2], car[:, 3]) < 8
    training = np.array([s['split'] == 'train' for s in cfg])
    require(training[data[:, 0].astype(int)].all(), 'non-training observations')
    require(np.all(np.bincount(data[ego, 0].astype(int), minlength=len(cfg)) == training * 100),
            'ego coverage')
    for key, mask in [('ego', ego), ('others', ~ego), ('near', ~ego & near)]:
        require(summarize(car[mask]) == info['summary'][key], 'observation summary')
    totals = counts['stats'][training].sum(0)
    require(totals[0] == car[ego, 7].sum() and totals[2] == car[~ego, 7].sum(), 'common pixels')
    split = np.array([s['split'] for s in cfg])
    labeled = (np.arange(29) != 0) & (np.arange(29) != 11)
    for group in ('train', 'validation', 'development'):
        for key in ('old', 'new'):
            m = counts[key][split == group].sum(0)
            require(report(m[:, :12] if key == 'old' else m) == meta[group][key], 'class totals')
            meta[group][key + '_empty_excluding_sky_unlabeled'] = ratio(m, labeled)
    miss = counts['new'][:, 9, 0]
    by_map = {}
    for town in sorted({s['map'] for s in cfg if s['split'] == 'train'}):
        ids = training & np.array([s['map'] == town for s in cfg])
        by_map[town] = int(miss[ids].sum())
    proof = read(root / 's26legacy01/verified.json')
    receipt = read(root / 's26release01/receipt.json')
    scope = read(root / 's26scope01/scope.json')
    checked(root / 's26legacy01/checked.jsonl', proof['checked'])
    checked(root / 's26release01/removed.jsonl', receipt['journal'])
    require(proof['checked'] == receipt['checked'] == scope['check'] and
            receipt['preserved'] == scope['preserved'] and proof['count'] == receipt['files'] == 44000,
            'cache audit')
    for name in ('s26reader05_1', 's26reader05_2', 's26windows05_1', 's26windows05_2', 's26timing02',
                 's26coverage05', 's26packLog05', 's26storage01', 's26post01', 's26release01'):
        require(read(root / name / 'execution.json')['exit_code'] == 0, name)
    windows = [read(root / ('s26windows05_' + str(j)) / 'windows.json') for j in (1, 2)]
    require(windows[0] == windows[1], 'unstable torch batches')
    timing = read(root / 's26timing02/timing.json')
    storage = read(root / 's26storage01/storage.json')
    sample = read(root / 's26coverage05/coverage.json')
    require(sample['geometry'] == meta['assets'] == timing['assets'], 'different assets')
    require([x[:2] for x in storage['samples']] == [x[:2] for x in sample['sample']], 'sampling mismatch')
    summary = dict(scope='CARLA only. Geometry and loader audit, no model run.', geometry=meta,
                   verification=proof, cleanup=receipt, observations=info, missing_vegetation=by_map,
                   setup_monitor=monitor, raw_storage={k:v for k,v in storage.items() if k!='samples'},
                   geometry_storage={k:v for k,v in sample.items() if k!='sample'},
                   loader={k:v for k,v in timing.items() if k not in ('order','durations')},
                   hashes={str(p): digest(p.read_bytes()) for p in sorted(
                       [*Path('white/rebuild').glob('*.py'), *Path('white/diagnostics').glob('*26.py'),
                        Path('white/tests/test_rebuild.py')])})
    with (out / 'evidence.json').open('x') as f:
        json.dump(summary, f, indent=2)
        f.write('\n')
    print('PASS', len(rt2), len(data), by_map, info['summary'])


if __name__ == '__main__':
    reconcile(Path(sys.argv[1]))
