"""Measure allocated space from one deterministic frame per training clip in memory."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from rebuild.codec import encode_rgb, decode_rgb


def allocated(path):
    return path.stat().st_blocks * 512


def measure(spec):
    src, dst = Path(spec['src']), Path(spec['dst'])
    t = int(sha256(spec['name'].encode()).hexdigest()[:8], 16) % 100
    files = {p for p in src.glob(f'{t:03}*') if p.is_file()}
    files.update([dst / f'{t:03}.npz', dst / 'input' / f'{t:03}.json'])
    original = sum(map(allocated, files))
    png, seconds = 0, 0.
    for name in ('fish', 'gt', 'witness'):
        path = src / f'{t:03}_{name}.npy'
        files.remove(path)
        sample = np.load(path, allow_pickle=False)
        data, key = encode_rgb(sample)
        start = monotonic()
        restored = decode_rgb(data, sample.shape, key)
        seconds += monotonic() - start
        if not np.array_equal(restored, sample):
            raise ValueError(path)
        png += (len(data) + 4095) // 4096 * 4096
    shared = sum(allocated(p) for p in [*dst.glob('*.json'), dst / 'input/static.json']) / 100
    extra = sum(map(allocated, files)) + shared
    return [spec['name'], t, png, extra, png + extra, original + shared, seconds]


def main(out):
    cfg = Path('runs/m25train01/config.json').read_bytes()
    train = [s for s in json.loads(cfg)['clips'] if s['split'] == 'train']
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(measure, train))
    data = np.array([r[2:] for r in rows])
    report = dict(fields=['rgb_png', 'other', 'total', 'uncompressed', 'decode_s'],
                  mean=data.mean(0).tolist(), p95=np.percentile(data, 95, axis=0).tolist(),
                  peak=data.max(0).tolist(), samples=rows, config=sha256(cfg).hexdigest(),
                  codec=sha256(Path('white/rebuild/codec.py').read_bytes()).hexdigest())
    with (out / 'storage.json').open('x') as f:
        json.dump(report, f)
    print('PASS', len(rows), report['mean'], report['p95'], report['peak'])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
