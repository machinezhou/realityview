"""Secondary 3.3 diagnostic. Split frame-level bias and within-region variation of Y error."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import math

from night_data import source_class, target, TURN, PRIOR
from common import N, ROOT, cv, digest, file_at, meta, np, save
from paired_common import verify_video
from scores import SPEC, gray, regions


def detail(delta):
    n = len(delta)
    if not n:
        return Counter(n=0)
    mu = float(delta.mean())
    return Counter(n=n, signed=int(delta.sum()), abs=int(abs(delta).sum()),
                   centered_abs=float(abs(delta-mu).sum()), sse=int(delta.astype('i').dot(delta.astype('int64'))),
                   bias_sq=n*mu**2, centered_sq=float(delta.var())*n)


def run(folder):
    route = 'turn' if TURN else 'straight'
    base = ROOT/'runs'/SPEC['case']/route
    original = meta(ROOT/'reports/phase3/native.json')['routes'][route]
    report = meta(folder/'scores.json')
    assert report['route'] == route and report['config'] == SPEC
    assert digest(folder/'frames.json') == report['hashes']['per_frame']
    assert digest(base/'conditions.json') == original['check']['conditions']
    cond = meta(base/'conditions.json')
    native = base/f'native/model/{route}_input/generated.mp4'
    assert verify_video(native) == report['hashes']['native']
    frames = meta(folder/'frames.json')
    cap = cv.VideoCapture(str(native))
    counts = defaultdict(Counter)
    signs = defaultdict(list)
    labels = np.empty((N,4*768**2), 'B')
    for t in range(N):
        truth = target(t)
        labels[t] = source_class(t).ravel()
        f, p = file_at(base/'provenance', t), base/f'input/frames_pc/{t:04d}.png'
        assert digest(f) == cond['frames'][t]['record'] and digest(p) == cond['frames'][t]['rgb']
        with np.load(f) as a:
            masks = regions(truth, (a['owner'],a['age'],a['z']), labels, t)
        ok, gen = cap.read()
        assert ok
        gt = gray(truth[0]).astype(np.int16)
        pc, dr = gray(cv.imread(str(p)))-gt, gray(gen)-gt
        for k in ('match','road_match','green_match','traffic_seen','mismatch','hole'):
            ix = np.flatnonzero(masks[k])
            assert frames[t]['color'][k]['n'] == len(ix)
            for name, err in [('pc', pc), ('dr', dr)]:
                row = detail(err.ravel()[ix])
                counts[k+'/'+name].update(row)
                signs[k+'/'+name].append(row['signed']/row['n'] if len(ix) else None)
    assert not cap.read()[0]
    cap.release()
    for s in counts.values():
        assert math.isclose(s['sse'], s['bias_sq']+s['centered_sq'], rel_tol=1.e-9)
    save(folder/'photometry.json',dict(script=digest(Path(__file__)), measurements=digest(folder/'scores.json'),
                                      totals=dict(counts), signed_means=signs))
    print(route,'Y diagnostics PASS')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
