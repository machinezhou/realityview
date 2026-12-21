"""Attribute external-vehicle RGB error to common, gained, lost and missing support."""
from collections import defaultdict, Counter
from pathlib import Path
import sys

from measure import ROOT, N, cv, np, meta, digest, save, target
from scores import SPEC, distance, color


def main(out):
    b = out.parent
    route = b.name
    a = ROOT/'runs/phase3_8m'/route
    rows = meta(b/'review/frames.json')
    hashes = meta(b/'review/scores.json')['hashes']
    assert digest(b/'review/frames.json') == hashes['per_frame']
    native = f'native/model/{route}_input/generated.mp4'
    assert digest(b/native) == hashes['native'] and digest(a/native) == hashes['A_native']
    cond = meta(b/'conditions.json')
    supports = []
    for base,k in [(a,'A_masks'),(b,'masks')]:
        p = base/'input/masks.npz'
        assert digest(p) == cond[k]
        with np.load(p) as m:
            supports.append(np.unpackbits(m['alpha']).reshape(m['shape']).astype(bool))
            motion = np.unpackbits(m['dynamic']).reshape(m['shape']).astype(bool)
    caps = [cv.VideoCapture(str(base/native)) for base in (a,b)]
    groups = defaultdict(Counter)
    frames = []
    lo,hi = SPEC['z_limit_m']
    for t,row in enumerate(rows):
        gt,z,obj,cat,ego = target(t)
        mask = (z>lo)&(z<=hi)&~ego&np.isin(cat,[14,15])
        x,y = (alpha[t] for alpha in supports)
        m = motion[t]
        fields = {k:distance(c.read()[1],gt) for k,c in zip(('ga','gb'),caps)}
        by = {k:color(fields,mask&v) for k,v in dict(
            common=x&y,gained=~x&y,lost=x&~y,both_empty=~x&~y,
            marked_empty=m&~y,unmarked_lost=x&~y&~m,marked=m,unmarked=~m).items()}
        for k in ('n','ga','gb'):
            assert sum(by[g][k] for g in ('common','gained','lost','both_empty')) == row['joint']['traffic_all'][k]
            assert by['common'][k] == row['joint']['traffic'][k]
            assert by['marked_empty'][k]+by['unmarked_lost'][k] == by['lost'][k]
            assert by['marked'][k]+by['unmarked'][k] == row['joint']['traffic_all'][k]
        for g,v in by.items():
            groups[g].update(v)
        frames.append(by)
    assert len(frames)==N
    for c in caps:
        assert not c.read()[0]
        c.release()
    save(out/'traffic.json',dict(groups=groups,frames=frames,source=hashes['per_frame']))
    print(route,'PASS',dict(groups))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
