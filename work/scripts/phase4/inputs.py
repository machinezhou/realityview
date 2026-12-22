"""Frozen CARLA products only. No model imports, no capture or renderer."""
from pathlib import Path
import sys
import common
from night_data import PRIOR, RAW, TURN, GRID, target
from common import ROOT, BASE, N, np, cv, meta, digest, save, file_at
from paired_common import pose, decode_id, RIG
from roadview import setup_view
from night_media import ROUTE, PAIR, SINGLE, PIX, grid_for, temporal

OUT = Path(sys.argv[1])
AUDIT = OUT.parent/'audit'
RUN = ROOT/'runs'
CAM = common.CAM
DEPTH = BASE/'depth' if TURN else PRIOR/'depth'
SWAP = RUN/('depthswap_'+ROUTE)/'out'
AB = [RUN/k/ROUTE for k in ('phase3_8m','phase3_B')]
TRUTH = RAW/'rgb' if TURN else PRIOR/'truth_8m'
START = 100 if TURN else 0
RIG_DATA = dict(np.load(CAM/'rig.npz'))
VIEW = setup_view(RIG_DATA,8)
K = RIG_DATA['mid_k']
assert not (ROOT/'private').exists() and not (ROOT/'data/models').exists()
assert OUT.parent.name==ROUTE and N==101 and sys.flags.optimize==0


def sources(t):
    if not TURN:
        with np.load(file_at(RUN/'paired_study/source_truth',t)) as s:
            return s['instance'],s['category']
    ids = np.zeros((4,768,768),'uint16')
    tag = np.zeros_like(ids,'B')
    with np.load(file_at(RAW/'instance_segmentation',t+START)) as f:
        for c,groups in enumerate(GRID):
            for key,y,x,p,_ in groups:
                a,b = decode_id(f[key])
                ids[c,y,x],tag[c,y,x] = a[p[:,1],p[:,0]],b[p[:,1],p[:,0]]
    return ids,tag


def distance(root,t):
    return np.load(root/f'distance/{t:03d}.npy')


def script_hashes():
    return {str(f.relative_to(ROOT)):digest(f) for f in sorted((ROOT/'work/scripts').rglob('*'))
            if f.is_file() and f.suffix in ('.py','.sh') and f.parent.name in ('phase4','space')
            or f.is_file() and f.name in ('paired_common.py','paired_depth.py','paired_lenses.py','bounded_run.py')}


def csv_out(name,rows):
    import csv
    with (OUT/name).open('x') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
