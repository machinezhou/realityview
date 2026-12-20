"""Evaluation ONLY. Open an already frozen branch and its paired diagnostics."""
from common import BASE,N,ROOT,digest,np,meta,file_at
import common
from paired_common import decode_z,decode_id
from paired_lenses import make_grid
TURN = BASE.name.endswith('_turn')
PRIOR = ROOT/'runs'/('transfer01_turn' if TURN else 'space01')
RAW = ROOT/'runs/transfer01/raw'
common.CAM = PRIOR/'camera' if TURN else ROOT/'runs/vision01/runs/camera'
GRID = make_grid(meta(common.CAM/'rgb/sensors.json')) if TURN else None


def source_class(t):
    if TURN:
        tags = np.zeros((4,768,768),'B')
        with np.load(file_at(RAW/'instance_segmentation',t+100)) as src:
            for c,groups in enumerate(GRID):
                for name,y,x,p,_ in groups:
                    tags[c,y,x] = src[name][p[:,1],p[:,0],2]
        return tags
    with np.load(file_at(ROOT/'runs/paired_study/source_truth',t)) as src:
        return src['category']


def target(t):
    if TURN:
        with np.load(file_at(RAW/'rgb',t+100)) as a,np.load(file_at(RAW/'depth',t+100)) as b, \
             np.load(file_at(RAW/'instance_segmentation',t+100)) as f:
            rgb,z,(obj,tag) = a['mid'],decode_z(b['mid']),decode_id(f['mid'])
        ego = meta(PRIOR/'review/audit.json')['actors'][0]
    else:
        with np.load(file_at(PRIOR/'truth_8m',t)) as a:
            rgb,z,(obj,tag) = a['rgb'],decode_z(a['depth']),decode_id(a['instance_segmentation'])
        ego = int(np.bincount(obj[270:320,410:421].ravel()).argmax())
    selfmask = (obj==ego)&(tag==14)
    assert selfmask.sum()>100
    return rgb,z,obj,tag,selfmask
