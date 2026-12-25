"""Seal wall reconstructions before any reference scoring. Run under bounded_run.py."""
from collections import deque
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from wall import Boxes, LAGS, STEP, TILE, SAMPLES, Sources, ORIGIN, snapshot, reconstruct, rays, project


CLIPS = ('city', 'cross', 'validation', 'valcurve', 'm5r02')
ROOT = Path('runs/s23/pairs')
PRESETS = ('white', 'current', 'history_geom', 'blend', 'phase')
HERE = Path('white/diagnostics')
CODE = [HERE/'wall.py', HERE/'wall_run.py', Path('white/tests/test_wall.py')]
TEST_SEED = 4127


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, allow_nan=False, indent=1)


def inventory(name):
    root = ROOT/name
    audit = read(root/'audit.json')
    # Only input checksums and timestamps are exposed here, never labels or reference arrays.
    for key in ('manifest', 'inputs', 'review'):
        assert sha(root/(key+'.json')) == audit[key]
    items = read(root/'inputs.json')
    manifest = read(root/'manifest.json')
    review = read(root/'review.json')
    assert len(items['frames']) == len(manifest['frames']) == len(review) == 100
    assert sha(Path(items['static'])) == items['static_sha'] == manifest['static']
    layer = read(Path(items['static']))
    assert layer['map'] == ('Town03' if name in CLIPS[:2] else 'Town05')
    assert layer['version'] == 'static-v2'
    paths = []
    last = None
    for t, row in enumerate(items['frames']):
        assert row['t'] == t
        if last is not None:
            assert abs(row['ns']-last-100000000) <= 2
        last = row['ns']
        paths.append({**row, 'image_sha':review[t]['fish'], 'geo_sha':manifest['frames'][t]['geometry']})
    return layer, items['rig'], paths


def get_frame(row, ray, rig):
    paths = [Path(row[k]) for k in ('sr','geometry','fish')]
    for p,d in zip(paths, ('sr_sha','geo_sha','image_sha')):
        assert sha(p) == row[d]
    sr_path, geo, image = paths
    assert image.name == f"{row['t']:03}_fish.npy"
    sr = read(sr_path)
    assert (sr['frame'], sr['ns']) == (row['frame'], row['ns'])
    pose = np.asarray(sr['ego'])
    fish = torch.as_tensor(np.load(image),device=ray.device).permute(0,3,1,2).float()
    assert fish.shape == (4,3,640,640)
    with np.load(geo) as g:
        z = torch.as_tensor(g['z'],device=ray.device)
        k = torch.as_tensor(g['instance'].astype('i4'),device=ray.device).long()
        s = torch.as_tensor(g['semantic'].astype('i4'),device=ray.device)
    return snapshot(row['t'],pose,fish,z,k,ray,rig),s,k,z


def verify_projection(sources, wall, ray, row, rig):
    # Independent 64-bit pinhole and source extrinsics for current AND past observations.
    data = read(Path(row['fish']).parent.parent/'rig.json')
    sensors = data['sensors']
    origin = np.eye(4)
    origin[:3,3] = -np.array(data['base'])
    step = max(1,len(wall.pixel)//2000)
    idx = wall.pixel[::step]
    j,i = (idx//1280).cpu().numpy(),(idx%1280).cpu().numpy()
    f = 640/np.tan(np.deg2rad(55))
    d = wall.depth[::step].double().cpu().numpy()
    p = np.stack([d,d*(i+.5-640)/f,-d*(j+.5-360)/f,np.ones_like(d)],1)
    flip = np.diag([1,-1,1,1])
    world = p @ (sources.frames[0].pose @ flip @ origin @ sensors['target'][0]).T
    xyz = ray.view(-1,3)[idx]*wall.depth[::step,None]+ray.new_tensor(ORIGIN)
    uv,_ = project(xyz,sources.centers,sources.axes)
    expected = uv.double().cpu().numpy()*320
    worst = 0.
    checked = 0
    for it,frame in enumerate(sources.frames):
        for ic,(cam,*_) in enumerate(rig):
            eye = frame.pose @ flip @ origin @ sensors[cam+'forward'][0]
            a,b,h = (world @ np.linalg.inv(eye).T).T[:3]
            r = np.hypot(b,h)
            scale = (640/np.pi)*np.arctan2(r,a)/np.maximum(r,1e-12)
            keep = (a>0)&(np.sqrt(a*a+r*r)>1)
            dif = np.linalg.norm(expected[it*4+ic]-np.stack([b*scale,-h*scale],1),axis=1)
            worst = max(worst,float(dif[keep].max(initial=0)))
            checked += int(keep.sum())
    assert worst < .002 and checked > 0,(worst,checked)
    return [worst,checked]


@torch.inference_mode()
def run(out,check):
    torch.manual_seed(TEST_SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    ray = rays('cuda')
    files = CODE + [p for p in Path('white').glob('*.py')]
    fingerprints = {str(p):sha(p) for p in files}
    cfg = dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
               sha=fingerprints, tags=PRESETS, clips=CLIPS, check=check,
               lags=LAGS, step=STEP, tile=TILE, hypotheses=SAMPLES, seed=TEST_SEED,
               inputs='Existing CARLA 0.9.15 synthetic assets, static-v2, no new capture',
               torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name())
    save(out/'config.json',cfg)
    result = {}
    for name in (CLIPS[:2] if check else CLIPS):
        start = time.monotonic()
        folder = out/name
        folder.mkdir()
        layer, rig, items = inventory(name)
        boxes = Boxes(layer, 'cuda')
        save(folder/'inventory.json',dict(rig=rig,frames=items,sha=sha(ROOT/name/'inputs.json')))
        stream = deque(maxlen=max(LAGS)+1)
        rows = []
        for t, item in enumerate(items[:32] if check else items):
            frame,s,k,z = get_frame(item,ray,rig)
            stream.appendleft(frame)
            if check and t not in (0, 10, 30, 31):
                continue
            obs = [stream[lag] for lag in (0,*LAGS) if lag <= t]
            assert [o.t for o in obs] == [t-j for j in (0,*LAGS) if j<=t]
            wall = boxes.surfaces(s,k,z,ray,frame.pose)
            entry = dict(t=t,ns=item['ns'],support=[f.t for f in obs])
            if wall is None:
                arr = dict(pixel=np.empty(0,'i4'),face=np.empty(0,'i4'),cam=np.empty(0,'i1'),
                           z=np.empty((0,3),'f4'),rgb=np.empty((0,len(PRESETS),3),'u1'),history=np.empty(0,'?'))
            else:
                sources = Sources(obs,rig)
                data = reconstruct(wall,sources)
                assert torch.all(data['pixel'][1:] > data['pixel'][:-1])
                if check:
                    entry['projection'] = verify_projection(sources, wall,ray,item,rig)
                    no_past = reconstruct(wall,Sources([frame],rig))
                    diff = (no_past['rgb'][:,:2].float()-data['rgb'][:,:2]).abs()
                    assert not diff.any(), (t,int(diff.count_nonzero()),float(diff.max()))
                    assert torch.equal(no_past['rgb'][:,1],no_past['rgb'][:,4])
                    assert torch.equal(no_past['cam'],data['cam'])
                    assert not no_past['history'].any()
                arr = {key:v.cpu().numpy() for key,v in data.items()}
            p = folder/f'{t:03}.npz'
            with p.open('xb') as f:
                np.savez(f,**arr)
            dep = arr['z']
            entry.update(n=len(dep), active=int((arr['cam']>=0).sum()),
                         moved_now=int((dep[:,0]!=dep[:,1]).sum()),
                         moved=int((dep[:,0]!=dep[:,2]).sum()),
                         texture=int(arr['history'].sum()), sha=sha(p))
            rows.append(entry)
        save(folder/'frames.json',rows)
        result[name] = dict(frames=len(rows), index=sha(folder/'frames.json'),
                            inventory=sha(folder/'inventory.json'),seconds=time.monotonic()-start)
        print(name, result[name],flush=True)
        if check:
            print(rows,flush=True)
    assert all(sha(Path(f))==s for f,s in fingerprints.items())
    save(out/'sealed.json',dict(config=sha(out/'config.json'),clips=result,
                                allocated=torch.cuda.max_memory_allocated(),check=check))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args()
    run(args.out,args.check_only)
