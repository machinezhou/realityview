"""Fixed-weight camera controls. Run from the repository via bounded_run."""
import json
import time
import numpy as np
import torch
from av32_eval import (ROOT, VAL, Replay, camera, infer, get_input, read, plan, sha)
from pathlib import Path

OUT = ROOT/'runs/av_camera'
NAMES = ['val_scale'+s for s in ('004','007','013','024')]
TASKS = ('front','front_left','front_right','static')


def controls(m, n, route):
    rows, frames, follow = get_input(m, n, route)
    traj = np.array(read(VAL/n/'qc.json')['poses'][:41])
    ego = np.column_stack([traj[:,:2]-traj[0,:2], np.zeros(41), traj[:,2]])
    rig = {v[0]:v for v in m['rig']}
    k, front = camera(rig['front'], m['fov'], ego)
    cases = {}
    for name, angle in zip(TASKS, (0,-60,60)):
        _, x,y,z,yaw,pitch = rig[name]
        assert yaw == angle and pitch == 0
        # The translation is body-fixed. Rotate the optical axes about the lens.
        body = ego.copy()
        a = np.deg2rad(ego[:,3])
        body[:,0] += x*np.cos(a)-y*np.sin(a)
        body[:,1] += x*np.sin(a)+y*np.cos(a)
        body[:,3] += yaw
        kt, target = camera([name,0,0,z,0,0], m['fov'], body)
        relative = (front @ torch.linalg.inv(target)).numpy()
        assert np.allclose(relative[:,:3,3], [y,1.7-z,x-1.5], atol=1e-5)
        assert np.allclose(relative[:,:3,2], [np.sin(np.deg2rad(yaw)),0,.5 if yaw else 1],atol=1e-5)
        if not yaw:
            assert torch.allclose(target,front,atol=1e-5)
        W = infer.reanchor_world2cam({0:target,1:front})
        assert torch.allclose(W[0][0],torch.eye(4),atol=1e-5)
        assert abs(float(kt[0,0])-192/np.tan(np.deg2rad(50))) < .001
        cases[name] = frames, dict(intrinsics={0:kt,1:k}, world2cam=W)
    frozen = {i:w[:1].repeat(41,1,1) for i,w in follow['world2cam'].items()}
    cases['static'] = np.repeat(frames[:1],41,axis=0),dict(intrinsics=follow['intrinsics'],world2cam=frozen)
    return rows, cases


def inputs():
    assert sha(VAL/'manifest.json') == plan['val_manifest']
    m = read(VAL/'manifest.json')
    routes = read(ROOT/'reports/g3_scale/freeze.json')['routes']
    assert set(NAMES) <= set(plan['confirm'])
    return m,routes


if __name__ == '__main__':
    m,routes = inputs()
    batch = {n:controls(m,n,routes[n])[1] for n in NAMES}
    print('Camera checks passed',flush=True)
    model = Replay()
    with (OUT/'records.jsonl').open('x') as log:
        for n,cases in batch.items():
            dest = OUT/n
            dest.mkdir()
            for name,(frames,cams) in cases.items():
                start = time.monotonic()
                pred = model.predict(0,frames,cams)
                arr = (pred.permute(0,2,3,1).numpy()*255.).round().astype('uint8')
                path = dest/(name+'.npy')
                np.save(path,arr)
                infer.save_video(pred,str(dest/(name+'.mp4')),10)
                print(json.dumps(dict(scene=n,task=name,seconds=time.monotonic()-start,
                                      sha=sha(path))),file=log,flush=True)
