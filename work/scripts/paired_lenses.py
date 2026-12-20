"""Render 190-degree equidistant lenses by inverse rays. Store source and evaluation separately."""
import json
from pathlib import Path

import cv2
import numpy as np

from paired_common import (ROOT, RAW, OUT, N, FACES, RIG, SIZE, HALF, FC, Video, meta, save, digest,
                           k_matrix, pose, rays, pixels, decode_z, decode_id, UE_TO_FLU)

EXPOSURE = ROOT/'runs/paired_exposure'


def make_grid(specs):
    ray,ok = rays()
    y,x = np.where(ok)
    ray = ray[ok]
    np.testing.assert_allclose(pixels(ray),np.stack([x,y],-1),atol=.0002,rtol=0)
    grid = []
    for name in RIG:
        origin = pose(specs[name+'_forward'])
        target = ray @ origin[:3,:3].T
        maps = []
        for face in FACES:
            spec = specs[name+'_'+face]
            mat = pose(spec)
            assert np.linalg.norm(mat[:3,3]-origin[:3,3])<1e-5
            maps.append(target @ mat[:3,:3])
        winners = np.stack([r[:,2] for r in maps]).argmax(0)
        groups = []
        for j,r in enumerate(maps):
            key = name+'_'+FACES[j]
            s = specs[key]
            keep = winners==j
            z = r[keep,2]
            wh = s['wh']
            uv = r[keep] @ k_matrix(*wh,s['fov']).T
            uv = uv[:,:2] / z[:,None]
            assert np.all((uv>1)&(uv<np.array(wh)-2))
            groups.append((key,y[keep],x[keep],np.rint(uv).astype('int32'),1/z))
        grid.append(groups)
    return grid


def audit():
    assert meta(OUT/'check.json')['depth_mode']=='axis'
    assert meta(EXPOSURE/'exit.json')['owned_process_stopped']
    ref, new = [meta(p/'rgb/sensors.json') for p in [RAW,EXPOSURE]]
    for key in ref:
        for item in ['wh','local','fov']:
            assert ref[key][item]==new[key][item]
    a,b = [[json.loads(i) for i in (p/'rgb/trace.jsonl').read_text().splitlines()] for p in [RAW,EXPOSURE]]
    assert len(a)==len(b)==N
    np.testing.assert_allclose(np.diff([r['seconds'] for r in b]),.1,atol=1e-6)
    errors = []
    for t,(old,frame) in enumerate(zip(a,b)):
        assert t==old['t']==frame['t']
        assert frame['sha256']==digest(EXPOSURE/f'rgb/{t:03d}.npz')
        for m in ['actors','cameras']:
            def array(row):
                return np.array(row[m] if m=='actors' else [row[m][k] for k in new])
            errors.append(float(abs(array(old)-array(frame)).max()))
    assert max(errors)<1.e-4
    print('pose error',max(errors),flush=True)
    return new,b,max(errors)


def prepare():
    specs,poses,delta = audit()
    grid = make_grid(specs)
    for k in ['lenses','source_truth','target_truth']:
        (OUT/k).mkdir()
    inputs = dict(frame_count=N,order=list(RIG),lens_size=SIZE,half_angle=HALF,focal=FC,
                  script=digest(Path(__file__)),raw_capture=digest(EXPOSURE/'rgb/trace.jsonl'),frames=[])
    evaluation = dict(max_replay_delta=delta,frame_hashes=[])
    data = dict(mounts=np.stack([pose(specs[n+'_forward']) for n in RIG]),
                ego=np.stack([UE_TO_FLU @ r['actors'][0] @ UE_TO_FLU for r in poses]).astype('f'))
    data['ego'] = np.linalg.inv(data['ego'][0]) @ data['ego']
    for name in ['mid','low']:
        data[name] = pose(specs[name])
        data[name+'_k'] = k_matrix(*specs[name]['wh'],specs[name]['fov'])
    np.savez(OUT/'poses.npz',**data)
    inputs['calibration'] = digest(OUT/'poses.npz')
    video = Video(OUT/'lenses.mp4',1536,1536)
    views = Video(OUT/'follow_gt.mp4',1664,480)
    for t in range(N):
        fname = f'{t:03d}.npz'
        arrays = [np.load(d/tag/fname) for d,tag in [(EXPOSURE,'rgb'),(RAW,'depth'),(RAW,'instance_segmentation')]]
        rgb,z,inst = arrays
        target = {}
        for name in ['mid','low']:
            target[name+'_bgr'] = rgb[name]
            target[name+'_z'] = decode_z(z[name])
            target[name+'_id'],target[name+'_class'] = decode_id(inst[name])
        views.write(np.hstack([target[k+'_bgr'] for k in ['mid','low']]))
        np.savez(OUT/'target_truth'/fname,**target)
        bgr = np.zeros((4,SIZE,SIZE,3),np.uint8)
        dist = np.zeros(bgr.shape[:3],np.float32)
        ids = np.zeros(dist.shape,np.uint16)
        classes = np.zeros(dist.shape,np.uint8)
        for c,groups in enumerate(grid):
            for key,y,x,uv,factor in groups:
                i,j = uv.T
                bgr[c,y,x] = rgb[key][j,i]
                dist[c,y,x] = decode_z(z[key])[j,i]*factor
                label,tag = decode_id(inst[key])
                ids[c,y,x],classes[c,y,x] = label[j,i],tag[j,i]
        for archive in arrays:
            archive.close()
        # Nearest sampling preserves exact association of RGB, depth and labels on cube edges.
        video.write(np.vstack([np.hstack(bgr[:2]),np.hstack(bgr[2:])]))
        np.save(OUT/f'lenses/{t:03d}.npy',bgr)
        np.savez(OUT/'source_truth'/fname,d=dist,instance=ids,category=classes)
        inputs['frames'].append(digest(OUT/f'lenses/{t:03d}.npy'))
        evaluation['frame_hashes'].append([digest(OUT/tag/fname) for tag in ('source_truth','target_truth')])
    inputs['preview'] = video.finish()
    evaluation['targets'] = views.finish()
    save(OUT/'inputs.json',inputs)
    save(OUT/'labels.json',evaluation)


if __name__=='__main__':
    prepare()
