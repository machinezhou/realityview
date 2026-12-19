"""After rendering only. Does any input camera face the same proxy surfaces as Follow?"""
import json
from pathlib import Path

import numpy as np
import pyarrow.feather as ft
from av2_control import sha, sources, transform
from av2_verify import projected_box
from motion_scale_eval import ROOT, LABELS, IDS
from motion_verify_tracks import index
from motion_project import read_masks


def nearest_face(ann, a):
    mask = projected_box(ann,a['follow'],a['k'])
    y,x = np.nonzero(mask)
    box = np.linalg.inv(transform(ann)) @ a['follow']
    o = box[:3,3]
    d = np.column_stack((x,y,np.ones_like(y))) @ (box[:3,:3] @ np.linalg.inv(a['k'])).T
    half = np.array([ann[key+'_m'] for key in ['length','width','height']])/2
    with np.errstate(divide='ignore'):
        near = np.minimum((-half-o)/d,(half-o)/d)
    axis = near.argmax(1)
    p = o + d * near.max(1,keepdims=True)
    assert np.all(abs(p) <= half+1e-6)
    assert np.allclose(np.abs(p[np.arange(len(p)),axis]),half[axis])
    normal = np.eye(3)[axis] * np.sign(p)
    assert np.all(((o-p)*normal).sum(1)>0)
    return y,x,p,normal


def check():
    assert (ROOT/'scale_audit.json').exists()
    a = dict(np.load(ROOT/'poses.npz'))
    audit = json.loads((ROOT/'scale_audit.json').read_text())
    alpha,ego = read_masks(ROOT/'C')
    maps = sources(ROOT)
    assert sha(LABELS) == json.loads((ROOT/'tracks.json').read_text())['labels_sha256']
    labels = ft.read_table(LABELS).to_pylist()
    out = {}
    for key in IDS:
        track = {r['timestamp_ns']:r for r in labels if r['track_uuid'].startswith(key)}
        rows = []
        for t,stamp in enumerate(a['ts']):
            if key not in audit['rows'][t]:
                continue
            ann = track[stamp]
            y,x,p,n = nearest_face(ann,a)
            assert len(x) == audit['rows'][t][key]['area']
            shared = np.zeros(len(p),bool)
            front = np.zeros_like(shared)
            # Treat the labelled object as fixed at its reference location during camera skew.
            for cam,m in zip(a['views'][t], maps):
                pose = np.linalg.inv(a['ego'][t] @ transform(ann)) @ cam
                faces = ((pose[:3,3]-p)*n).sum(1)>0
                front |= faces
                xyz = (p-pose[:3,3]) @ pose[:3,:3]
                valid,u,v = index(xyz,m['k'],832,480)
                shared[valid] |= faces[valid] & m['valid'][v,u]
            rows.append(dict(t=t,area=len(x),roof=int((n[:,2]>0).sum()),front=int(front.sum()),
                             common=int(shared.sum()),supported=int((alpha[t,y,x] & ~ego[t,y,x]).sum())))
        totals = {k:sum(r[k] for r in rows) for k in ['area','roof','front','common','supported']}
        print(key,totals)
        out[key] = dict(summary=totals,rows=rows)
    with (ROOT/'visibility.json').open('x') as f:
        json.dump(out,f,indent=2)


if __name__ == '__main__':
    check()
