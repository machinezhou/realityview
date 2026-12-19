"""Post hoc only. Project labelled range samples before and after visual depth substitution."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pyarrow.feather as ft

from av2_control import LOG, sha, sources, vision
from av2_verify import projected_box
from motion_review import verify
from motion_verify_tracks import samples, index

ROOT = Path('runs/av2_time4')
LABELS = LOG / 'annotations.feather'
IDS = ['990258', '486961']
COLORS = [(80,220,130), (0,200,254)]


def target(points, view, k):
    p = points @ view[:3,:3].T + view[:3,3]
    xy = p @ k.T
    uv = xy[:,:2] / np.maximum(p[:,2:], 1.e-6)
    inside = (p[:,2] > .1) & (uv >= 0).all(1) & (uv < [832,480]).all(1)
    return uv, inside


def probes(cloud, a, t, depth, scale):
    z, valid, k = depth
    ego_to_target = np.linalg.inv(a['follow'])
    uv, visible = target(cloud, ego_to_target, a['k'])
    rows = []
    for c, cam in enumerate(a['views'][t]):
        transform = np.linalg.inv(cam) @ a['ego'][t]
        xyz = cloud @ transform[:3,:3].T + transform[:3,3]
        seen, x, y = index(xyz, k[c], z.shape[2], z.shape[1])
        keep = valid[c,y,x] & visible[seen]
        truth = uv[seen][keep]
        query = xyz[seen][keep]
        ratio = z[c,y,x][keep] / query[:,2]
        row = []
        for multiplier in [1., scale]:
            r = ratio * multiplier
            dest, inside = target(query * r[:,None], ego_to_target @ np.linalg.inv(transform), a['k'])
            error = np.linalg.norm(dest - truth, axis=1)
            row.append(np.stack([abs(r-1), inside, np.where(inside,error,np.nan)], axis=1))
        rows.append(np.stack(row, axis=1))
    return np.concatenate(rows)


def summary(data):
    both = np.isfinite(data[:,:,2]).all(1)
    result = dict(count=len(data), both_inside=int(both.sum()))
    for j, name in enumerate(['raw','height']):
        result[name] = dict(absrel=float(data[:,j,0].mean()) if len(data) else None,
                            inside=int(data[:,j,1].sum()),
                            common_median_px=float(np.median(data[both,j,2])) if both.any() else None)
    return result


def run():
    captures = []
    inputs = {}
    for stage in ['D','T']:
        p = ROOT / stage
        video, = p.glob('*/generated.mp4')
        m = json.loads((p/'measurements.json').read_text())
        if not inputs:
            ref = m
        for key in ['weights','source','seed','prompt_sha256','result']:
            assert m[key] == ref[key]
        inputs[stage] = verify(video)
        assert inputs[stage] == json.loads((p/'video.json').read_text())[video.name]['sha256']
        captures.append(cv2.VideoCapture(str(video)))
    assert sha(ROOT/'C/camera_pose.npz') == sha(ROOT/'E/camera_pose.npz')
    a = dict(np.load(ROOT/'poses.npz'))
    checks = json.loads((ROOT/'tracks.json').read_text())
    assert sha(LABELS) == checks['labels_sha256']
    labels = ft.read_table(LABELS).to_pylist()
    data = [{r['timestamp_ns']:r for r in labels if r['track_uuid'].startswith(k)} for k in IDS]
    stats = [json.loads((ROOT/k/'stats.json').read_text())['rows'] for k in 'CE']
    maps = sources(ROOT)
    rows, points = [], {k:[] for k in IDS}
    dest = ROOT/'scale_audit.mp4'
    cmd = ['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1664x1048',
           '-r','10','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','14','-threads','5',
           '-movflags','+faststart',str(dest)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for t, stamp in enumerate(a['ts']):
            scale = stats[1][t]['height']['multiplier']
            frame = dict(index=t, multiplier=scale)
            contours = []
            depth = vision(ROOT,t,maps)
            path = LOG/f'sensors/lidar/{stamp}.feather'
            assert sha(path) == checks['lidar_sha256'][t]
            for name, records, color in zip(IDS,data,COLORS):
                if stamp not in records:
                    continue
                ann = records[stamp]
                mask = projected_box(ann,a['follow'],a['k'])
                if not mask.any():
                    continue
                outline, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                contours.append((outline,color))
                cloud, _ = samples(path,a['ego'][t],ann)
                result = probes(cloud,a,t,depth,scale)
                points[name].append(result)
                frame[name] = dict(area=int(mask.sum()), **summary(result))
            rows.append(frame)
            sheet = np.full((1048,1664,3),(34,25,18),np.uint8)
            for i, (cap, label) in enumerate(zip(captures,['4 times   /   raw','4 times   /   height'])):
                ok, gen = cap.read()
                assert ok
                source = ROOT/'CE'[i]/f'frames_pc/{t:04d}.png'
                assert sha(source) == stats[i][t]['sha256']
                for j, img in enumerate([cv2.imread(str(source)),gen]):
                    x, y = i*832, j*524
                    title = label + ['   /   projection','   /   generated'][j]
                    cv2.putText(sheet,title,(x+15,y+29),0,.74,(230,230,230),1,cv2.LINE_AA)
                    cv2.putText(sheet,f'BOXES: EVAL ONLY    {t:03d}',(x+550,y+29),0,.63,(200,223,240),1,cv2.LINE_AA)
                    for curve, color in contours:
                        cv2.drawContours(img,curve,-1,color,2,cv2.LINE_AA)
                    sheet[y+44:y+524,x:x+832] = img
            enc.stdin.write(sheet.tobytes())
    assert enc.returncode == 0
    for cap in captures:
        assert not cap.read()[0]
        cap.release()
    aggregate = {name:summary(np.concatenate(group)) for name,group in points.items()}
    print(aggregate)
    with (ROOT/'scale_audit.json').open('x') as f:
        json.dump(dict(summary=aggregate, sha256=verify(dest), inputs=inputs, rows=rows), f, indent=2)


if __name__ == '__main__':
    run()
