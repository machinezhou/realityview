"""Evaluation-only. Run AFTER the fixed outputs, never feed labels back to inference."""
from pathlib import Path
import json
import subprocess
import sys

import cv2
import numpy as np
import pyarrow.feather as ft

from av2_control import LOG, sha, transform, sources, points, vision
from realityview.preprocessing import alignment


def projected_box(row, mount, k):
    # Pixel rays against a closed cuboid. Handles objects behind or straddling the camera.
    box = np.linalg.inv(transform(row)) @ mount
    size = np.array([row[d+'_m'] for d in ('length','width','height')]) / 2
    mat = box[:3,:3] @ np.linalg.inv(k)
    y, x = np.ogrid[:480,:832]
    near, far = 1.e-4, np.inf
    for v, origin, half in zip(mat,box[:3,3],size):
        direction = v[0]*x + v[1]*y + v[2]
        direction[direction == 0] = 1.e-14
        d0,d1 = (-half-origin)/direction, (half-origin)/direction
        near = np.maximum(near,np.minimum(d0,d1))
        far = np.minimum(far,np.maximum(d0,d1))
    return (far >= near).astype('uint8')


def red_pixels(img, box):
    b,g,r = cv2.split(img.astype('int16'))
    mask = (r>85) & (2*r>3*g) & (5*r>6*b)
    y,x = np.ogrid[:480,:832]
    mask &= (x>=180)&(x<600)&(y>=145)&(y<385)
    row = dict(red=int(mask.sum()), inside=int((mask & (box>0)).sum()))
    if mask.any():
        row['median_xy'] = np.median(np.argwhere(mask),axis=0)[::-1].tolist()
    return row


def depth_check(out, t, a, maps, multiplier):
    z,valid,k = vision(out,t,maps)
    fit,test,_ = points(a['ts'][t])
    edges = alignment.edges(z,valid)
    stats = []
    for c, depth in enumerate(z):
        mask = valid[c] & ~edges[c] & (depth>1e-3)
        camera = np.linalg.inv(a['views'][t,c]) @ a['ego'][t]
        x,y,_ = alignment.anchors(fit,camera,k[c],mask)
        u,v,gt = alignment.anchors(test,camera,k[c],mask)
        mask[y,x] = False
        keep = mask[v,u]
        ratio = (depth[v,u] / gt)[keep]
        stats.append(dict(n=len(ratio), raw=float(abs(ratio-1).sum()),
                          scaled=float(abs(multiplier*ratio-1).sum())))
    return stats


def verify(base):
    arms = 'BDF'
    videos = [next((base/k).glob('*/generated.mp4')) for k in arms]
    for k,v in zip(arms,videos):
        assert sha(v)==json.loads((base/k/'video.json').read_text())[v.name]['sha256']
    for name in ['intrinsics','cam_c2w_world']:
        np.testing.assert_array_equal(*(np.load(base/k/'camera_pose.npz')[name] for k in 'CE'))
    captures = [cv2.VideoCapture(str(p)) for p in videos]
    a = dict(np.load(base/'poses.npz'))
    stats = json.loads((base/'E/stats.json').read_text())['rows']
    annotations = LOG/'annotations.feather'
    labels = ft.read_table(annotations).to_pylist()
    tracks = ['990258','486961']
    maps = sources(base)
    out = base/'box_audit.mp4'
    args = ['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1248x764','-r','10',
            '-i','-','-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-threads','4','-movflags','+faststart',str(out)]
    records = []
    sizes = []
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for t,ts in enumerate(a['ts']):
            row = {'frame':t}
            scale = stats[t]['height']['multiplier']
            row['scale'] = scale
            sizes.extend(depth_check(base,t,a,maps,scale))
            boxes = []
            for key in tracks:
                item, = [r for r in labels if r['timestamp_ns']==ts and r['track_uuid'].startswith(key)]
                b = projected_box(item, a['follow'], a['k'])
                boxes.append(b)
                row[key] = dict(area=int(b.sum()))
                if b.any():
                    y,x = np.where(b)
                    row[key]['xyxy'] = [int(x.min()),int(y.min()),int(x.max()),int(y.max())]
            sheet = np.full((764,1248,3),(34,26,20),np.uint8)
            for j,(arm,name,cap) in enumerate(zip(arms,['B   Range-assisted','D   Visual depth','F   Visual + camera height'],captures)):
                ok,im = cap.read()
                assert ok
                row[arm] = red_pixels(im,boxes[0])
                p = cv2.imread(str(base/'ACE'[j]/f'frames_pc/{t:04d}.png'))
                row['ACE'[j]] = red_pixels(p,boxes[0])
                for mask,color in zip(boxes,[(80,220,130),(0,200,254)]):
                    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(im,contours,-1,color,2,cv2.LINE_AA)
                x, y = (j%2)*624,(j//2)*382
                sheet[y+22:y+382,x:x+624] = cv2.resize(im,(624,360),interpolation=cv2.INTER_AREA)
                cv2.putText(sheet,name,(x+10,y+17),0,.55,(246,242,233),1,cv2.LINE_AA)
            cv2.putText(sheet,f'EVALUATION ONLY    /    frame {t:02}     {t/10:.1f} s',(660,465),0,.72,(245,245,245),1,cv2.LINE_AA)
            for j,(name,color) in enumerate([('Sedan   |   labelled 3D box',(80,220,130)),
                                             ('Box truck   |   labelled 3D box',(0,200,254)),
                                             ('Outlines show possible extent.',(207,198,181)),
                                             ('Visibility and occlusion are unknown.',(207,198,181))]):
                cv2.putText(sheet,name,(660,532+46*j),0,.66,color,1,cv2.LINE_AA)
            proc.stdin.write(sheet.tobytes())
            records.append(row)
    assert proc.returncode==0
    for cap in captures:
        assert not cap.read()[0]
        cap.release()
    audit = cv2.VideoCapture(str(out))
    for i in range(len(records)):
        assert audit.read()[0]
    assert not audit.read()[0]
    audit.release()
    n = sum(r['n'] for r in sizes)
    original = json.loads((base/'test.json').read_text())['summary']
    summary = {k:sum(r[k] for r in sizes)/n for k in ('raw','scaled')}
    assert n==original['pixels'] and abs(summary['raw']-original['raw'])<1.e-6
    summary.update(pixels=n,coverage=float(np.mean([s['coverage_off_ego'] for s in stats])),
                   scale=np.percentile([r['scale'] for r in records],[0,50,100]).tolist(),
                   truck_frames=[r['frame'] for r in records if r[tracks[1]]['area']>0])
    for key in 'ABCDEF':
        summary[key] = dict(red=sum(r[key]['red'] for r in records),
                            inside=sum(r[key]['inside'] for r in records))
    print(summary)
    with (base/'audit.json').open('x') as f:
        json.dump(dict(summary=summary,video_sha256=sha(out),annotation_hash=sha(annotations),rows=records),f,indent=2)


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
