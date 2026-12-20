"""Evaluate only frozen videos. Use the native target to align static points across time."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paired_common import N, OUT, Video, digest, meta, save
from paired_video import BLUE, FONT, GREEN, WHITE, open_render

GROUPS = {1:'road', 2:'sidewalk', 3:'building', 6:'pole', 9:'vegetation', 24:'line', 28:'rail'}
ARMS = ('gen_mid_native', 'gen_mid_visual2', 'gen_mid_moving', 'gen_mid_estimated_guard')
SEAMS = (17, 37, 57, 77, 97)
KERNEL = np.ones((5,5), np.uint8)


def luminance(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def edges(gray):
    line = cv2.Canny(cv2.GaussianBlur(gray, (3,3), 0), 40, 100)
    return line>0, cv2.dilate(line, KERNEL)>0


def read_gt(t, hashes):
    path = OUT/f'target_truth/{t:03d}.npz'
    assert digest(path) == hashes[t][1]
    with np.load(path) as data:
        gt = {key:data['mid_'+key] for key in ('class','id','z','bgr')}
    labels, z = gt['class'], gt['z']
    cars = np.isin(labels, [14,15])
    exclusion = cv2.dilate(cars.astype('uint8'), np.ones((11,11),np.uint8))
    gt['valid'] = np.isin(labels, list(GROUPS)) & (exclusion==0) & (z>.25) & (z<120)
    return gt


def correspond(now, prev, pose, grid, k):
    # The coordinates here use the same half-pixel convention as the evaluation camera.
    v = (grid @ pose[:3,:3].T)*now['z'][:,:,None] + pose[:3,3]
    xy = (v @ k.T)[:,:,:2] / np.maximum(.01, v[:,:,2:])
    x,y = np.moveaxis(xy, -1, 0)
    valid = now['valid'] & (x>=1) & (x<830) & (y>=1) & (y<478) & (v[:,:,2]>.25)
    for key in ('class','id','valid'):
        sampled = cv2.remap(prev[key].astype('uint16'), xy, None, cv2.INTER_NEAREST)
        valid &= sampled == now[key]
    measured = cv2.remap(prev['z'], xy, None, cv2.INTER_NEAREST)
    valid &= abs(measured-v[:,:,2]) <= np.maximum(.20,.02*v[:,:,2])
    return xy, valid


def header():
    page = Image.new('RGB', (1664,1080), '#101b26')
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(FONT, 23, index=2)
    draw.text((20,12), '原生真值    /    静态环境核查', GREEN, font)
    draw.text((852,12), '生成    /    视觉估速后去除冲突背景', BLUE, font)
    draw.text((20,552), '边缘', WHITE, font)
    draw.text((120,552), '绿色   对齐', GREEN, font)
    draw.text((300,552), '橙色   漏失', '#ffc157', font)
    draw.text((490,552), '蓝色   新增', BLUE, font)
    draw.text((852,552), '静态重投影后灰度变化误差    /    暗到亮   0 至 80 级', WHITE, font)
    return cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR)


def summarize(rows, name, group):
    records = [item[name][group] for item in rows]
    def ratio(a,b,indices=range(N)):
        count = sum(records[i][b] for i in indices)
        return sum(records[i][a] for i in indices)/count if count else None
    return dict(pixels=sum(r['n'] for r in records), lines=sum(r['gt'] for r in records),
                mae=ratio('error','n'), recall=ratio('covered','gt'), precision=ratio('correct','pred'),
                overlap=sum(r['shared'] for r in records), temporal=ratio('change','shared'),
                boundary=ratio('change','shared',SEAMS),
                interior=ratio('change','shared',[t for t in range(1,N) if t not in SEAMS]))


def audit():
    params = dict(np.load(OUT/'poses.npz'))
    poses, k = params['ego'] @ params['mid'], params['mid_k']
    y,x = np.mgrid[:480,:832].astype('f')
    grid = np.stack([x,y,np.ones_like(x)], -1) @ np.linalg.inv(k).T
    hashes = meta(OUT/'labels.json')['frame_hashes']
    clips = {name:open_render(name) for name in ARMS}
    for _, info in clips.values():
        for key in ('source','weights','result','prompt_sha256'):
            assert info[key] == clips[ARMS[0]][1][key]
    video = Video(OUT/'environment.mp4', 1664,1080)
    base = header()
    previous = {}
    rows = []
    for t in range(N):
        gt = read_gt(t, hashes)
        gray = luminance(gt['bgr'])
        line, near = edges(gray)
        if t:
            xy, shared = correspond(gt, prev, np.linalg.inv(poses[t-1]) @ poses[t], grid, k)
        else:
            shared = np.zeros_like(line)
        region = np.where(gt['valid'], gt['class'], 0)
        row = dict(t=t)
        for name, (cap, _) in clips.items():
            ok, img = cap.read()
            assert ok
            generated = luminance(img)
            pred, around = edges(generated)
            delta = generated.astype('f')-gray
            change = np.zeros_like(gray, dtype='f')
            if t:
                shifted = cv2.remap(previous[name], xy, None, cv2.INTER_LINEAR)
                change[shared] = abs(delta[shared]-shifted[shared])
            previous[name] = delta
            maps = dict(n=gt['valid'], error=abs(delta), gt=line, pred=pred, covered=line&around,
                        correct=pred&near, shared=shared, change=change)
            bins = {key:np.bincount(region.ravel(), weights=value.ravel(), minlength=29)
                    for key,value in maps.items()}
            row[name] = {title:{key:float(arr[i]) for key,arr in bins.items()} for i,title in GROUPS.items()}
        rows.append(row)
        sheet = base.copy()
        sheet[60:540, :832] = gt['bgr']
        sheet[60:540, 832:] = img
        overlay = gt['bgr']//4
        overlay[line&around & gt['valid']] = (158,235,99)
        overlay[line&~around & gt['valid']] = (45,169,255)
        overlay[pred&~near & gt['valid']] = (255,158,44)
        sheet[600:, :832] = overlay
        heat = cv2.applyColorMap(np.minimum(255,change*(255/80)).astype('uint8'),cv2.COLORMAP_INFERNO)
        heat[~shared] = (34,27,16)
        sheet[600:,832:] = heat
        cv2.putText(sheet, f'{t:03d}    /    {t/10:04.1f} s', (600,39), 0, .75, (241,232,220),1,cv2.LINE_AA)
        if t in SEAMS:
            cv2.putText(sheet, 'WINDOW', (1460,39), 0, .75, (109,205,255),2,cv2.LINE_AA)
        video.write(sheet)
        prev = gt
    for cap,_ in clips.values():
        assert not cap.read()[0]
        cap.release()
    summary = {name:{group:summarize(rows,name,group) for group in GROUPS.values()} for name in ARMS}
    save(OUT/'environment.json', dict(summary=summary, frames=rows, windows=SEAMS,
         script=digest(Path(__file__)), sha256=video.finish()))
    for name in ARMS:
        print(name, [(key,round(s['temporal'],2)) for key,s in summary[name].items()])


if __name__ == '__main__':
    audit()
