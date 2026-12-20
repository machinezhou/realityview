"""Post-inference review. Show the exact projection errors and both generations together."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paired_assess import frames, masks
from paired_common import OUT, RIG, Video, digest, meta, save
from paired_video import BLUE, FONT, GOLD, GREEN, WHITE, open_render


def layout():
    page = Image.new('RGB', (1920, 1080), '#101b26')
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(FONT, 25, index=2)
    small = ImageFont.truetype(FONT, 21, index=2)
    draw.text((20, 11), '模拟器真值   /   6 m   ·   仅供评估', GREEN, font)
    draw.text((852, 11), '视觉投影', WHITE, font)
    draw.text((1010, 13), '橙色   背景穿入车身', GOLD, small)
    draw.text((1260, 13), '青色   车身缺测', '#60e6ef', small)
    draw.text((20, 552), '生成   /   只标运动', BLUE, font)
    draw.text((852, 552), '生成   /   视觉估速后移除冲突背景', BLUE, font)
    draw.text((1698, 12), '合成鱼眼输入', WHITE, font)
    for i, name in enumerate(('前', '后', '左', '右')):
        draw.text((1672, 60+i*252), name, GREEN, small)
    return cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR)


def run():
    ref = meta(OUT/'inputs.json')
    assert tuple(ref['order']) == RIG
    label = 'mid_visual2'
    log = meta(OUT/label/'log.json')
    audit = meta(OUT/(label+'_audit.json'))['rows']
    arms = ['gen_mid_moving', 'gen_mid_estimated_guard']
    clips = [open_render(name) for name in arms]
    for key in ('source', 'seed', 'weights', 'result', 'prompt_sha256'):
        assert clips[0][1][key] == clips[1][1][key]
    base = layout()
    video = Video(OUT/'diagnosis.mp4', 1920, 1080)
    for t, gt, z, ok, sid, _ in frames(label):
        path = OUT/f'lenses/{t:03d}.npy'
        assert digest(path) == ref['frames'][t]
        canvas = base.copy()
        for j, lens in enumerate(np.load(path)):
            y = 60+j*252
            canvas[y:y+240, 1672:1912] = cv2.resize(lens, (240,240), interpolation=cv2.INTER_AREA)
        canvas[60:540, :832] = gt['bgr']
        path = OUT/label/f'frames_pc/{t:04d}.png'
        assert digest(path) == log['frames'][t]['rgb']
        image = cv2.imread(str(path))
        region = masks(gt)
        focus = region['truck'] | region['sedan']
        wrong = focus & ok & (sid != gt['id']) & ((z-gt['z']) > np.maximum(.20, .02*gt['z']))
        empty = focus & ~ok
        for sel, tag, color in ((wrong, 'far_other', (8,157,255)), (empty, 'holes', (239,230,96))):
            assert sel.sum() == sum(audit[t][name][tag] for name in ('truck', 'sedan'))
            image[sel] = color
        canvas[60:540, 832:1664] = image
        for j, (cap, _) in enumerate(clips):
            found, image = cap.read()
            assert found
            canvas[600:, j*832:(j+1)*832] = image
        cv2.putText(canvas, f'{t:03d}    /    {t/10:04.1f} s', (613,39),
                    0, .78, (241,232,220), 1, cv2.LINE_AA)
        video.write(canvas)
    for cap, _ in clips:
        assert not cap.read()[0]
        cap.release()
    save(OUT/'diagnosis.json', dict(sha256=video.finish(), script=digest(Path(__file__)),
         label=label, arms=arms, audit=digest(OUT/(label+'_audit.json'))))


if __name__ == '__main__':
    run()
