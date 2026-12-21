"""Evaluation only. Read the finished native clip, never write into the model tree."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from paired_common import ROOT, N, Video, digest, meta, pose, save, verify_video

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
PANELS = {
    'pc': ('第二阶段  /  冻结纯视觉投影', '#aec9ff'),
    'gen': ('DriveRender  /  原生整帧生成', '#70e8cb'),
    'gt': ('CARLA  /  同机位参考，仅供评估', '#ffce83'),
    'alpha': ('覆盖掩膜  /  白色为有来源像素', '#e2e8f2'),
    'motion': ('运动掩膜  /  黄色为同期可见运动候选', '#ffe27f'),
}


@lru_cache(maxsize=10)
def heading(route, key):
    title, color = PANELS[key]
    band = Image.new('RGB', (832, 48), '#0c1826')
    draw = ImageDraw.Draw(band)
    draw.rectangle((0, 0, 5, 47), fill=color)
    draw.text((18, 23), title, font=ImageFont.truetype(FONT, 21, index=2), fill=color, anchor='lm')
    draw.text((590, 24), route+'   ·   8 m', font=ImageFont.truetype(FONT, 17, index=2),
              fill='#b3bfd3', anchor='rm')
    return cv.cvtColor(np.asarray(band), cv.COLOR_RGB2BGR)


def panel(route, key, image, t):
    band = heading(route, key).copy()
    cv.putText(band, f'F{t:03d}    {t/10:04.1f} s', (630, 31), cv.FONT_HERSHEY_DUPLEX,
               .60, (235, 236, 240), 1, cv.LINE_AA)
    return np.vstack([band, image])


def review(here):
    folder, out = here/'native/model', here/'review'
    native = folder/(here.name+'_input')/'generated.mp4'
    orig = verify_video(native)
    spec = meta(folder/'measurements.json')
    check = meta(here/'check/pass.json')
    assert spec['status'] == check['status'] == 'PASS' and spec['no_source_video']
    assert spec['seed'] == 0 and spec['existing_prompt_cache']
    for key in ('alpha_mean', 'dynamic_mean'):
        assert spec[key] == check[key]
    roll = spec['result']
    assert (roll['frames'], roll['windows'], roll['denoiser_calls'], roll['padded_input_frames']) == (101, 6, 12, 16)
    assert digest(here/'conditions.json') == check['conditions']
    assert digest(here/'selection/selected.json') == check['selection']
    assert digest(here/'input/masks.npz') == meta(here/'selection/selected.json')['masks']
    frozen = meta(here/'conditions.json')
    with np.load(here/'input/masks.npz') as f:
        alpha, moving = [np.unpackbits(f[k]).reshape(f['shape']).view(bool) for k in ('alpha', 'dynamic')]
    if here.name == 'straight':
        route, ref, key, start = 'Town02  直行', ROOT/'runs/space01/truth_8m', 'rgb', 0
    else:
        route, ref, key, start = 'Town01  右转', ROOT/'runs/transfer01/raw/rgb', 'mid', 100
    sensor = meta(ref/'sensors.json')[key]
    assert sensor['wh'] == [832, 480] and sensor['fov'] == 110
    np.testing.assert_allclose(pose(sensor), frozen['view'], rtol=0, atol=2e-6)
    trace = [json.loads(l) for l in (ref/'trace.jsonl').read_text().splitlines()][start:start+N]
    np.testing.assert_allclose(np.diff([r['seconds'] for r in trace]), .1, atol=1e-6)
    cap = cv.VideoCapture(str(native))
    assert cap.isOpened() and cap.get(cv.CAP_PROP_FPS) == 10
    videos = {k: Video(out/(k+'.mp4'), 1664, 1056 if k == 'conditions' else 528)
              for k in ('comparison', 'reference', 'conditions')}
    for t in range(N):
        raw = ref/f'{start+t:03d}.npz'
        assert trace[t]['t'] == start+t and digest(raw) == trace[t]['sha256']
        with np.load(raw) as f:
            truth = f[key]
        png = here/f'input/frames_pc/{t:04d}.png'
        assert digest(png) == frozen['frames'][t]['rgb']
        ok, gen = cap.read()
        assert ok and gen.shape == truth.shape == (480, 832, 3)
        pc = panel(route, 'pc', cv.imread(str(png)), t)
        generated = panel(route, 'gen', gen, t)
        gt = panel(route, 'gt', truth, t)
        a = np.zeros_like(gen)
        a[alpha[t]] = 255
        m = np.zeros_like(gen)
        m[moving[t]] = (63, 222, 255)
        videos['comparison'].write(np.hstack([pc, generated]))
        videos['reference'].write(np.hstack([generated, gt]))
        videos['conditions'].write(np.vstack([np.hstack([pc, panel(route, 'alpha', a, t)]),
                                               np.hstack([panel(route, 'motion', m, t), generated])]))
    assert not cap.read()[0]
    cap.release()
    hashes = {k: v.finish() for k, v in videos.items()}
    assert orig == digest(native)
    save(out/'videos.json', dict(route=here.name, native=orig, comparisons=hashes, frames=N, fps=10,
         pts_ms=list(range(0, 10001, 100)), reference_start=start, reference_key=key,
         sensors=digest(ref/'sensors.json'), trace=digest(ref/'trace.jsonl'),
         measurements=digest(folder/'measurements.json'), script=digest(Path(__file__))))
    print(here.name, orig, len(videos), 'synchronized comparisons PASS')


if __name__ == '__main__':
    review(Path(sys.argv[1]))
