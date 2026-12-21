"""Review copies only. Top row at original size, diagnostics below."""
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
import cv2 as cv
import numpy as np
from scores import SPEC

GREEN = (165, 217, 56)
RED = (86, 88, 246)
AMBER = (56, 191, 255)
BLUE = (240, 158, 93)
GREY = (99, 88, 79)
DARK = (29, 20, 13)
WHITE = (246, 241, 235)
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'


@lru_cache(maxsize=8)
def bar(items):
    im = Image.new('RGB', (832, 48), DARK[::-1])
    p = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, 20, index=2)
    x = 16
    for text, color in items:
        p.text((x, 23), text, font=font, anchor='lm', fill=color[::-1])
        x += int(p.textlength(text, font=font)) + 22
    assert x < 832
    return cv.cvtColor(np.asarray(im), cv.COLOR_RGB2BGR)


def render(route, t, pc, gen, gt, masks, fields):
    geom, changes, filled = [np.full_like(pc, DARK) for _ in range(3)]
    geom[masks['match']] = GREEN
    geom[masks['mismatch']] = RED
    geom[masks['direction']] = BLUE
    geom[masks['hole']] = AMBER
    changes[masks['covered']] = GREY
    changes[masks['covered'] & fields['gain']] = GREEN
    changes[masks['covered'] & fields['loss']] = RED
    filled[masks['hole']] = RED
    filled[masks['hole'] & (fields['after'] <= 120)] = AMBER
    filled[masks['hole'] & fields['post20']] = GREEN
    title = ('Town02  直行' if route == 'straight' else 'Town01  右转')+'   /   8 m'
    top = np.hstack([bar((('01    冻结投影', WHITE), (title, BLUE))),
                     bar((('02    DriveRender   /   原生生成', GREEN),)),
                     bar((('03    CARLA   /   同机位真值', AMBER),))])
    for x in [600, 1432, 2264]:
        cv.putText(top, f'F{t:03d}     {t/10:04.1f} s', (x, 32), cv.FONT_HERSHEY_DUPLEX, .69, WHITE, 1, cv.LINE_AA)
    bands = np.hstack([
        bar((('投影分区', WHITE), ('● 类别和深度相符', GREEN), ('● 不符', RED), ('● 仅方向', BLUE), ('● 空洞', AMBER))),
        bar((('有来源  /  色差变化', WHITE), ('● 改善 > 10', GREEN), ('● 变化 ≤ 10', WHITE), ('● 变差 > 10', RED))),
        bar((('空洞  /  生成后色差', WHITE), ('● ≤ 20', GREEN), ('● 20 至 40', AMBER), ('● > 40', RED)))])
    return np.vstack([top, np.hstack([pc, gen, gt]), bands, np.hstack([geom, changes, filled])])
