"""Native target and three unwarped alternatives. Labels are rendered only after inference."""
from pathlib import Path
import json
import sys
from PIL import Image,ImageDraw,ImageFont

import cv2
import numpy as np

from paired_common import N, OUT, Video, digest, meta, save, verify_video
from paired_assess import masks, TRUCK, SEDAN

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
WHITE, GREEN, GOLD, BLUE = '#eef4fb','#81ebc3','#ffd381','#80caff'
PLANS = {
 'depth_time':[('mid','模拟器真值  ·  6 m'),('gen_mid_limit2','同切面源深度后生成'),
               ('gen_mid_single2','单时刻估深后生成'),('gen_mid_visual2','三时刻估深后生成')],
 'temporal':[('mid','模拟器真值  ·  6 m'),('gen_mid_guess','单时刻前景颜色提示'),
             ('gen_mid_estimated_guard','视觉估速  ·  只去冲突背景'),('gen_mid_estimated_guess','视觉估速  ·  前景颜色提示')],
 'history':[('mid','模拟器真值  ·  6 m'),('gen_mid_moving','当帧  ·  加运动标记'),
             ('gen_mid_static','排除历史运动点'),('gen_mid_withhold','再保护疑似前景区域')],
 'source':[('mid','模拟器真值  ·  6 m'),('mid_native','四鱼眼  ·  已知源深度'),
           ('mid_limit2','双切面  ·  已知源深度'),('mid_visual2','双切面  ·  视觉估深')],
 'repair':[('mid','模拟器真值  ·  6 m'),('gen_mid_native','全角域源深度投影后生成'),
           ('gen_mid_visual1','单切面估深后生成'),('gen_mid_visual2','双切面估深后生成')],
 'heights':[('mid','6 m  ·  模拟器真值'),('gen_mid_visual2','6 m  ·  视觉估深后生成'),
            ('low','4.5 m  ·  模拟器真值'),('gen_low_visual2','4.5 m  ·  视觉估深后生成')],
 'occlusion':[('mid','6 m  ·  模拟器真值'),('gen_mid_moving','仅加运动标记'),
               ('gen_mid_guard','再移除疑似穿透背景'),('gen_mid_guess','再给前景颜色提示')],
 'controlled':[('mid','6 m  ·  模拟器真值'),('gen_mid_limit2','源深度  ·  无运动标记'),
              ('gen_mid_visual2','视觉深度  ·  无运动标记'),('gen_mid_guess','视觉深度  ·  前景颜色提示')]
}


def open_render(name):
    root = OUT/name
    movie, = root.glob('*/generated.mp4')
    info = meta(root/'measurements.json')
    assert info['seed']==0 and info['status']=='PASS' and info['result']['frames']==N
    assert digest(movie)==meta(root/'video.json')['generated.mp4']['sha256']
    return cv2.VideoCapture(str(movie)), info


def create(name,plan):
    clips,labels = {},{}
    reference = None
    panel = Image.new('RGB',(1664,1080),'#121b26')
    pen = ImageDraw.Draw(panel)
    font = ImageFont.truetype(FONT,25,index=2)
    for i,(path,title) in enumerate(plan):
        x,y = 832*(i%2),540*(i//2)
        pen.text((x+22,y+10),title,GREEN if path in ('mid','low') else (BLUE if path.startswith('gen_') else GOLD),font)
        if path.startswith('gen_'):
            clips[path],info = open_render(path)
            if reference is None:
                reference=info
            for key in ['source','seed','weights','result','prompt_sha256']:
                assert reference[key]==info[key]
        elif path not in ('mid','low'):
            labels[path]=meta(OUT/path/'log.json')['frames']
    base = cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGB2BGR)
    video = Video(OUT/(name+'.mp4'),1664,1080)
    for t in range(N):
        sheet = base.copy()
        with np.load(OUT/f'target_truth/{t:03d}.npz') as gt:
            for i,(key,title) in enumerate(plan):
                if key in ('mid','low'):
                    image = gt[key+'_bgr']
                elif key in clips:
                    ok,image = clips[key].read()
                    assert ok
                else:
                    file = OUT/key/f'frames_pc/{t:04d}.png'
                    assert digest(file)==labels[key][t]['rgb']
                    image = cv2.imread(str(file))
                x,y = 832*(i%2),540*(i//2)
                sheet[y+60:y+540,x:x+832] = image
                cv2.putText(sheet,f'{t:03d}    /    {t/10:04.1f} s',(x+621,y+39),0,.73,(241,231,217),1,cv2.LINE_AA)
        video.write(sheet)
    sha = video.finish()
    for cap in clips.values():
        assert not cap.read()[0]
        cap.release()
    save(OUT/(name+'.json'),dict(sha256=sha,layout=plan,script=digest(Path(__file__))))


def red(bgr):
    b,g,r = cv2.split(bgr.astype('int16'))
    return (r>75)&(r*100>135*g)&(r*100>125*b)


def scores(name):
    # Compare red evidence only, not semantic identity or actual object detection.
    path = OUT/name
    cap,_ = open_render(name)
    target = name.split('_')[1]
    rows = []
    for t in range(N):
        ok,img = cap.read()
        assert ok
        with np.load(OUT/f'target_truth/{t:03d}.npz') as data:
            gt = {k:data[target+'_'+k] for k in ['bgr','class','id','z']}
        regions = masks(gt)
        visible = regions['truck']|regions['sedan']
        ground = red(gt['bgr'])&visible
        prediction = red(img)
        row=dict(t=t,red=int(ground.sum()),pred=int(prediction.sum()),hit=int((ground&prediction).sum()),
                 outside=int((~visible&prediction).sum()))
        for key in ('truck','sedan'):
            obj = regions[key]
            row[key] = dict(pixels=int(obj.sum()),red=int((obj&ground).sum()),hit=int((obj&ground&prediction).sum()),
                            inside=int((obj&prediction).sum()))
        rows.append(row)
    assert not cap.read()[0]
    cap.release()
    summary = {}
    for key,times in [('truck',TRUCK),('sedan',SEDAN)]:
        sub = [rows[t][key] for t in times]
        totals = {k:sum(item[k] for item in sub) for k in sub[0]}
        totals['outside_all_objects'] = sum(rows[t]['outside'] for t in times)
        summary[key] = totals
    save(path/'colour.json',dict(summary=summary,rows=rows))
    print(name,[round(100*r['hit']/max(1,r['red']),1) for r in summary.values()])


if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg.startswith('gen_'):
            scores(arg)
        else:
            create(arg,PLANS[arg])
