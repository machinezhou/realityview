"""Synchronized visual evidence. Labels and hatching are rendered after inference only."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageFont, ImageDraw
import pyarrow.feather as ft

from av2_control import sha
from motion_review import verify
from motion_scale_eval import ROOT, LABELS, IDS, COLORS
from motion_visibility import nearest_face

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
MASKS = Path('runs/av2_masks')


def run():
    gt = json.loads((ROOT/'visibility.json').read_text())
    meta = json.loads((ROOT/'inputs.json').read_text())
    poses = dict(np.load(ROOT/'poses.npz'))
    data = ft.read_table(LABELS).to_pylist()
    labels = [{x['timestamp_ns']:x for x in data if x['track_uuid'].startswith(i)} for i in IDS]
    stats = json.loads((ROOT/'C/stats.json').read_text())['rows']
    movie, = (ROOT/'D').glob('*/generated.mp4')
    assert sha(movie)==json.loads((ROOT/'scale_audit.json').read_text())['inputs']['D']
    assert sha(LABELS)==json.loads((ROOT/'tracks.json').read_text())['labels_sha256']
    cap = cv2.VideoCapture(str(movie))
    masks = json.loads((MASKS/'mask_manifest.json').read_text())['cameras'][5]
    assert meta['camera_order'][5] == masks['name'] == 'ring_rear_left'
    dest = ROOT/'event.mp4'
    cmd = ['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-s','1664x1080','-r','10',
           '-pix_fmt','bgr24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','14',
           '-threads','5','-movflags','+faststart',str(dest)]
    white, blue, amber, green = '#f2f7ff','#58def4','#ffcd47','#66e7a9'
    font = ImageFont.truetype(FONT,24,index=2)
    small = ImageFont.truetype(FONT,21,index=2)
    template = Image.new('RGB',(1664,1080),'#101922')
    pen = ImageDraw.Draw(template)
    for i, title in enumerate(['01    左后摄像头','02    四时刻深度投影','03    生成后叠加三维标注框','04    原始生成结果']):
        pen.text((22+i%2*832,11+i//2*540),title,white,font)
    pen.text((264,14),'青色为运动预测',blue,small)
    pen.text((1100,14),'七路针孔  ·  数据集位姿',blue,small)
    pen.text((365,554),'绿框   红色轿车',green,small)
    pen.text((558,554),'黄框   货车，斜线为框顶面',amber,small)
    pen.text((1120,554),'标注和运动预测均未输入本组模型',blue,small)
    for j, line in enumerate(['AV2   /   10 Hz','右转路口','同一参考时刻','曝光差见下方']):
        pen.text((648,94+38*j),line,white if j<2 else '#adc0d4',small)
    pen.text((648,347),'货车框顶面',amber,small)
    pen.text((648,388),'占框投影比例',white,small)
    boxes = {r['t']:r for r in gt[IDS[1]]['rows']}
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for t, sample in enumerate(meta['frames']):
            ok, gen = cap.read()
            assert ok
            img = template.copy()
            pen = ImageDraw.Draw(img)
            pen.text((1335,11),f'{t:03d}   /   {t/10:04.1f} s',white,font)
            delta = (sample['cameras_ns'][5]-sample['timestamp_ns'])/1e6
            pen.text((648,251),f'{delta:+.1f} ms',blue,font)
            row = boxes.get(t)
            value = f"{100*row['roof']/row['area']:.1f}%" if row else '未入画'
            pen.text((648,434),value,amber,font)
            canvas = cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR)
            p = ROOT/f'images/{t:03d}_5.jpg'
            assert sha(p) == sample['sha256'][5]
            src = cv2.imread(str(p))
            h,w = src.shape[:2]
            factor = min(620/w,480/h)
            out = (round(w*factor),round(h*factor))
            clip = cv2.resize(src,out,interpolation=cv2.INTER_AREA)
            m = MASKS/f"frame/{masks['name']}/{t:05d}.png"
            assert sha(m)==masks['masks'][t]['sha256']
            with Image.open(m) as im:
                fg = cv2.resize(np.array(im),out,interpolation=cv2.INTER_NEAREST)
            clip[fg>0] = np.rint(clip[fg>0]*.72+np.array([70,62,5])).astype('uint8')
            lines, _ = cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(clip,lines,-1,(255,245,10),2,cv2.LINE_AA)
            u,v = (632-out[0])//2,60+(480-out[1])//2
            canvas[v:v+out[1],u:u+out[0]] = clip
            proj = ROOT/f'C/frames_pc/{t:04d}.png'
            assert sha(proj)==stats[t]['sha256']
            canvas[60:540,832:] = cv2.imread(str(proj))
            canvas[600:,832:] = gen
            for j,(track,color) in enumerate(zip(labels,COLORS)):
                ann = track.get(sample['timestamp_ns'])
                if ann is None:
                    continue
                y,x,_,n = nearest_face(ann,poses)
                if not len(y):
                    continue
                mask = np.zeros((480,832),np.uint8)
                mask[y,x] = 1
                if j == 1:
                    assert int(mask.sum()) == row['area']
                    lines = ((x+y)%15<2) & (n[:,2]>0)
                    gen[y[lines],x[lines]] = color
                curves, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(gen,curves,-1,color,2,cv2.LINE_AA)
            canvas[600:,:832] = gen
            enc.stdin.write(canvas.tobytes())
    assert enc.returncode==0 and not cap.read()[0]
    cap.release()
    with (ROOT/'event.json').open('x') as f:
        json.dump(dict(sha256=verify(dest),generated=sha(movie),visibility=sha(ROOT/'visibility.json'),
                       font=sha(Path(FONT)),labels=sha(LABELS)),f,indent=2)


if __name__ == '__main__':
    run()
