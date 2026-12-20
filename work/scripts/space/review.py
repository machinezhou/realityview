"""Make standalone native-resolution review clips and a local, network-free reader."""
import json
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np
from PIL import ImageFont,ImageDraw,Image
from common import BASE,ROOT,Video,N,digest,meta,save
from paired_video import FONT

FOLDERS = dict(A='study_native5',B='study_matched5',C='study_visual5',D='product_visual5',
               E='product_visual20',F='product_visual50',G='objects_product',H='objects_study',I='study_ground5')
TITLES = dict(A='全角域源距离',B='双切面域源距离',C='视觉距离 · 研究位姿',D='视觉距离 · 视觉位姿',
              E='纯视觉 2 秒',F='纯视觉 5 秒',G='离线运动 · 纯视觉',H='离线运动 · 源距离',I='视觉距离 · 地面校正')
MOVIES = dict(gt='原生 Follow GT · 仅评估',points='单点',raw='局部表面',current='回源后同期',history='加静态历史',
              source='纹理来源',status='冲突与支持',z='目标光轴深度',evaluation='历史版后验核对',
              filtered='动态限同期',guard='压制穿透候选',motion='占据与冲突',tracks='关联编号')

def background(names,w,h):
    im=Image.new('RGB',(2*w,2*(h+40)),'#112031')
    draw=ImageDraw.Draw(im)
    font=ImageFont.truetype(FONT,20,index=2)
    for i,title in enumerate(names):
        draw.text((w*(i%2)+13,(h+40)*(i//2)+4),title,font=font,
                  fill=['#7ae2ce','#dcecf8','#ffc891','#abbfff'][i])
    return np.asarray(im)[:,:,::-1].copy()


def grid(clips,names,w,h,n):
    canvas=background(names,w,h)
    caps=[]
    for path in clips:
        cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,2])
        assert cap.isOpened(),path
        caps.append(cap)
    for t in range(n):
        for j,cap in enumerate(caps):
            ok,pic=cap.read()
            assert ok
            y=(40+h)*(j//2)+40;x=w*(j%2)
            if pic.shape[:2]!=(h,w):
                scale=min(h/pic.shape[0],w/pic.shape[1])
                pic=cv.resize(pic,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
                y+=(h-pic.shape[0])//2;x+=(w-pic.shape[1])//2
            canvas[y:y+pic.shape[0],x:x+pic.shape[1]]=pic
        yield t,canvas
    for cap in caps:
        assert not cap.read()[0]
        cap.release()


def page(out,report,config):
    template=Path(__file__).with_name('player.html').read_text()
    for name,s in config['clips'].values():
        assert (out/s).is_file(),s
    for p in config['pages']:
        assert set(p['views'])<=set(p.get('options',config['clips']))
    assert (out/report).is_file()
    data=json.dumps(config,ensure_ascii=False).replace('</',r'<\/')
    doc=template.replace('@@CONFIG@@',data).replace('@@REPORT@@',report)
    assert '@@' not in doc
    script=doc.split('<script>')[1].split('</script>')[0]
    subprocess.run(['node','--check'],input=script,text=True,check=True)
    with open(out/'index.html','x') as f:f.write(doc)


def build():
    # Page is created only after all single-channel clips are decoded and checked.
    clips={'input':['四路鱼眼 · 原始输入播放副本','../paired_study/lenses.mp4']}
    for prefix,folder in FOLDERS.items():
        ref=meta(BASE/'review'/folder/'audit.json')
        for name,sha in ref['films'].items():
            path=f'review/{folder}/{name}.mp4'
            assert sha==digest(BASE/path)
            label=TITLES[prefix]+' / '+MOVIES[name]
            if name=='history' and prefix not in 'EF':
                label+=' 0.5 秒'
            if name=='gt':
                label=MOVIES[name]
            clips[prefix+name]=[label,path]
    pages=[]
    def group(label,ids,hint):
        pages.append(dict(label=label,views=ids.split(),hint=hint))
    group('2.1　已知几何','Agt Apoints Araw Acurrent','左上仅作后验。依次看单点、局部表面和回源核查。路面颗粒恢复后，仍可见背景穿入货厢。')
    group('2.1　空间证据','input Az Asource Astatus','原生鱼眼按前后、左右排列。深度、来源、冲突图对应 0.5 秒历史版。自车位置保留未知。')
    group('2.2　深度','Agt Bcurrent Ccurrent Icurrent','右上固定双切面可达域，下排依次为视觉距离与近地尺度对照。比较路沿、车侧和标线。')
    group('2.3　位姿','Chistory Dhistory Cstatus Dstatus','上排仅改变自车位姿，均有 0.5 秒历史。下排黄色为新增历史。放大护栏和路面。')
    group('2.5　历史','Dcurrent Dhistory Ehistory Fhistory','按当前、过去 0.5 秒、2 秒、5 秒排列。前五秒为逐步积累期。各组都不使用未来观测。')
    group('2.6　运动','Agt Gfiltered Gguard Gmotion','离线运动掩膜含未来信息。近车仅取同期。压制冲突会扩大黑洞，检查车侧和护栏的误删。')
    group('2.6　身份','Agt Gtracks Hguard Gguard','上排观察车辆离开时刻和轨迹碎片。下排对照已知源距离与视觉估深时的遮挡约束，两者角域也不同。')
    group('后验核对','Agt Ahistory Aevaluation Devaluation','下排为已知几何与纯视觉各自历史版的误差图。绿色为同面候选，红色为穿透，橙色为过近，紫色为其余错位，青色为历史匹配。')
    out=BASE/'panels'
    out.mkdir()
    receipt={}
    for i,p in enumerate(pages):
        names,paths=zip(*(clips[k] for k in p['views']))
        dest=out/f'{i+1:02d}.mp4'
        stream=Video(dest,1664,1040)
        for t,pic in grid([BASE/path for path in paths],names,832,480,N):
            stream.write(pic)
        receipt[dest.name]=stream.finish()
        clips['board'+str(i)]=[p['label']+' · 四格合片',str(dest.relative_to(BASE))]
    save(out/'receipt.json',receipt)
    config=dict(title='四路真实取色能覆盖多少环境？',badge='Town02　·　101 帧　·　10 Hz　·　关闭生成',
                times=[j*.1 for j in range(N)],events=[[16,'灯杆'],[40,'货车接近'],[45,'车顶穿透'],[51,'货车离开'],
                        [56,'限速牌'],[63,'轿车交会'],[71,'轿车离开'],[96,'路口建筑']],
                legend='黑色表示无支持或主动拒绝，黑色原物也可能有观测。来源图以青、蓝、橙、紫对应前、后、左、右，黄色为历史。支持图中暗绿为单路，亮绿为共视，蓝色为深度竞争，红色为回源未通过。运动图中绿为同期动态，橙为假设占据，红为压制的远点。暖色深度较近。合片和播放副本经过编码，数值核查用无损记录。',pages=pages,clips=clips)
    page(BASE,'../../reports/phase2/space.md',config)
    print(len(clips),'clips',len(pages),'presets')


if __name__=='__main__':
    build()
