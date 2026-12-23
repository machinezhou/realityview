"""Build local review page and clean four-camera + geometry replay."""
from pathlib import Path
import subprocess,sys,json
import numpy as np
from scenery import PALETTE
from PIL import Image

def replay(d):
    src=Path(json.loads((d/'manifest.json').read_text())['source'])
    dst=d/'clean.mp4'
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-s','1920x1080',
            '-pix_fmt','rgb24','-r','10','-i','-','-pix_fmt','yuv420p','-c:v','libx264','-threads','4',
            '-crf','14','-preset','veryfast','-movflags','+faststart',str(dst)],stdin=subprocess.PIPE)
    try:
        for i in range(100):
            im=Image.new('RGB',(1920,1080),(13,18,25))
            gt=np.load(src/f'{i:03}_gt.npy')
            im.paste(Image.fromarray(gt),(0,0))
            with np.load(d/'input'/f'{i:03}.npz') as g:
                c=g['semantic']
                white=Image.fromarray((c>0).astype('uint8')*255)
                im.paste(white.resize((640,360)),(1280,0))
                v=PALETTE[c]
                v[c==1]=[75,89,107]
                v[g['instance']==1]=[89,190,255]
                v[g['instance']==2]=[255,175,90]
                v[g['instance']==3]=[125,220,167]
                v[g['attributes'][:,:,0]>0]=[241,50,56]
                im.paste(Image.fromarray(v).resize((640,360)),(1280,360))
            for j,a in enumerate(np.load(src/f'{i:03}_fish.npy')):
                im.paste(Image.fromarray(a).resize((360,360)),(60+480*j,720))
            proc.stdin.write(im.tobytes())
    finally:
        proc.stdin.close()
        assert proc.wait()==0

if __name__=='__main__':
    base=Path(sys.argv[1])
    replay(base)
    labels=['直行','制动','左转灯','右转灯','双闪与制动','切入','近车遮挡','无周车','弯道','弯道与制动']
    folders=[base.name]+[base.name+'_'+s for s in 'brake left right hazard cut occlusion empty turn turn_brake'.split()]
    buttons=''.join(f'<button onclick="choose({i})">{label}</button>' for i,label in enumerate(labels))
    with (base/'index.html').open('x') as f:
        f.write(f"""<!doctype html><meta charset=utf-8><title>RealityView · 同步审片</title>
<style>body{{background:#10161e;color:#dae6ef;font:16px system-ui;margin:2% auto;width:94%;max-width:1450px}}
button{{font:inherit;padding:7px 12px;margin:2px;border:0;border-radius:5px;background:#253246;color:white;cursor:pointer}}
button.on,button:hover{{background:#006a6e}} video{{display:block;width:100%;max-height:66vh;background:black;margin:12px 0}}
p{{line-height:1.6}}small{{color:#72d3cf}}</style>
<small>REALITYVIEW · V1.1　/　Town02　/　10 Hz</small><h2>第一阶段 · 配对审片</h2>
<div id="seq">{buttons}</div><video controls id="v" preload="metadata"></video>
<button onclick="playFile('pair')">配对叠图</button><button onclick="playFile('target')">目标原片预览</button>
<button onclick="playFile('lights')">逐车灯态</button><button id="clean" onclick="playFile('clean')">直行无叠线版</button>
<button onclick="step(-1)">上一帧</button><button onclick="step(1)">下一帧</button> <span id="pos"></span>
<p id="desc"></p><p>底排从左至右为前、后、左、右。灯区颜色只标灯具位置。逐车灯态中斜杠左侧为请求，右侧为近景光学判读，问号表示未知。视频为压缩预览，监督保留原始 RGB。</p>
<script>const dirs={json.dumps(folders)}, video=document.querySelector('video');let n=0;
function choose(i){{n=i;[...document.querySelectorAll('#seq button')].forEach((b,j)=>b.classList.toggle('on',i===j));clean.disabled=i!==0;clean.hidden=i!==0;video.src='';playFile(i?'pair':'clean',0)}}
function playFile(mode,t=video.currentTime||0){{video.src='../'+dirs[n]+'/'+mode+'.mp4';video.currentTime=t;
desc.textContent=mode==='lights'?'左为灯具近景，右为目标机位局部。B 制动，L 左转，R 右转。':mode==='clean'?'左上为 CARLA 目标，右上为纯白覆盖与实例调试图。蓝色自车，橙色前车，灰紫建筑，黄色路灯，绿色植被。':mode==='pair'?'右上为几何与叠图。绿色为表面边界，紫色为底面中心，青色为道路参考和提取的标线。':'原生目标机位 · 1280 × 720'}}
function step(d){{video.pause();video.currentTime=(Math.min(99,Math.max(0,Math.floor(video.currentTime*10+.001)+d))+.1)/10}}
video.ontimeupdate=()=>pos.textContent='第 '+Math.min(99,Math.floor(video.currentTime*10+.001))+' 帧 / 0–99';choose(0)</script>""")
