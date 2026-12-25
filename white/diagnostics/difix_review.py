"""Review sealed Difix outputs at the original resolution. References are used only here."""
from pathlib import Path
import argparse
import base64
import hashlib
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


LABELS = ['CARLA 参考', 'M 原始输出', 'Difix 直接修复', 'Difix 保护后']
TITLES = ['砖楼与窗框', '远处树木', '弯道与车辆', '路口与高楼', '路口下一帧']
# Fixed before restoration. Native pixels, identical crop for all methods.
CROPS = [(42,135), (680,36), (476,316), (713,13), (633,224)]
H, W = 720, 1280


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(p, obj):
    with p.open('x') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, allow_nan=False)


def font(size):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc',size,index=2)


def grid(items, labels, columns, header=48):
    w, h = items[0].size
    rows = len(items)//columns
    page = Image.new('RGB', ((w+8)*columns+8, (h+header)*rows+8), '#0d171f')
    draw = ImageDraw.Draw(page)
    for n,(a,label) in enumerate(zip(items, labels, strict=True)):
        x, y = 8+(n%columns)*(w+8), (n//columns)*(h+header)
        draw.text((x+6,y+6),f'{n+1:02}',font=font(23),fill='#7be1ca')
        draw.text((x+56,y+6),label,font=font(23),fill='#e7eff3')
        page.paste(a, (x,y+header))
    return page


def detail_sheet(out, sets):
    w,h,bar = 328,244,37
    page = Image.new('RGB',(4*(w+6)+6,52+5*(h+bar)+10),'#0d171f')
    draw = ImageDraw.Draw(page)
    for j,label in enumerate(LABELS):
        x = 6+j*(w+6)
        draw.text((x+6,6),str(j+1).zfill(2),font=font(23),fill='#7be1ca')
        draw.text((x+51,6),label,font=font(23),fill='#e7eff3')
    for i,group in enumerate(sets):
        x,y = CROPS[i]
        b = 50+i*(h+bar)
        draw.rectangle((6,b,page.width-6,b+bar-4),fill='#1b303d')
        draw.text((16,b+1),group['key'],font=font(18),fill='#82dbd0')
        draw.text((253,b+1),TITLES[i],font=font(18),fill='#d6e4ec')
        draw.text((page.width-156,b+1),'原尺寸局部',font=font(17),fill='#a6bfce')
        for j,f in enumerate(group['paths'][:4]):
            with Image.open(f) as im:
                page.paste(im.crop((x,y,x+w,y+h)),(6+j*(w+6),b+bar))
    page.save(out/'details.png')


def measures(images, sem, alpha):
    # CARLA raw semantic ids per carla.CityObjectLabel, independent of SR object ids.
    gt = images[0].astype('i2')
    preds = np.stack(images[1:],2).astype('i2')
    err = preds - gt[:,:,None,:]
    diff = np.abs(preds-preds[:,:,:1])
    changed = diff.max(-1)
    gray = gt.sum(-1,dtype='i2')
    yp = preds.sum(-1,dtype='i2')
    ref, response = np.diff(gray,axis=1),np.diff(yp,axis=1)
    zones = dict(frame=sem>=0, edited=alpha>0, protected=alpha==0, car=(sem>=14)&(sem<=19),
                 person=(sem==12)|(sem==13), line=sem==24, road=sem==1, signal=sem==7,
                 sign=sem==8, building=sem==3, trees=sem==9,
                 bg=(sem==3)|(sem==9), bg_edited=((sem==3)|(sem==9))&(alpha>0))
    records = {}
    for k,m in zones.items():
        n = int(m.sum())
        if not n:
            records[k] = dict(n=0)
            continue
        common = m[:,1:]&m[:,:-1]
        strong = common & (np.abs(ref)>60)
        flat = common & (np.abs(ref)<15)
        a = np.abs(err[m]).sum((0,2))
        r = response[strong]
        den = int(np.abs(ref[strong]).sum())
        aligned = (r*np.sign(ref[strong,None])).sum(0)
        mag = np.abs(r).sum(0)
        fake = (np.abs(response[flat])>60).sum(0)
        records[k] = dict(n=n, allowed=int((m&(alpha>0)).sum()), abs=a.tolist(),
            changed=(changed[m]>0).sum(0).tolist(), over10=(changed[m]>10).sum(0).tolist(),
            max_change=changed[m].max(0).tolist(), strong=int(strong.sum()), den=den,
            aligned=aligned.tolist(), magnitude=mag.tolist(), flat=int(flat.sum()), fake=fake.tolist())
    assert records['protected']['max_change'][2]==0
    return records


def aggregate(rows):
    out = {}
    for zone in rows[0]:
        rr = [x[zone] for x in rows if x[zone]['n']]
        if not rr:
            out[zone] = {'n':0}
            continue
        total = {k:np.sum([x[k] for x in rr],axis=0) for k in rr[0]}
        def metric(k,den,unit=1):
            return (total[k]*unit/den).tolist() if den else None
        out[zone] = dict(n=int(total['n']), allowed=int(total['allowed']),
            changed=total['changed'].tolist(), over10=total['over10'].tolist(),
            max_change=np.max([a['max_change'] for a in rr],0).tolist(),
            mae=metric('abs',3*total['n']), strong=int(total['strong']),
            match=metric('aligned',total['den'],100), magnitude=metric('magnitude',total['den'],100),
            fake_per_million=metric('fake',total['flat'],1e6))
    return out


def motion(sets):
    # A two-frame diagnostic only. Use the same white warp and common-valid mask for all.
    prev,cur = sets[-2:]
    assert cur['name']==prev['name'] and cur['t']==prev['t']+1
    assert abs(cur['ns']-prev['ns']-100000000)<1000
    yy,xx = np.indices((H,W),dtype='f4')
    with np.load(cur['geometry']) as a, np.load(prev['geometry']) as b:
        shift = a['backward'].astype('f4')
        mx,my = xx+shift[...,0],yy+shift[...,1]
        def warp(im,near=False):
            return cv2.remap(im,mx,my,cv2.INTER_NEAREST if near else cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT)
        mask = ((a['attributes'][...,3]&2)>0) & np.isin(a['semantic'], [3,7])
        mask &= (mx>=0)&(my>=0)&(mx<W-1)&(my<H-1)
        mask &= warp(b['instance'].astype('f4'),True)==a['instance']
    def pixels(elem):
        return [np.asarray(Image.open(f),dtype='f4') for f in elem['paths'][:4]]
    before,after = pixels(prev),pixels(cur)
    assert mask.any()
    values = []
    for i in range(1,4):
        e1,e0 = after[i]-after[0],before[i]-before[0]
        values.append(float(np.abs(e1-warp(e0))[mask].mean()))
    return dict(n=int(mask.sum()), abs_change_in_error=values)


def load_images(inputs, fixed, row, approved):
    key, t = row['key'],row['t']
    assert key==approved['key'] and sha(row['geometry'])==row['geometry_sha']
    pair = Path('runs/s23/pairs')/row['name']
    audit = read(pair/'audit.json')
    assert sha(pair/'review.json')==audit['review']
    assert sha(pair/'inputs.json')==audit['inputs']
    item = read(pair/'inputs.json')['frames'][t]
    assert item['frame']==row['frame'] and item['ns']==row['ns']
    src = Path(item['fish']).parent
    target = src/f'{t:03}_gt.npy'
    semantic = src/f'{t:03}_seg.npz'
    assert sha(target)==read(pair/'review.json')[t]['gt']
    assert sha(semantic)==read(pair/'supervision.json')[t]['raw']
    with np.load(semantic) as seg:
        sem = seg['semantic']
    paths = [inputs/(key+'_m.png'), fixed/(key+'_direct.png'), fixed/(key+'_guard.png')]
    assert [sha(p) for p in paths[1:]] == [approved['direct'],approved['guard']]
    img = [np.load(target)]+[np.asarray(Image.open(f)) for f in paths]
    assert all(a.shape==(720,1280,3) and a.dtype==np.uint8 for a in img)
    alpha = np.asarray(Image.open(inputs/(key+'_alpha.png')))
    calc = img[1].astype('f8')+(img[2].astype('f8')-img[1])*alpha[...,None]/255
    assert np.array_equal(calc.round().astype('u1'),img[3])
    return img,sem,alpha,paths,dict(gt=sha(target),semantic=sha(semantic))


def start(out, fixed):
    cfg=read(fixed/'config.json')
    done=read(fixed/'sealed.json')
    assert sha(fixed/'config.json')==done['config']
    inputs=Path(cfg['input'])
    assert sha(inputs/'sealed.json')==cfg['input_seal']
    sealed=read(inputs/'sealed.json')
    assert all(sha(inputs/p)==v for p,v in sealed['files'].items())
    groups,metrics=[],[]
    for j,(row,res) in enumerate(zip(sealed['frames'],done['frames'],strict=True)):
        images,sem,alpha,paths,hashes = load_images(inputs,fixed,row,res)
        key = row['key']
        gt_path = out/(key+'_reference.png')
        Image.fromarray(images[0]).save(gt_path)
        mask_path = inputs/(key+'_alpha.png')
        frames = [Image.fromarray(a) for a in images]
        grid(frames,LABELS,2).save(out/f'{j+1:02}_{key}.png')
        groups.append(dict(**row,paths=[gt_path,*paths,mask_path]))
        metrics.append(dict(key=key,reference=hashes,counts=measures(images,sem,alpha)))
    detail_sheet(out,groups)
    gallery(out,groups)
    result = dict(code=sha(__file__), seal=sha(fixed/'sealed.json'), crops=CROPS,
          order=LABELS[1:], size=[W,H], frames=metrics,
          aggregate=aggregate([g['counts'] for g in metrics]), consecutive=motion(groups),
          artifacts={p.name:sha(p) for p in out.iterdir() if p.suffix in ('.png','.html')})
    save(out/'result.json',result)
    print('Reviewed',len(groups),'frames',flush=True)


def gallery(out,groups):
    def uri(p):
        return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
    data = [dict(name=TITLES[i],key=g['key'],pct=round(100*g['editable']/(W*H),1),
                 views=[uri(p) for p in g['paths']]) for i,g in enumerate(groups)]
    html = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RealityView · Difix 五帧对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0e1419;color:#dce6eb;font-family:system-ui,sans-serif;font-size:15px}
main{max-width:1460px;margin:auto;padding:20px 22px}
header,nav,.bar{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
header{justify-content:space-between}h1{font-size:23px;margin:0;letter-spacing:-.4px;font-weight:600}
small,p{color:#a8bac6;font-size:14px;line-height:1.7}p{margin:8px 0}
nav{margin:12px 0}button,select{color:#dce6eb;border:1px solid #3b4953;background:#18242d;border-radius:7px;
padding:8px 12px;font:inherit;cursor:pointer}button:hover{background:#304855}
.active{background:#94e2ce!important;color:#071917;border-color:transparent}
.bar{justify-content:space-between;margin:14px 0 8px}#info{font:14px monospace;color:#94e2ce}
#board{position:relative;aspect-ratio:16/9;overflow:hidden;touch-action:none;cursor:ew-resize;user-select:none}
img{width:100%;display:block;pointer-events:none}#a,#b{position:absolute;inset:0}
#divider{position:absolute;top:0;bottom:0;border-left:2px solid white;box-shadow:1px 0 4px #111a}
#divider:after{content:'↔';position:absolute;top:48%;background:#fff;color:#142632;padding:6px;border-radius:50%;transform:translateX(-52%)}
#scroll{overflow:auto;max-height:80vh}.actual #board{width:1280px}.actual{padding-bottom:7px}
#strip{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin-top:20px}
figure{margin:0}figcaption{padding:6px 0;font-weight:500;color:#94e2ce}
a{color:#98dac9}#slide{width:100%;accent-color:#94e2ce}#mask{margin:4px 0 12px}
@media(max-width:680px){main{padding:12px}button,select{font-size:13px;padding:6px}#strip{grid-template-columns:1fr}h1{font-size:18px}}
</style>
<main>
<header><h1>RealityView &nbsp; / &nbsp; Difix 五帧对照</h1><small>Town05　·　1280 × 720　·　冻结权重</small></header>
<nav id="tabs"></nav>
<div class="bar"><div>左　<select id="left"></select></div><span id="info"></span><div>右　<select id="right"></select></div></div>
<div id="scroll"><div id="board"><img id="b" alt="右侧图"><img id="a" alt="左侧图"><div id="divider"></div></div></div>
<input id="slide" type="range" aria-label="左右对比位置" min="0" max="1000" value="500">
<nav><button id="zoom">原尺寸</button><button id="first">只看左图</button><button id="mid">左右对照</button>
<button id="last">只看右图</button><button id="toggle">查看可修改范围</button></nav>
<p id="summary"></p><img id="mask" alt="白色允许修改，灰色过渡，黑色保留 M" hidden style="display:none">
<p>拖动分隔线看同一位置。数字键 1–5 切换样本。第 4 和 5 帧相隔 0.1 秒。点击下方四图可分别保存无损原图。</p>
<section id="strip"></section>
<p>CARLA 原图仅供事后核验。Difix 仅接收 M 的 RGB 和固定提示词。保护版在修复后按白模合成，保留 M 本身已有的错误。静帧不能验收视频稳定性。</p>
</main>
<script>
const $=id=>document.getElementById(id), data=__DATA__, labels=__LABELS__;
let index=0,drag=false;
for(let el of [$('left'),$('right')]){labels.forEach((l,i)=>el.add(new Option(l,i)));el.onchange=pair}
$('left').value=1;$('right').value=2;
function pair(){let v=data[index].views;$('a').src=v[+$('left').value];$('b').src=v[+$('right').value]}
function cut(k){k=Math.min(1000,Math.max(0,k));$('slide').value=k;$('a').style.clipPath='inset(0 '+(100-k/10)+'% 0 0)';$('divider').style.left=k/10+'%'}
function select(i){
 index=i;let d=data[i];pair();$('info').textContent=d.key;
 Array.from($('tabs').children).forEach((b,j)=>b.classList.toggle('active',j===i));
 $('summary').textContent='保护版可修改全图的 '+d.pct+'%。白色允许修改，灰色过渡，黑色保留 M。';
 $('mask').src=d.views[4];$('strip').replaceChildren();
 labels.forEach((l,n)=>{let f=document.createElement('figure'),a=document.createElement('a'),
 p=document.createElement('figcaption'),im=document.createElement('img');im.src=d.views[n];im.alt=l;
 p.textContent=l;a.href=d.views[n];a.download=d.key+'_'+n+'.png';a.append(im);f.append(p,a);$('strip').append(f)})
}
data.forEach((v,i)=>{let el=document.createElement('button');el.textContent=(i+1)+'　'+v.name;el.onclick=()=>select(i);$('tabs').append(el)});
function move(e){let b=$('board').getBoundingClientRect();cut(Math.round(1000*(e.clientX-b.left)/b.width))}
$('board').onpointerdown=e=>{drag=true;$('board').setPointerCapture(e.pointerId);move(e)};
$('board').onpointermove=e=>{if(drag)move(e)};
$('board').onlostpointercapture=()=>drag=false;
$('slide').oninput=e=>cut(+e.target.value);
$('first').onclick=()=>cut(1000);$('mid').onclick=()=>cut(500);$('last').onclick=()=>cut(0);
$('zoom').onclick=()=>{$('zoom').textContent=$('scroll').classList.toggle('actual')?'适应宽度':'原尺寸'};
$('toggle').onclick=()=>{let m=$('mask');m.hidden=!m.hidden;m.style.display=m.hidden?'none':'block';$('toggle').textContent=m.hidden?'查看可修改范围':'隐藏可修改范围'};
document.onkeydown=e=>{if(/^[1-5]$/.test(e.key))select(Number(e.key)-1)};
select(0);cut(500)
</script></html>"""
    (out/'index.html').write_text(html.replace('__LABELS__',json.dumps(LABELS,ensure_ascii=False))
                                  .replace('__DATA__',json.dumps(data,ensure_ascii=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('fixed', type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    start(args.out,args.fixed)
