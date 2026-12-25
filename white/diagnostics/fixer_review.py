"""Evaluate frozen RGB outputs against audited CARLA targets, only after sealing."""
import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from difix_review import (CROPS, TITLES, aggregate, font, grid, load_images,
                          measures, motion, read, save, sha)

ORIGINAL = Path('runs/difix_restore01')
NAMES = ['CARLA 参考', 'M 原始输出', 'Difix', 'Fixer']
CHOICES = NAMES + ['Difix · 1024', 'Fixer · 1024', '上次 Difix · FP32',
                   'Difix · 保护', 'Fixer · 保护']


def check(result, model, seal):
    config = read(result/'config.json')
    data = read(result/'sealed.json')
    assert sha(result/'config.json') == data['config']
    assert config['seal'] == seal and config['name'] == model
    assert config['source'] == sha(Path(__file__).with_name('fixer_trial.py'))
    assert config['dtype'] == 'torch.bfloat16' and config['batch'] == 1
    if model == 'fixer':
        assert config['details']['source'] == sha(Path(__file__).with_name('fixer_backend.py'))
    records, files = {}, {}
    for run in data['results']:
        w, h = run['size']
        assert (w, h) in [(1024, 576), (1280, 720)] and len(run['frames']) == 5
        times = [x['seconds'] for x in run['frames']]
        records[str(w)] = dict(run, mean_ms=1000*float(np.mean(times)),
                               median_ms=1000*float(np.median(times)), fps=1/float(np.mean(times)))
        for row in run['frames']:
            file = result/row['name']
            assert sha(file) == row['digest']
            files[w, row['key']] = file
    with (result/'resources.csv').open() as f:
        board = max(int(x['gpu_used_mib']) for x in csv.DictReader(f))
    return files, config, dict(folder=str(result), seal=sha(result/'sealed.json'), board_mib=board,
                               config=config, measurements=records)


def sheet(out, groups, indices, labels, crops, w=328, h=244):
    page = Image.new('RGB', (4*(w+6)+6, 54+len(groups)*(h+38)+6), '#101c25')
    pen = ImageDraw.Draw(page)
    for j, label in enumerate(labels):
        pen.text((18+j*(w+6), 8), label, font=font(22),
                 fill='#7ee6cf' if j > 1 else '#eef4f9')
    for i, (g, (x, y)) in enumerate(zip(groups, crops, strict=True)):
        b = 54+i*(h+38)
        pen.rectangle((6, b, page.width-6, b+34), fill='#203645')
        pen.text((14, b+1), f"{g['title']}      {g['key']}", font=font(18), fill='#d8e6ef')
        pen.text((page.width-172, b+1), '原图局部  1∶1', font=font(17), fill='#b3cbd4')
        for j, index in enumerate(indices):
            with Image.open(g['paths'][index]) as im:
                page.paste(im.crop((x, y, x+w, y+h)), (6+j*(w+6), b+38))
    page.save(out)


def gallery(out, groups):
    # The entire comparison is local and self-contained, including the lossless images.
    data = []
    for g in groups:
        urls = ['data:image/png;base64,'+base64.b64encode(f.read_bytes()).decode('ascii')
                for f in g['paths']]
        data.append(dict(key=g['key'], title=g['title'], urls=urls))
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RealityView · Fixer 与 Difix</title>
<style>
*{box-sizing:border-box}body{background:#101a22;color:#e6edf2;font:16px/1.55 system-ui,sans-serif;
margin:18px auto;padding:0 12px;max-width:1320px}h1{font-size:24px;margin:8px 0}p{color:#a7c2d1;margin:8px 0}
nav,.toolbar{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin:12px 0}
button,select,a{font:inherit;color:inherit;background:#203646;border:1px solid #355469;border-radius:7px;
padding:5px 12px;cursor:pointer;text-decoration:none}button.active{background:#86e2cb;color:#0e2128}
#view{aspect-ratio:16/9;position:relative;overflow:hidden;touch-action:none;cursor:ew-resize}
img{position:absolute;width:100%;height:100%;user-select:none;-webkit-user-drag:none}
#bar{position:absolute;height:100%;width:2px;background:#85e8cf;pointer-events:none}
input{width:100%;accent-color:#85e8cf;margin:12px 0}small{color:#95aebd}
</style><h1>RealityView　/　Difix 与 Fixer</h1>
<p>同一批 M 输出 · 单帧修复 · 无微调　｜　默认原生 1280 × 720、BF16。1024 版本经双线性缩放回原尺寸。</p>
<nav></nav><div class="toolbar">左<select id="l"></select><button id="swap">互换</button>右<select id="r"></select>
<button id="baseline">对照 M</button><button id="truth">对照参考</button><button id="pair">两组修复</button>
<a id="dl">左图 PNG</a><a id="dr">右图 PNG</a></div>
<div id="view"><img id="right" alt="右图"><img id="left" alt="左图"><div id="bar"></div></div>
<input type="range" min="0" max="1000" value="500" aria-label="比较分界">
<p id="info"></p><small>拖动画面或滑杆比较。按左右方向键切换帧，末两帧相隔 0.1 秒。
保护版仅在推理后复用既有白模遮罩。CARLA 仅用于核验。Built on NVIDIA Cosmos</small>
<script>
const frames=__DATA__,labels=__LABELS__,q=s=>document.querySelector(s);
const left=q('#l'),right=q('#r'),range=q('input'),view=q('#view');
let n=0;
function cut(){let pct=range.value/10;q('#bar').style.left=pct+'%';
q('#left').style.clipPath='inset(0 '+(100-pct)+'% 0 0)'}
function draw(){
 for(let [sel,img,a] of [[left,'#left','#dl'],[right,'#right','#dr']]){
 let f=frames[n];q(a).href=q(img).src=f.urls[sel.selectedIndex];
 q(a).download=f.key+'_'+labels[sel.selectedIndex]+'.png'}
 document.querySelectorAll('nav button').forEach((b,i)=>b.classList.toggle('active',i===n));
 q('#info').textContent=frames[n].key+'　·　左 '+left.value+'　/　右 '+right.value;cut()}
for(let sel of [left,right]){labels.forEach(t=>sel.add(new Option(t,t)));sel.onchange=draw}
function pair(){left.selectedIndex=2;right.selectedIndex=3;draw()}
frames.forEach((f,i)=>{let b=document.createElement('button');b.textContent='0'+(i+1)+'  '+f.title;
 b.onclick=()=>{n=i;draw()};q('nav').append(b)});
q('#swap').onclick=()=>{let s=left.selectedIndex;left.selectedIndex=right.selectedIndex;right.selectedIndex=s;draw()};
q('#baseline').onclick=()=>{left.selectedIndex=1;draw()};q('#truth').onclick=()=>{left.selectedIndex=0;draw()};
q('#pair').onclick=pair;range.oninput=cut;
function move(e){let b=view.getBoundingClientRect();range.value=(e.clientX-b.left)/b.width*1000;cut()}
view.onpointerdown=e=>{view.setPointerCapture(e.pointerId);move(e)};
view.onpointermove=e=>{if(view.hasPointerCapture(e.pointerId))move(e)};
document.onkeydown=e=>{if(e.target.matches('input,select'))return;
if(['ArrowLeft','ArrowRight'].includes(e.key)){n=(n+(e.key=='ArrowLeft'?4:1))%5;draw()}};pair()
</script></html>"""
    (out/'index.html').write_text(html.replace('__LABELS__', json.dumps(CHOICES)).replace(
        '__DATA__', json.dumps(data)))


def run(out, difix, fixer):
    old = read(ORIGINAL/'sealed.json')
    assert sha(ORIGINAL/'config.json') == old['config']
    cfg = read(ORIGINAL/'config.json')
    inputs = Path(cfg['input'])
    assert sha(inputs/'sealed.json') == cfg['input_seal']
    state = read(inputs/'sealed.json')
    assert all(sha(inputs/p) == h for p, h in state['files'].items())
    dp, dc, dr = check(difix, 'difix', cfg['input_seal'])
    fp, fc, fr = check(fixer, 'fixer', cfg['input_seal'])
    for k in ['versions', 'gpu', 'dtype', 'seed', 'batch', 'compile', 'source']:
        assert dc[k] == fc[k]
    groups, references = [], []
    tests = {'Difix1280': [], 'Fixer1280': [], 'Difix1024': [], 'Fixer1024': [], 'DifixFP32': []}
    for i, (row, approved) in enumerate(zip(state['frames'], old['frames'], strict=True)):
        images, sem, alpha, paths, hashes = load_images(inputs, ORIGINAL, row, approved)
        key = row['key']
        gt, m = images[:2]
        ref = Path('runs/difix_review01')/(key+'_reference.png')
        assert np.array_equal(np.asarray(Image.open(ref)), gt)
        references.append(dict(**row, **hashes, m=sha(paths[0]), alpha=sha(inputs/(key+'_alpha.png'))))
        direct = [dp[1280, key], fp[1280, key], dp[1024, key], fp[1024, key], paths[1]]
        guards = []
        for j, (label, path) in enumerate(zip(tests, direct, strict=True)):
            pred = np.asarray(Image.open(path))
            a = alpha.astype('i4')[..., None]
            guard = ((m.astype('i4')*(255-a)+pred.astype('i4')*a+127)//255).astype('u1')
            tests[label].append(measures([gt, m, pred, guard], sem, alpha))
            if j < 2:
                file = out/f'{key}_{label}_guard.png'
                Image.fromarray(guard).save(file)
                guards.append(file)
        g = dict(**row, title=TITLES[i], paths=[ref, paths[0], *direct, *guards])
        groups.append(g)
        grid([Image.open(p) for p in g['paths'][:4]], NAMES, 2).save(out/f'{i+1:02}_{key}.png')
    sheet(out/'details.png', groups, range(4), NAMES, CROPS)
    sheet(out/'original.png', groups, [0, 1, 6, 3], [*NAMES[:2], CHOICES[6], NAMES[3]], CROPS)
    sheet(out/'sizes.png', groups, [4, 5, 2, 3], ['Difix 1024', 'Fixer 1024', 'Difix 1280', 'Fixer 1280'], CROPS)
    sheet(out/'signal.png', groups[-2:], range(4), NAMES, [(714, 128)]*2, 300, 316)
    gallery(out, groups)
    metrics = {}
    for j, (label, records) in enumerate(tests.items()):
        # Use identical valid pixels and the old diagnostic. Third series is
        # direct Fixer1280 for all rows as a cross-check.
        series = [dict(g, paths=[*g['paths'][:2], g['paths'][2+j], g['paths'][3]]) for g in groups]
        motion_stats = motion(series)
        metrics[label] = dict(aggregate=aggregate(records), per_frame=records,
                              motion_n=motion_stats['n'], motion=motion_stats['abs_change_in_error'][:2])
    files = {f.name: sha(f) for f in out.iterdir() if f.suffix in ('.png', '.html')}
    result = dict(source=sha(__file__), common=sha(Path(__file__).with_name('difix_review.py')),
                  reference=references, performance=dict(difix=dr, fixer=fr), crops=CROPS,
                  order=['M', 'direct', 'guard'], motion_order=['M', 'direct'],
                  metrics=metrics, artifacts=files)
    save(out/'result.json', result)
    for v in metrics.values():
        del v['per_frame']
    save(out/'summary.json', result)
    print('Reviewed', len(groups), 'sealed frames', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('out', 'difix', 'fixer'):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
