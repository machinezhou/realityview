"""Local static review index and lightweight evidence. Reads completed audits only."""
from pathlib import Path
import csv
import hashlib
import json
import re
import subprocess
import sys
from html import escape

ROOT=Path(__file__).resolve().parents[3]
NAME=sys.argv[1]
assert re.fullmatch('phase4_1[a-zA-Z0-9_]*',NAME) and sys.flags.optimize==0
RUN=ROOT/'runs'/NAME
REPORT=ROOT/'reports/phase4'/('evidence' if NAME=='phase4_1' else NAME)
assert RUN.resolve().parent==ROOT/'runs' and REPORT.resolve().parent==ROOT/'reports/phase4'
assert not REPORT.exists() and not (RUN/'index.html').exists()
FILES={}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def json_read(path):
    return json.loads(path.read_text())


def data(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def record(path,content):
    with path.open('x') as f:
        f.write(content)
    FILES[str(path.relative_to(ROOT))]=digest(path)


def audit_route(route):
    folder=RUN/route
    out=REPORT/route
    out.mkdir()
    tasks=['audit/inputs','audit/frozen','measure1/results','review/media','verify/checks']
    files={f:digest(folder/(f+'.json')) for f in tasks}
    inputs,frozen,result,media,checks=[json_read(folder/(f+'.json')) for f in tasks]
    assert frozen['inputs']==files[tasks[0]] and result['audit']==files[tasks[1]]
    assert media['inputs']==files[tasks[2]] and checks['media']==files[tasks[3]] and checks['status']=='PASS'
    for base,table in [('measure1',result['files']),('review',media['assets']),('verify',checks['files'])]:
        for file,sha in table.items():
            assert sha==digest(folder/base/file)
    for module in [inputs,result,media,checks]:
        for key,sha in module['code'].items():
            # The original audit ran before separate attempt directories were introduced.
            # Pin both launchers. The audit worker and all its imported sources must match.
            if module is inputs and key=='work/scripts/phase4/run.sh' and NAME=='phase4_1':
                assert sha=='5de199a1c595d7fe016a4b3b75fe3667a3aa90d92349197699e06946af261738'
                continue
            assert digest(ROOT/key)==sha,key
    for file in ('source','plane','links','target','frames'):
        path=folder/('verify' if file=='frames' else 'measure1')/(file+'.csv')
        record(out/path.name,path.read_text())
    record(out/'cases.json',json.dumps(json_read(folder/'review/cases.json'),ensure_ascii=False,indent=2)+'\n')
    metrics={row['group']:row for row in data(out/'source.csv') if row['scope']=='common_P'}
    all_rays=next(row for row in data(out/'source.csv') if row['scope']=='native_P' and row['group']=='all/valid')
    follow={}
    for row in data(out/'target.csv'):
        key=row['group']
        if key not in ('traffic','environment'):
            continue
        n,a,b=[int(row[f]) for f in ['n','A_ok','B_ok']]
        follow[key]=dict(n=n,A=a,B=b,half_gap_min=(a+b+1)//2,half_gap_fraction=(a+b)/(2*n))
    source=metrics['all/valid']
    proposals=dict(max_common_over20=int(source['over20'])*2//5,
        max_moving_absrel=float(metrics['motion/moving']['absrel'])*.6,
        min_native_covered=int(all_rays['n']),common_required=int(source['n']))
    log={}
    for path in sorted((RUN/'logs').glob('*_'+route)):
        v=json_read(path/'execution.json')
        samples=data(path/'resources.csv')
        log[path.name]=dict(elapsed_s=v['elapsed_s'],exit_code=v['exit_code'],reason=v['stop_reason'],
            disk_bytes=v['last_project_disk_bytes'],peak_whole_gpu_MiB=max([int(r['gpu_used_mib']) for r in samples] or [None]),
            receipt=digest(path/'execution.json'),stdout=digest(path/'stdout.log'),samples=digest(path/'resources.csv'))
    assert all(log[j+'_'+route]['exit_code']==0 for j in ['audit','measure1','review','verify'])
    return dict(manifests=files,audit_launcher=inputs['code']['work/scripts/phase4/run.sh'],
        inputs=len(inputs['files']),model=inputs['model'],wrapper=inputs['wrapper'],seed=inputs['seed'],
        source_actors=inputs['actor_ids'],min_speed_mps=list(map(min,zip(*inputs['speed']))),time_origin=inputs['start'],
        stream=inputs['scene'],numpy=inputs['numpy'],opencv=inputs['opencv'],intersection=frozen['intersection'],
        count=frozen['count'],follow=frozen['follow'],follow_counts_and_suggested_midpoints=follow,
        suggested_source_checks=proposals,identity=checks['identity'],actor_map=checks['actor_map'],
        actor_protocol=checks['protocol'],silver_left=checks['silver_left'],boundary=checks['boundary'],
        assets=media['assets'],log=log),json_read(out/'cases.json')['cases']


def section(route,title,jumps,cases):
    prefix=route+'/review/'
    tiles=[]
    labels=dict(gain='仅 B 一致',both='两组一致',loss='仅 A 一致')
    for i,c in enumerate(cases):
        typ=c['kind']
        src=c['A_owner' if typ=='loss' else 'B_owner']
        labels_cn={'front':'前','rear':'后','left':'左','right':'右'}
        flag='同号' if src['instance']==c['instance'] else '异号'
        note=f"来源与目标实例{flag}" if route=='turn' else "两次回放的实例号须映射"
        alt=f"{c['title']} {labels[typ]}，来源为{labels_cn[src['lens']]}镜头 ({src['x']}, {src['y']})"
        tiles.append(f"""<details><summary><b>{i:02d}　{escape(c['title'])}</b>
          <span class="{typ}">{labels[typ]}</span>　{c['t']/10:.1f} s　({c['u']}, {c['v']})</summary>
          <a href="{prefix+c['sheet']}"><img loading="lazy" src="{prefix+c['sheet']}" alt="{escape(alt)}"></a>
          <p>{note}　·　<button data-frame="{c['t']}">看目标时刻</button>
          <button data-source="{src['t']}">看来源时刻 {src['t']/10:.1f} s</button></p></details>""")
    buttons=''.join(f'<button data-frame="{t}">{name}　{t/10:.1f} s</button>' for t,name in jumps)
    links='　'.join(f'<a href="{route}/measure1/{k}.csv">{l}</a>' for k,l in
                   [('source','源统计'),('target','目标计数'),('links','来源关联'),('plane','近地约束')])
    return f"""<section id="{route}"><h2>{title}</h2>
    <div class="nav">{buttons}<button data-step="-1">上一帧</button><button data-step="1">下一帧</button></div>
    <video src="{prefix}comparison.mp4" controls muted playsinline preload="metadata"></video>
    <p>左上 A 纯视觉　·　右上 B 固定视觉位姿，仅换模拟器源距离　·　左下 目标原片　·　右下 判据对照</p>
    <p><span class="both">青绿　两组一致</span>　<span class="gain">橙　仅 B 一致</span>　
    <span class="loss">黄　仅 A 一致</span>　<span style="color:#c6a4fe">紫　均缺失</span>　灰　其余未通过　·　底色　不计分</p>
    <details class="source"><summary>四路鱼眼与误差图　·　打开后可独立播放</summary>
    <video src="{prefix}sources.mp4" controls muted playsinline preload="metadata"></video>
    <p>上排原色，下排误差。灰为缺失，深青 ≤5%，青 5–10%，金 10–20%，橙 20–50%，红 &gt;50%。</p></details>
    <details><summary>101 帧累计误差图　·　点击可放大</summary><a href="{prefix}atlas.png">
    <img loading="lazy" src="{prefix}atlas.png" alt="{title} 四镜头缺失和相对误差分布"></a></details>
    <h3>局部回查　·　{len(tiles)} 个样本</h3>
    <p>白圈标示取样位置。仅 A 一致时取 A 来源，其他取 B 来源。来源可能早于目标时刻。点击图片查看原尺寸。</p>
    {''.join(tiles)}
    <p>{links}　<a href="{prefix}cases.json">样本与连续窗口</a>　<a href="{route}/verify/frames.csv">逐帧统计</a>　<a href="#top">回页首 ↑</a></p></section>"""


def main():
    REPORT.mkdir(parents=True)
    sections=[]
    routes={}
    for route,title,jumps in [('straight','Town02　直行',[(41,'树干、货车与人行道'),(65,'红车')]),
                              ('turn','Town01　右转',[(48,'银车与栏杆'),(80,'草岸与水面')])]:
        routes[route],cases=audit_route(route)
        sections.append(section(route,title,jumps,cases))
    page=Path(__file__).with_name('review.html').read_text().replace('<!-- sections -->',''.join(sections))
    for link in re.findall(r'(?:src|href)="([^"]+)"',page):
        assert (('id="'+link[1:]+'"') in page) if link.startswith('#') else (RUN/link).is_file()
    record(RUN/'index.html',page)
    code={p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*')) if p.is_file()}
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    result=dict(base=commit,entry=NAME,code=code,config=digest(ROOT/'work/configs/resource_limits.json'),
        routes=routes,files=FILES)
    record(REPORT/'baseline.json',json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('PASS',RUN/'index.html',REPORT,len(FILES))


if __name__=='__main__':
    main()
