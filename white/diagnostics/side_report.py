"""Check all supplemental M exports and plot training/selection without loading a model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess

import numpy as np

from collect24 import digest, read, write


def video(path):
    result = subprocess.check_output(['ffprobe','-v','error','-threads','1','-count_frames',
        '-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames',
        '-of','csv=p=0',str(path)],stderr=subprocess.STDOUT)
    if result.strip()!=b'2560,720,10/1,100':
        raise ValueError((path,result))
    return str(path),digest(path)


def curves(stage,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    chosen = read(stage/'selected.json')
    with (stage/'curve.csv').open() as stream:
        steps = list(csv.DictReader(stream))
    assert [int(s['step']) for s in steps]==list(range(100001,115001))
    history = [chosen['baseline'],*chosen['history']]
    assert chosen['best_epoch'] in range(11,16)
    loss = np.array([float(s['total']) for s in steps])
    assert np.isfinite(loss).all()
    fig,panels = plt.subplots(1,3,figsize=(13,3.5),layout='constrained')
    panels[0].plot(np.arange(100100,115001,100),loss.reshape(-1,100).mean(1),lw=1,c='#21599a')
    panels[0].set_xlabel('Cumulative AdamW updates')
    panels[0].set_title('Training loss · 100-update mean')
    for ax,key,label in zip(panels[1:],['side','validation'],['Parked cars · side views','Town05 · full RGB']):
        v = [r[key]['mae']+r[key]['gradient'] for r in history]
        ax.plot(range(6),v,'o-',color='#305b9d',markersize=4)
        k = chosen['best_epoch']-10
        ax.scatter([k],[v[k]],s=65,color='#c65924',zorder=4,label='Selected')
        ax.set_title(label+' + gradient MAE')
        ax.set_xticks(range(6),['Base','1','2','3','4','5'])
        ax.set_xlabel('Supplemental round')
    for ax in panels:
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    panels[2].legend(frameon=False)
    fig.savefig(out/'curve.png',dpi=155)
    plt.close(fig)
    return float(np.mean(loss[:500])),float(np.mean(loss[-500:]))


def report(stage,out):
    base = Path('runs/m24train01')
    result = read(stage/'result.json')
    cfg = read(stage/'config.json')
    assert result['config']==digest(stage/'config.json')
    assert cfg['checkpoint']==digest(base/'best10.pt')
    metrics = {k:read(base/'result.json')['best'] if k=='base' else result[k] for k in ['base','best','final']}
    groups = dict(old=[],supplement=[],development=[],validation=[])
    for c in cfg['clips']:
        key = c['split']
        if key=='train':
            key = 'old' if c['name'] in metrics['base'] else 'supplement'
        groups[key].append(c['name'])
    assert [len(group) for group in groups.values()]==[400,40,2,10]
    scores = {}
    for k,rows in metrics.items():
        scores[k] = {}
        for group,names in groups.items():
            if k=='base' and group in ['supplement','development']:
                continue
            scores[k][group] = {field:float(np.mean([rows[s][field] for s in names])) for field in rows[names[0]]}
    first,last = curves(stage,out)
    paths = [stage/k/(c['name']+'.mp4') for c in cfg['clips'] for k in ['best','final']]
    with ThreadPoolExecutor(max_workers=6) as pool:
        checked = dict(pool.map(video,paths))
    assert len(checked)==904
    with (stage/'resources.csv').open() as stream:
        usage = list(csv.DictReader(stream))
    write(out/'report.json',dict(source=digest(Path(__file__)),result=digest(stage/'result.json'),
          curve=digest(out/'curve.png'),first=first,last=last,groups=scores,videos=checked,
          gpu_mib=max(int(s['gpu_used_mib']) for s in usage),
          ram_available_kib=min(int(s['system_available_kib']) for s in usage)))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    report(args.stage,args.out)
