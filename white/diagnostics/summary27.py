"""Recheck the paired CARLA videos and export aggregate simulator evidence only."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np

from collect24 import digest,read,write
from diagnostics.detail27 import summarize
from diagnostics.report27 import verify


def check_clip(path):
    row=read(path)
    video=path.with_suffix('.mp4')
    raw=path.with_suffix('.npy')
    assert digest(video)==row['sha'] and digest(raw)==row['middle']
    width=1280*len(row['order'])
    data=subprocess.check_output(['ffprobe','-v','error','-threads','1','-count_frames',
        '-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames',
        '-of','csv=p=0',str(video)])
    assert data.strip()==f'{width},720,10/1,100'.encode()
    frames=np.load(raw,mmap_mode='r')
    assert frames.dtype==np.uint8 and frames.shape==(4,720,width,3)
    return path.stem,row


def combined_near(catalog,details,valid):
    """Repeat the post-selection split with old V3 observations included."""
    path=Path('runs/s26geo05/observations.npy')
    meta=read(path.with_suffix('.json'))
    assert digest(path)==meta['data']
    config=Path('runs/m25train01/config.json')
    assert digest(config)==meta['config'] and read(config)['clips']==catalog[:452]
    records=read(Path('runs/s24r1/coverage.json'))['records']
    rigs={}
    groups=defaultdict(set)
    counts=Counter()
    for j,_,k,x,y,yaw,gt,drawn,common in np.load(path):
        if k==1 or np.hypot(x,y)>=8 or common<=500 or common*3<gt+drawn:
            continue
        spec=catalog[int(j)]
        assert spec['split']=='train'
        if j not in rigs:
            rigs[j]=read(Path(spec['src']).parent/'rig.json')
        rig=rigs[j]
        name=spec['name']
        cohort=records.get(name,{})
        model=rig['fleet'][int(k)-1]['model'] if 'fleet' in rig else cohort['model']
        assert model
        key=(0 if y>2 else 2 if y< -2 else 1,0,int(np.floor(yaw/45+.5))%8,model)
        counts[key]+=1
        groups[key].add(cohort.get('route',name))
    assert sum(counts.values())==meta['summary']['near']['aligned']
    added={tuple(v[:4]):v[4:] for v in details['train'] if v[1]==0}
    table={k:[counts[k],len(groups[k]),*added.get(k,[0,0])] for k in sorted(set(added)|set(counts))}
    assert sum(v[0]+v[2] for v in table.values())==75731
    matched=[]
    for r in valid:
        f,g,n,h=table.get((*r['cell'],r['model']),[0]*4)
        matched.append(f+n>=100 and g+h>=5)
    splits={}
    for b in (True,False):
        items=[v for v,ok in zip(valid,matched,strict=True) if ok==b]
        splits['met' if b else 'below']={label:summarize([v for v in items if (v['cell'][0]==1)==center])
                                       for label,center in [('center',True),('side',False)]}
    return dict(source=meta['data'],columns=['position','band','yaw','model','old_frames','old_groups',
                'added_frames','added_groups'],exposure=[[*k,*v] for k,v in table.items()],blind=splits)


def aggregate(out,stage,tag):
    def folder(stem):
        return Path('runs')/('s27'+stem+tag)
    cfg,fit=verify(stage)
    catalog=read(Path(cfg['catalog']))
    report=read(folder('verify')/'report.json')
    assert report['result']==digest(stage/'result.json') and report['videos']==1984
    compare=folder('compare')
    groups=read(compare/'result.json')
    assert groups['catalog']==cfg['catalog_sha'] and groups['updates']==0
    assert groups['selected']==fit['best_sha'] and groups['baseline']==cfg['checkpoint']
    paths=[compare/(s['name']+'.json') for s in catalog if s['split'] in ('validation','development','blind')]
    with ThreadPoolExecutor(max_workers=3) as pool:
        clips=dict(pool.map(check_clip,paths))
    assert len(clips)==22
    details=read(folder('detail')/'detail.json')
    assert details['comparison']==digest(compare/'result.json')
    valid=[r for r in details['observations'] if r['valid'] and r['cell'][1]==0]
    assert summarize(valid)==details['summary']
    parts={}
    for match in (True,False):
        rows=[r for r in valid if (r['model_routes']>=5 and r['model_frames']>=100)==match]
        if match:
            assert summarize(rows)==details['same_model']
        for pos in ('center','side'):
            items=[r for r in rows if (r['cell'][0]==1)==(pos=='center')]
            label=('met' if match else 'below')+'_'+pos
            parts[label]=dict(summary=summarize(items),cells=sorted(set(tuple(r['cell']) for r in items)))
    phases=[stage]+[folder(s) for s in ('support','verify','compare','detail')]
    times={}
    for root in phases:
        rec=read(root/'execution.json')
        assert rec['exit_code']==0 and rec['stop_reason'] is None
        times[root.name]=rec['elapsed_s']
    metrics=[]
    for entry in [fit['baseline'],*fit['history']]:
        metrics.append(dict(epoch=entry.get('epoch',15),validation=entry['validation'],guard=entry['guard'],
                            dev=entry['dev']['groups'],score=entry['score']))
    support=read(folder('support')/'support.json')
    assert support['seal']==cfg['sealed'] and len(support['frames'])==960
    write(out/'results.json',dict(source=digest(Path(__file__)),config=fit['config'],order=cfg['order'],
          stage={k:fit[k] for k in ['updates','best_sha','best_epoch','final_sha','train_s',
                                    'peak_allocated','peak_reserved']},
          audit=report,selection=metrics,elapsed_s=times,comparison=groups,interior=details['summary'],
          stratified=parts,combined=combined_near(catalog,details,valid),by_clip=details['clips'],
          inputs=support['summary'],input_audit=support['source'],
          paired={name:dict(split=c['split'],sha=c['sha'],order=c['order'],
                            rgb={m:{k:round(v['mae'],5) if v else None for k,v in data.items()}
                                 for m,data in c['metrics'].items()}) for name,c in clips.items()}))


if __name__=='__main__':
    aggregate(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
