"""Summarize only the synthetic study. Do not collect other jobs or system paths."""
import csv
import subprocess
from pathlib import Path
from common import BASE,ROOT,meta,digest,save,version,np,cv


def timing(folder):
    rec = meta(folder/'execution.json')
    with open(folder/'resources.csv') as stream:
        samples = list(csv.DictReader(stream))
    memory = [int(s['gpu_used_mib']) for s in samples if s['gpu_used_mib'].strip()]
    return dict(name=folder.name,exit_code=rec['exit_code'],stop=rec.get('stop_reason'),
                seconds=round(rec['elapsed_s'],3),gpu_mib=max(memory) if memory else None,
                run_log=digest(folder/'execution.json'),samples=digest(folder/'resources.csv'))


def receipt():
    logs = [timing(f) for f in sorted((BASE/'logs').iterdir()) if f.is_dir()]
    validation = meta(BASE/'validation.json')
    cases = {}
    for p in sorted((BASE/'review').glob('*/audit.json')):
        r = meta(p)
        if 'stats' in r:
            cases[p.parent.name] = dict(sha=digest(p),counts={k:v for k,v in r['stats'].items()
                                        if k.split('/')[1] in ('scene','sedan_near','truck_near')})
        else:
            cases[p.parent.name] = dict(sha=digest(p),counts={k:v for k,v in r['totals'].items() if k!='t'},
                                        tracks=r['near'])
    initial = meta(BASE/'initial.json')
    depth = meta(BASE/'depth/frozen.json')
    gm = meta(BASE/'product/motion/frozen.json')
    common = ROOT/'work/scripts'
    out = dict(base=initial['base'], code=version(), numpy=np.__version__,opencv=cv.__version__,
               control={f:digest(common/f) for f in ('bounded_run.py','paired_common.py','paired_depth.py',
                        'vision_odometry.py','paired_assess.py','paired_environment.py','motion_gmos.py')},
               limits=initial['config'],source_pack=digest(BASE/'initial.json'),inputs=initial['inputs'],
               static_camera=digest(ROOT/'runs/vision01/runs/camera/streams.json'),
               trial='Town02 / 101 samples / 10 Hz / 832x480 / mid / seed 0',
               depth={k:depth[k] for k in ('seed','pi3x','weights','torch','peak','reserved','elapsed','units')},
               pi3x_model_code=digest(ROOT/'upstream/pi3x_control/pi3/models/pi3x.py'),
               motion={k:gm[k] for k in ('gmos','source','weights','lookahead','dynamic_history')},
               runs=logs,gpu_measurement='nvidia-smi whole device including desktop every ~2 seconds',
               allocated_bytes=int(subprocess.check_output(['du','-sB1',str(BASE)]).split()[0]),
               delivery=digest(BASE/'validation.json'),videos=len(validation['sha']),
               opportunity=validation['opportunity'],seams=meta(BASE/'seams.json'),
               audit=cases,trajectory=meta(BASE/'review/trajectory.json')['summary'],
               range_error=meta(BASE/'review/depth.json'))
    save(BASE/'receipt.json',out)
    print(len(logs),len(cases),out['videos'],out['allocated_bytes'])


if __name__=='__main__':
    receipt()
