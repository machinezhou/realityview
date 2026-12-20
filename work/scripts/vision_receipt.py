"""Verify the isolated camera-only replay and retain light, public run evidence."""
import csv
import subprocess

import numpy as np

from paired_common import ROOT, N, digest, meta, save, verify_video
from vision_compare import JOB, ARM, VIS, REF, generation


def report():
    replay=meta(JOB/'comparison.json')
    assert verify_video(JOB/'comparison.mp4')==replay['comparison']
    for i,base in enumerate((REF,VIS)):
        file,metrics=generation(base)
        assert digest(file)==replay['sha256'][i]
    input_data=meta(VIS/'inputs.json')
    assert digest(VIS/'poses.npz')==input_data['calibration']
    assert digest(JOB/'runs/camera/rig.npz')==input_data['rig']
    depth=meta(VIS/'pi2x3/info.json')
    assert depth['input_manifest']==digest(VIS/'inputs.json')
    records=meta(VIS/ARM/'log.json')
    assert records['inputs']==depth['input_manifest']
    assert len(input_data['frames'])==len(depth['frames'])==len(records['frames'])==N
    for t in range(N):
        assert digest(VIS/f'lenses/{t:03d}.npy')==input_data['frames'][t]
        assert digest(VIS/f'pi2x3/{t:03d}.npz')==depth['frames'][t]
        assert digest(VIS/ARM/f'frames_pc/{t:04d}.png')==records['frames'][t]['rgb']
    tracks=meta(VIS/'odometry.json')['steps']
    support=np.array([r['support'] for r in tracks])
    assert support.shape==(N-1,4) and ((support>0).sum(1)>=2).all()
    jobs={}
    for name in ('pack','track','track2','mask_check','pi3x','projection','volume','temporal','generation','media','comparison','compare2'):
        folder=ROOT/'runs'/('vo_'+name)
        ex=meta(folder/'execution.json')
        assert ex['exit_code']==int(name in ('track','comparison'))
        with (folder/'resources.csv').open() as f:
            peak=max(int(r['gpu_used_mib']) for r in csv.DictReader(f) if r['gpu_used_mib'])
        jobs[name]=dict(wall_s=round(ex['elapsed_s'],3),gpu_mib=peak,exit_code=ex['exit_code'],
                        command=ex['command'],manifest=digest(folder/'execution.json'),samples=digest(folder/'resources.csv'))
    files=['runs/camera/streams.json','runs/camera/rig.npz','runs/paired_masks_tangent/mask_manifest.json',
           'runs/visual/odometry.json','runs/visual/inputs.json','runs/visual/pi2x3/info.json',
           'runs/visual/volume_estimated/summary.json',f'runs/visual/{ARM}/log.json',
           f'runs/visual/gen_{ARM}/measurements.json',f'runs/visual/gen_{ARM}/video.json','comparison.json']
    scripts=[p for p in sorted((ROOT/'work/scripts').glob('vision_*')) if p.suffix in ('.py','.sh')]
    usage=int(subprocess.check_output(['du','-sB1',str(JOB)]).split()[0])
    data=dict(baseline='a2f4520',prior_manifest=digest(ROOT/'reports/phase1/paired_resources.json'),
              source=metrics['source'],weights=metrics['weights'],seed=metrics['seed'],prompt=metrics['prompt_sha256'],
              config=digest(ROOT/'work/configs/resource_limits.json'),jobs=jobs,job_bytes=usage,
              replay={k:v for k,v in replay.items() if k!='rows'},support_by_lens=support.sum(0).tolist(),
              minimum_matches=int(support.sum(1).min()),median_matches=float(np.median(support.sum(1))),
              files={p:digest(JOB/p) for p in files},code={p.name:digest(p) for p in scripts})
    save(ROOT/'reports/phase1/vision_resources.json',data)
    print('PASS',usage,data['support_by_lens'],sum(d['wall_s'] for d in jobs.values()))


if __name__=='__main__':
    report()
