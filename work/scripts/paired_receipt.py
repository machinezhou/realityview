"""Archive only public job metadata and deterministic checks from the paired diagnostics."""
import csv
from pathlib import Path
import subprocess

import numpy as np

from paired_common import ROOT, N, OUT, RAW, meta, digest, save, verify_video
from paired_av2 import CASE

RUNS=ROOT/'runs'
WORK=ROOT/'work/scripts'
REPORT=ROOT/'reports/phase1/paired_resources.json'


def disk(p):
    return int(subprocess.check_output(['du','-sB1',str(p)]).split()[0])


def relative(path):
    return str(path.relative_to(ROOT))


def resources():
    result={}
    for path in sorted(RUNS.glob('paired_*/execution.json')):
        key=path.parent.name
        if key.startswith('paired_receipt'):
            continue
        data=meta(path)
        code=data.get('exit_code')
        status='INCOMPLETE' if code is None else 'FAIL' if code else 'PASS'
        samples=path.parent/'resources.csv'
        with samples.open() as stream:
            rows=list(csv.DictReader(stream))
        command=['PATH=$PWD/.conda/envs/g3_train/bin:$PATH' if arg.startswith('PATH=') else arg for arg in data['command']]
        assert all('/home/' not in arg and 'private/' not in arg for arg in command)
        result[key]=dict(status=status,program=command,started_unix=data['started_unix'],
                        elapsed_s=round(data['elapsed_s'],3) if code is not None else None,
                        whole_device_mib=max([int(r['gpu_used_mib']) for r in rows if r['gpu_used_mib']] or [0]),
                        system_available_kib=min([int(r['system_available_kib']) for r in rows if r['system_available_kib']] or [0]),
                        metadata=digest(path),samples=digest(samples))
    return result


def validate():
    inputs=meta(OUT/'inputs.json')
    truth=meta(OUT/'labels.json')
    assert truth['max_replay_delta']<1.e-4
    assert digest(OUT/'poses.npz')==inputs['calibration']
    for t in range(N):
        assert digest(OUT/f'lenses/{t:03d}.npy')==inputs['frames'][t]
        assert truth['frame_hashes'][t]==[digest(OUT/tag/f'{t:03d}.npz') for tag in ['source_truth','target_truth']]
    for env in (RAW,RUNS/'paired_exposure'):
        assert meta(env/'exit.json')['owned_process_stopped']
    for parent in (OUT,CASE):
        for log in sorted(parent.glob('*/log.json')):
            data=meta(log)
            mask=log.parent/'masks.npz'
            assert digest(mask)==data['masks']
            assert digest(log.parent/'camera_pose.npz')==data.get('camera',data.get('poses'))
            files=data.get('hashes') or [rec['rgb'] for rec in data['frames']]
            assert len(files)==N
            for t,expected in enumerate(files):
                assert digest(log.parent/f'frames_pc/{t:04d}.png')==expected
    for name in ('pi1x3','pi2x1','pi2x3'):
        label=OUT/name
        d=meta(label/'info.json')
        assert len(d['frames'])==N
        for i,h in enumerate(d['frames']):
            assert digest(label/f'{i:03d}.npz')==h
    for kind in ('lens','tangent'):
        folder=RUNS/('paired_masks_'+kind)
        info=meta(folder/'mask_manifest.json')
        assert info['inputs']==digest(OUT/('motion_'+kind)/'inputs.json')
        for c in info['cameras']:
            assert len(c['masks'])==N
            for n,item in enumerate(c['masks']):
                assert digest(folder/f"frame/{c['name']}/{n:05d}.png")==item['sha256']
    original,= (OUT/'gen_mid_guess').glob('*/generated.mp4')
    repeated,= (RUNS/'paired_repeat').glob('*/generated.mp4')
    assert digest(original)==digest(repeated)
    for name in ['mid_moving','mid_estimated_guard','mid_estimated_guess']:
        ref=meta(OUT/f'gen_{name}/video.json')['source_hashes']
        for seed in [1,2,3]:
            assert ref==meta(OUT/f'seed{seed}/gen_{name}/video.json')['source_hashes']
    for p in [*OUT.glob('*.json'),CASE/'box_review.json']:
        video=p.with_suffix('.mp4')
        if video.exists():
            assert digest(video)==meta(p)['sha256']
    assert digest(CASE/'comparison.mp4')==meta(CASE/'audit.json')['sha256']
    assert meta(OUT/'invariants.json')['status']=='PASS'
    for root in sorted(OUT.glob('volume_*')):
        assert digest(root/'review.mp4')==meta(root/'audit.json')['sha256']
        for t,row in enumerate(meta(root/'summary.json')['rows']):
            assert row['sha256']==digest(root/f'{t:03d}.npz')
    for t,row in enumerate(meta(CASE/'trace.json')['records']):
        assert row['sha256']==digest(CASE/f'candidates/{t:03d}.npz')


def compile_receipt():
    validate()
    programs=[*WORK.glob('paired_*.py'),*WORK.glob('paired_*.sh')]
    for name in ['dr_example.py','dr_env.sh','dr_media.py','motion_gmos.py','motion_env.sh',
                 'motion_verify_tracks.py','motion_project.py','av2_control.py','av2_verify.py',
                 'run_g3_capture.py','bounded_run.py']:
        programs.append(WORK/name)
    manifest={relative(p):digest(p) for p in sorted(programs)}
    records={relative(p):digest(p) for base in [OUT,CASE] for p in sorted(base.rglob('*.json'))}
    videos={}
    torch={}
    for base in [OUT,CASE,RUNS/'paired_repeat']:
        for file in sorted(base.rglob('*.mp4')):
            videos[relative(file)]=dict(sha256=verify_video(file),bytes=file.stat().st_size)
        for p in sorted(base.rglob('measurements.json')):
            data=meta(p)
            assert data['status']=='PASS' and data['result']['frames']==N and data['result']['windows']==6
            torch[relative(p.parent)]=dict(seed=data['seed'],code=data['script_sha256'],
                allocated=max(row.get('torch_peak_allocated',0) for row in data['timelog']),
                reserved=max(row.get('torch_peak_reserved',0) for row in data['timelog']))
    for name in ['pi2x1','pi1x3','pi2x3']:
        obj=meta(OUT/name/'info.json')
        torch[name]={k:obj[k] for k in ['allocated','reserved','script','seed']}
    gmos=meta(RUNS/'paired_masks_tangent/mask_manifest.json')
    for kind in ('lens','tangent'):
        obj=meta(RUNS/('paired_masks_'+kind)/'mask_manifest.json')
        assert all(gmos[k]==obj[k] for k in ['source','weights','seed'])
        torch[kind]={k:obj[k] for k in ['peak_allocated','peak_reserved','script','seed']}
    jobs=resources()
    sizes={relative(p):disk(p) for p in [RAW,RUNS/'paired_exposure',OUT,CASE,RUNS/'paired_masks_lens',
                                          RUNS/'paired_masks_tangent',RUNS/'paired_repeat']}
    sizes.update(initial=311849025536,forecast_increase=26000000000,after=disk(ROOT))
    limits=ROOT/'work/configs/resource_limits.json'
    assert sizes['after']<meta(limits)['project_disk_bytes']
    gen=meta(OUT/'gen_mid_moving/measurements.json')
    public=dict(script_version='archive',previous_commit='c7a656a',scripts=manifest,config=digest(limits),
                capture=meta(RAW/'case.json'),replay=meta(RUNS/'paired_exposure/case.json'),
                records=records,video_frame_count=N,fps=10,video_count=len(videos),playback=videos,
                models=dict(gmos=gmos['source'],gmos_weights=gmos['weights'],pi3x=meta(OUT/'pi2x3/info.json')['weights'],
                            generator=gen['source'],weights=gen['weights'],prompt=gen['prompt_sha256'],
                            asset=meta(OUT/'mid_visual2/log.json')['mesh']),
                jobs=jobs,torch_bytes=torch,disk_bytes=sizes,checks=meta(OUT/'invariants.json'),
                summaries={relative(p):meta(p)['summary'] for p in [
                    OUT/'seeds.json',OUT/'environment.json',OUT/'depth_accuracy.json',
                    CASE/'audit.json',CASE/'box_review.json',*sorted(OUT.glob('volume_*/audit.json'))]})
    save(REPORT,public)
    print('PASS',len(videos),'decoded and timed',len(jobs),'jobs',sizes)


if __name__=='__main__':
    compile_receipt()
