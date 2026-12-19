"""Audit only the public, frozen AV2 controls. Export fingerprints, timings and playback checks."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from dr_transfer import digest
from motion_assets import PROPOSER_SHA, REV

RUNS = Path('runs')
WORK = Path('work/scripts')
OUT = Path('reports/phase1')
BASE = RUNS/'av2_continuity'
MASKS = RUNS/'av2_masks'
TIMES = RUNS/'av2_time4'
COMPARE = RUNS/'av2_motion_locked'
STATE = RUNS/'av2_state_pair'
ROOTS = [MASKS,COMPARE,STATE,TIMES]


def read(file):
    return json.loads(file.read_text())


def disk(p):
    return int(subprocess.check_output(['du','-sB1',str(p)]).split()[0])


def video(p):
    result = subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                             'frame=best_effort_timestamp_time:stream=codec_name,width,height,pix_fmt',
                             '-of','json',str(p)],check=True,capture_output=True)
    assert not result.stderr, p
    meta = json.loads(result.stdout)
    stream, = meta['streams']
    assert stream['codec_name']=='h264' and stream['pix_fmt']=='yuv420p', (p,stream)
    frames = meta['frames']
    assert len(frames)==101 and all(abs(float(r['best_effort_timestamp_time'])-i/10)<1e-6
                                    for i,r in enumerate(frames)), p
    return dict(**stream,sha256=digest(p),frames=len(frames),hz=10,bytes=p.stat().st_size)


def timing(path):
    meta = read(path)
    with (path.parent/'resources.csv').open() as f:
        samples = list(csv.DictReader(f))
    code = meta.get('exit_code')
    status = 'INCOMPLETE' if code is None else ('FAIL' if code or meta['stop_reason'] else 'PASS')
    # Preserve exact execution hashes locally while omitting inherited host paths.
    command = ['PATH=$PWD/.conda/envs/g3_train/bin:$PATH' if arg.startswith('PATH=') else arg
               for arg in meta['command']]
    return dict(kind=meta['kind'],command=command,status=status,started_unix=meta['started_unix'],
                wall_s=round(meta['elapsed_s'],3) if code is not None else None,
                device_mib=max((int(r['gpu_used_mib']) for r in samples if r['gpu_used_mib']),default=None),
                min_system_available_kib=min((int(r['system_available_kib']) for r in samples
                                              if r['system_available_kib']),default=None),
                execution_sha256=digest(path),samples_sha256=digest(path.parent/'resources.csv'))


def verify_inputs():
    source = Path('upstream/gmos')
    manifest = read(source/'verified.json')
    assert manifest['revision']==REV
    for item in manifest['files']:
        data = (source/item['path']).read_bytes()
        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==item['sha']
    masks = read(MASKS/'mask_manifest.json')
    depth = read(TIMES/'depth.json')
    assert masks['inputs']==depth['input']==digest(BASE/'inputs.json')
    assert masks['weights'][-1]['sha256']==PROPOSER_SHA
    assert masks['script']==digest(WORK/'motion_gmos.py')
    assert depth['script']==digest(WORK/'motion_depth.py')
    for m in masks['weights']:
        assert digest(Path('data/models/gmos')/m['file'])==m['sha256']
    for item in depth['outputs']:
        assert digest(TIMES/f"depth/{item['frame']:03d}.npz")==item['sha256']
    for cam in masks['cameras']:
        assert len(cam['masks'])==101
        for frame in cam['masks']:
            assert digest(MASKS/f"frame/{cam['name']}/{frame['t']:05d}.png")==frame['sha256']
    assert len(masks['cameras'])==7 and len(depth['outputs'])==101
    other = RUNS/'av2_motion_confirm'
    for file in ['projection.json',*[f'{k}/{p}.npz' for k in 'MHU' for p in ('age','masks','camera_pose')]]:
        assert digest(COMPARE/file)==digest(other/file)
    for k in 'MHU':
        for row in read(COMPARE/'projection.json')['rows']:
            path = f"{k}/frames_pc/{row['t']:04d}.png"
            assert digest(COMPARE/path)==digest(other/path)==row[k]['sha256']
    ref, = (BASE/'F').glob('*/generated.mp4')
    normal, = (STATE/'normal').glob('*/generated.mp4')
    assert digest(normal)==digest(ref)
    base = read(BASE/'F/measurements.json')
    torch = {}
    for name, record in [('GMOS-S',masks),('Pi3X_4',depth)]:
        torch[name] = {k:record[k] for k in ['peak_allocated','peak_reserved']}
    for root in ROOTS:
        for path in sorted(root.rglob('measurements.json')):
            m = read(path)
            assert m['status']=='PASS' and m['seed']==0
            for key in ['source','weights','seed','prompt_sha256','result']:
                assert base[key]==m[key]
            torch[str(path.parent)] = {f'peak_{key}':max(r.get('torch_peak_'+key,0) for r in m['timelog'])
                                      for key in ['allocated','reserved']}
    return dict(gmos_revision=REV,files=len(manifest['files']),source_manifest=digest(source/'verified.json'),
                gmos=masks['weights'],pi3x=depth['weights'],generator=base['source'],model=base['weights'],
                device=masks['device'],torch=masks['torch'],torch_bytes=torch,
                input_manifest=digest(BASE/'inputs.json'),baseline=digest(ref),seed=base['seed'],
                prompt_sha256=base['prompt_sha256'],configuration=base['result'])


def run():
    report = verify_inputs()
    paths = [*WORK.glob('motion_*.py'),*WORK.glob('motion_*.sh'),WORK/'dr_transfer.py',WORK/'dr_weights.py',
             WORK/'av2_control.py',WORK/'av2_verify.py',WORK/'dr_consistency.py',WORK/'dr_example.py',
             WORK/'dr_media.py',WORK/'bounded_run.py',OUT/'motion_env.txt',Path('work/configs/resource_limits.json')]
    report['archived_sha256'] = {str(p):digest(p) for p in sorted(paths)}
    report['records_sha256'] = {str(p):digest(p) for base in ROOTS for p in sorted(base.rglob('*.json'))}
    report['jobs'] = {p.parent.name:timing(p) for p in sorted(RUNS.glob('*/execution.json'))
                      if p.parent.name.startswith(('time_','state_','motion_')) and not p.parent.name.startswith('motion_receipt')}
    for code,expected in [('FAIL',{'motion_projection','time_projection'}),
                          ('INCOMPLETE',{'motion_projection_locked','state_normal'})]:
        assert {k for k,r in report['jobs'].items() if r['status']==code}==expected
    report['playback'] = {str(p):video(p) for base in ROOTS for p in sorted(base.rglob('*.mp4'))}
    assert len(report['playback'])==27
    used = disk('.')
    assert used < read(Path('work/configs/resource_limits.json'))['project_disk_bytes']
    report['disk_bytes'] = dict(before=299902713856,measured=used,staging_forecast_increase=24000000000)
    for p in ['.conda/envs/gmos','.cache/motion','data/models/gmos','upstream/gmos',*ROOTS,'runs/av2_motion_confirm']:
        report['disk_bytes'][str(p)] = disk(p)
    with (OUT/'motion_resources.json').open('x') as f:
        json.dump(report,f,indent=2)
        f.write('\n')
    print(len(report['playback']),'videos passed, project allocated bytes',used)


if __name__ == '__main__':
    run()
