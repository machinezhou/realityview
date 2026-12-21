"""Audit a completed pair without inference. Emit portable, lightweight evidence to stdout."""
import csv
import json
from pathlib import Path
import subprocess
import sys

from paired_common import ROOT, digest, meta, verify_video

SRC = Path(__file__).resolve().parent
OLD = ROOT/'reports/phase2/night_resources.json'


def size(path):
    return int(subprocess.check_output(['du', '-sB1', path]).split()[0])


def audit(route, base, old):
    here = base/route
    frozen = meta(here/'conditions.json')
    selection = meta(here/'selection/selected.json')
    check = meta(here/'check/pass.json')
    measures = here/'native/model/measurements.json'
    m = meta(measures)
    v = meta(here/'review/videos.json')
    assert v['measurements'] == digest(measures)
    assert digest(here/'conditions.json') == check['conditions'] == selection['conditions']
    assert digest(here/'selection/selected.json') == check['selection']
    for stage, record in [('prepare', frozen), ('motion', selection), ('check', check), ('review', v)]:
        assert record['script'] == digest(SRC/(stage+'.py'))
    assert m['script_sha256'] == digest(SRC.parent/'dr_example.py')
    assert check['status'] == m['status'] == 'PASS' and not any(m['result']['reference_indices'])
    assert check['replay'] == digest(here/'replay.mp4') == digest(ROOT/f'runs/night01_{route}/result/follow.mp4')
    for path, sha in old['routes'][route]['files'].items():
        if path.startswith('runs/night_pair_'):
            assert digest(ROOT/path) == sha
    entries = here/'check/sha256.txt'
    assert check['input_list'] == digest(entries)
    subprocess.run(['sha256sum', '--quiet', '-c', entries], cwd=ROOT, check=True)
    outputs = {f'native/model/{route}_input/generated.mp4': v['native']}
    outputs.update({f'review/{k}.mp4': h for k, h in v['comparisons'].items()})
    assert len(outputs) == 4 and all(verify_video(here/p) == h for p, h in outputs.items())
    result = dict(source=frozen['source'], stream=frozen['camera'], visual_pose=frozen['pose'],
                  source_manifests=frozen['manifests'], extrinsics=frozen['view'], intrinsics=frozen['native_k'],
                  cameras=frozen['camera_pose'], masks=selection['masks'], gmos_manifest=selection['bank'],
                  gmos_inputs=selection['inputs'], motion_frames=sum(n > 0 for n in selection['moving']),
                  initial_motion_pixels=sum(r['moving'] for r in frozen['frames']), initial_masks=frozen['masks'],
                  check=check, measurements=v['measurements'], native_rollout=m['result'], timing=m['timelog'],
                  media_manifest=digest(here/'review/videos.json'), reference_trace=v['trace'],
                  reference_start=v['reference_start'], outputs=outputs)
    return result, m


def main(base):
    old = meta(OLD)
    evidence = dict(base_commit='c44534f76075a2b19424d992b9cabb1d9820b0a9', run=base.name, camera=old['camera'],
                    phase2=digest(OLD), resource_config=digest(ROOT/'work/configs/resource_limits.json'),
                    phase2_model=old['model'], offline=True, post_composite=False,
                    window_start=[0, 17, 37, 57, 77, 97], routes={}, execution={})
    scripts = sorted(p for p in SRC.iterdir() if p.is_file())
    scripts.extend(SRC.parent/k for k in ('dr_example.py', 'motion_gmos.py', 'bounded_run.py'))
    evidence['final_scripts'] = {str(p.relative_to(ROOT)): digest(p) for p in scripts}
    assert digest(base/'index.html') == digest(SRC/'index.html')
    for route in ('straight', 'turn'):
        result, m = audit(route, base, old)
        evidence['routes'][route] = result
        model = {key: m[key] for key in ('source', 'weights', 'device', 'cuda', 'torch', 'bf16',
                                         'dit_parameters', 'seed', 'prompt_sha256', 'existing_prompt_cache')}
        model['options'] = m['args'][:m['args'].index('--checkpoint')]
        if route == 'straight':
            evidence['driverender'] = model
        assert model == evidence['driverender']
    gm = meta(base/'turn/segmentation/runs/masks/mask_manifest.json')
    assert gm['weights'] == meta(ROOT/'runs/vision01/runs/cache/mask_info.json')['weights']
    evidence['gmos'] = {k: gm[k] for k in ('source', 'weights', 'torch', 'seed', 'window', 'stride',
                                           'batch', 'peak_allocated', 'peak_reserved', 'script')}
    for log in sorted((base/'logs').iterdir()):
        ex, samples = log/'execution.json', log/'resources.csv'
        d = meta(ex)
        assert d['exit_code'] == 0 and d['stop_reason'] is None
        with samples.open() as f:
            peak = max(int(r['gpu_used_mib']) for r in csv.DictReader(f) if r['gpu_used_mib'])
        evidence['execution'][log.name] = dict(started_unix=d['started_unix'], elapsed_s=d['elapsed_s'],
            exit_code=d['exit_code'], device_sample_peak_mib=peak, execution=digest(ex), samples=digest(samples))
    evidence.update(run_disk_bytes=size(base), temporary_bytes=size(base/'tmp'))
    print(json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
