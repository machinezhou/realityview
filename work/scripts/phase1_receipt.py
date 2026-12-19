"""Summarize the fixed public experiments. No arbitrary log content or run discovery."""
from pathlib import Path
import csv
import hashlib
import json
import subprocess

names = """follow_monitor follow_media dr_code dr_source dr_setup dr_setup_local dr_weights
dr_weights_resume dr_assets dr_preflight dr_example dr_video pi3x_source pi3x_assets pi3x_complete
pilot_inputs pilot_pi3x pilot_visual pilot_assisted pilot_holdout pilot_B pilot_video_B pilot_D
pilot_video_D pilot_review pilot_height pilot_F pilot_video_F pilot_support_F pilot_label_eval
pilot_mask pilot_dependency pilot_dependency_eval sample_inputs sample_depths sample_projection
sample_generation sample_media sample_review sample_context phase1_verify""".split()


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def usage(path):
    return int(subprocess.check_output(['du','-sB1',str(path)]).split()[0])


def execution(name):
    p = Path('runs')/name
    meta = json.loads((p/'execution.json').read_text())
    with (p/'resources.csv').open() as f:
        rows = list(csv.DictReader(f))
    def series(key):
        return [int(r[key]) for r in rows if r[key].strip()]
    return dict(status='PASS' if meta['exit_code']==0 and meta['stop_reason'] is None else 'FAIL',
                wall_s=round(meta['elapsed_s'],3),exit_code=meta['exit_code'],stop_reason=meta['stop_reason'],
                device_max_mib=max(series('gpu_used_mib'),default=None),
                available_system_min_kib=min(series('system_available_kib'),default=None),
                samples=len(rows),ledger_sha256=digest(p/'execution.json'))


def summarize():
    runs = {name:execution(name) for name in names}
    assets = ['.conda/envs/driverender','data/models/driverender','data/models/pi3x',
              'data/models/dr_mesh','upstream/pi3x_control','upstream/driverender_161',
              'runs/follow_gt','runs/dr_161','runs/av2_small','runs/av2_continuity','.cache/drhome']
    scripts = ('bounded_run.py run_g3_capture.py follow_gt.py follow_media.py av2_control.py '
               'av2_review.py av2_small.sh av2_height.sh av2_dependency.py av2_verify.py av2_continuity.sh av2_compare_context.py '
               'dr_env.sh dr_example.py dr_media.py dr_setup.sh dr_consistency.py dr_weights.py '
               'dr_source.py pi3x_source.py phase1_verify.py phase1_receipt.py').split()
    files = [Path('work/scripts')/s for s in scripts]
    files += [Path(p) for p in ['work/configs/resource_limits.json','reports/phase1/environment.txt',
              'upstream/pi3x_control/verified-tree.json','upstream/driverender_161/verified-tree.json',
              'data/models/dr_mesh/sedan.glb','work/tmp/phase1/paper.pdf']]
    outputs = ['dr_161','av2_small','av2_continuity']
    for root in outputs:
        files.extend(sorted((Path('runs')/root).rglob('*.json')))
    weights = []
    for key in ('driverender','pi3x'):
        weights.extend(json.loads(Path(f'data/models/{key}/verified.json').read_text()))
    result = dict(runs=runs,allocated_bytes={s:usage(s) for s in assets},weights=weights,
                  sha256={str(p):digest(p) for p in files},gpu_sampling='whole device, approximately 2 s',
                  device=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total',
                          '--format=csv,noheader'],text=True).strip())
    with Path('reports/phase1/resources.json').open('x') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
    for k,r in runs.items():
        print(k,r['status'],r['wall_s'],r['device_max_mib'])
    print(result['device'],result['allocated_bytes'])


if __name__=='__main__':
    summarize()
