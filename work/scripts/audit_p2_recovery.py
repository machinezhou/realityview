"""Read-only recovery audit; writes a new lightweight report, never rerenders."""
from pathlib import Path
import csv
import hashlib
import json
import datetime
import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
inventory = json.loads((ROOT / 'work/configs/p2-data-inventory.json').read_text())
bad = []
for obj in inventory:
    path = ROOT / 'data/av2' / obj['key'].split('/val/', 1)[1]
    if not path.is_file() or path.stat().st_size != obj['size']:
        bad.append(str(path.relative_to(ROOT)))
result = {'checked_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'method': 'Existing local inventory size check, full OpenCV video decode, YAML comparison, pose recomputation; no GPU rendering',
          'inventory_files': len(inventory), 'inventory_bytes': sum(o['size'] for o in inventory),
          'missing_or_size_mismatch': bad, 'runs': {}, 'pose_recomputation': []}
base = yaml.safe_load((ROOT / 'work/configs/av2_light_p1_10s.yaml').read_text())
cases = [('original_follow', 'reports/p1/follow', 'runs/20261214_084743_p1_follow_10s'),
         ('original_tour', 'reports/p1/tour', 'runs/20261214_084519_p1_tour_10s')]
for name in ['a', 'b', 'a_tour', 'b_tour']:
    report = ROOT / 'reports/p2' / name
    run = Path(json.loads((report / 'decode.json').read_text())['run'])
    cases.append((name, str(report.relative_to(ROOT)), str(run.relative_to(ROOT))))
for name, report_dir, run_dir in cases:
    report, run = ROOT / report_dir, ROOT / run_dir
    video = run / 'demo.mp4'
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    dims = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    config = yaml.safe_load((run / 'config.yaml').read_text())
    diff = {k: [base.get(k), config.get(k)] for k in base.keys() | config.keys() if base.get(k) != config.get(k)}
    execution = json.loads((report / 'execution.json').read_text())
    metrics = json.loads((report / 'metrics.json').read_text())
    residual = json.loads((report / 'popping.json').read_text())['all']
    resources = list(csv.DictReader((report / 'resources.csv').open()))
    result['runs'][name] = {
        'run': run_dir, 'report': report_dir, 'decoded_frames': count, 'fps': fps, 'canvas': dims,
        'video_sha256': hashlib.sha256(video.read_bytes()).hexdigest(), 'config_diff': diff,
        'exit_code': execution['exit_code'], 'elapsed_s': execution['elapsed_s'],
        'sampled_whole_gpu_peak_mib': max(float(r['gpu_used_mib']) for r in resources),
        'ticks_delivered': metrics['harness']['ticks_delivered'], 'ticks_dropped': metrics['harness']['ticks_dropped'],
        'missing_frames': metrics['harness']['missing_frames'], 'skew_ms': metrics['harness']['skew_ms'],
        'mean_residual': residual['mean_residual'],
        'pct_gt10_approx': (residual['far_pct_gt10'] + residual['near_pct_gt10']) / 2,
        'pct_gt20': residual['pct_gt20']}
for old in json.loads((ROOT / 'reports/p2/scene_selection.json').read_text()):
    log = ROOT / 'data/av2' / old['log']
    start = min(int(p.stem) for p in (log / 'sensors/cameras/ring_front_center').glob('*.jpg'))
    poses = pd.read_feather(log / 'city_SE3_egovehicle.feather')
    poses = poses[(poses.timestamp_ns >= start) & (poses.timestamp_ns < start + 10_000_000_000)].sort_values('timestamp_ns')
    xyz = poses[['tx_m', 'ty_m', 'tz_m']].to_numpy()
    qx, qy, qz, qw = poses[['qx', 'qy', 'qz', 'qw']].to_numpy().T
    yaw = np.unwrap(np.arctan2(2 * (qw*qz + qx*qy), 1 - 2 * (qy*qy + qz*qz)))
    # Report explicit conventions; original summary did not specify Euler convention.
    result['pose_recomputation'].append({'log': old['log'], 'window': '[first front-center frame, +10s)',
        'start_ns': start, 'pose_samples': len(poses), 'distance_3d_m': float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
        'heading_change_deg': float(np.degrees(yaw[-1] - yaw[0])), 'original_record': old})
out = ROOT / 'reports/p2/recovery_audit.json'
out.write_text(json.dumps(result, indent=2) + '\n')
assert not bad, bad[:10]
assert all(r['decoded_frames'] == 200 and r['fps'] == 20 and r['exit_code'] == 0 and r['ticks_dropped'] == 0 for r in result['runs'].values())
assert all(set(r['config_diff']) <= {'log_path'} for r in result['runs'].values())
print(json.dumps(result, indent=2))
