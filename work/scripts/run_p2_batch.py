"""Validate downloaded objects and run the two frozen-config P2 cases."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument('--view', choices=['follow', 'tour'], default='follow')
args = p.parse_args()
inventory = json.loads((root / 'work/configs/p2-data-inventory.json').read_text())
deadline = time.monotonic() + 660
while True:
    pending = []
    for obj in inventory:
        relative = obj['key'].split('/val/', 1)[1]
        path = root / 'data/av2' / relative
        if not path.is_file() or path.stat().st_size != obj['size']:
            pending.append(relative)
    if not pending:
        break
    for label in ('a', 'b'):
        status = root / f'runs/p2_download_{label}/execution.json'
        if status.exists() and json.loads(status.read_text()).get('exit_code') not in (None, 0):
            raise RuntimeError(f'Download {label} failed; {len(pending)} objects incomplete')
    if time.monotonic() > deadline:
        raise TimeoutError(f'{len(pending)} objects incomplete')
    print(f'Awaiting {len(pending)} objects', flush=True)
    time.sleep(10)

for label, log in [('a', '02678d04-cc9f-3148-9f95-1ba66347dff9'),
                   ('b', '02a00399-3857-444e-8db3-a8f58489c394')]:
    name = f'p2_{label}_{args.view}'
    command = [sys.executable, 'work/scripts/bounded_run.py', '--name', name, '--seconds', '3600', '--',
               sys.executable, 'work/scripts/run_p0.py', '--config', 'work/configs/av2_light_p1_10s.yaml',
               '--log_path', f'data/av2/{log}', '--headless', '--name', name]
    command += ['--tour'] if args.view == 'tour' else ['--azimuth', '0']
    subprocess.run(command, cwd=root, check=True)
    run = next(root.glob(f'runs/20*_{name}'))
    out = root / f'reports/p2/{label if args.view == "follow" else label + "_tour"}'
    out.mkdir(exist_ok=True)
    with (out / 'video_check.log').open('w') as stream:
        subprocess.run([sys.executable, 'upstream/open-reality-view/scripts/video_check.py', str(run),
                        '--frames', '20', '60', '100', '140', '180'], cwd=root, stdout=stream, check=True)
    subprocess.run([sys.executable, 'work/scripts/summarize_video_check.py', str(run), str(out)],
                   cwd=root, check=True, stdout=subprocess.DEVNULL)
    for path in [run / 'metrics.json', run / 'config.yaml', run / 'flicker/flow_flicker.txt',
                 root / f'runs/{name}/execution.json', root / f'runs/{name}/resources.csv']:
        shutil.copyfile(path, out / path.name)
    import cv2
    cap = cv2.VideoCapture(str(run / 'demo.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == 200 and fps == 20, (n, fps)
    (out / 'decode.json').write_text(json.dumps({'frames': n, 'fps': fps, 'run': str(run)}, indent=2) + '\n')
    print(f'Completed {label}: {run}', flush=True)
