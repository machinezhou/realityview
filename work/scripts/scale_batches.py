"""Cycle CARLA between batches within one bounded setup job."""
from pathlib import Path
import subprocess,sys,time,socket
errors=0
root=Path('data/carla/g3_scale')
while not (root/'manifest.json').exists():
    existing=len(list(root.glob('*_scale*')))
    for _ in range(60):
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1',2200))!=0:break
        time.sleep(1)
    else:raise RuntimeError('Port still busy')
    result=subprocess.run([sys.executable,'work/scripts/run_g3_capture.py','--scale','--name',
                    f'scale_batch_{existing}_{time.time_ns()}','--capture-config','work/configs/g3_scale.json'])
    if result.returncode:
        errors+=1
        if errors>3 or len(list(root.glob('*_scale*')))<=existing:raise RuntimeError('Capture failed')
    time.sleep(6)
    assert len(list(root.glob('*_scale*')))>existing or (root/'manifest.json').exists()
