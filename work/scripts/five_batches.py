"""Serial, finite, isolated capture batches. Retain incomplete and rejected scenes."""
import json,sys,time,subprocess,socket,shutil
from pathlib import Path
cfg='work/configs/g3_five.json'
root=Path(json.load(open(cfg))['output'])
limit=json.load(open('work/configs/resource_limits.json'))['project_disk_bytes']
capacity=sum(d['available'] for d in json.load(open('reports/g3_five/expanded.json'))['towns'].values())
capacity+=sum(d['available'] for d in json.load(open('reports/g3_five/supplement.json'))['towns'].values())
errors=0
while not (root/'manifest.json').exists():
    used=int(subprocess.check_output(['du','-sB1','.']).split()[0])
    assert min(limit-used,shutil.disk_usage('.').free)>34_000_000_000
    start=len(list(root.glob('train_five*')))
    assert start<capacity+8
    for _ in range(60):
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1',2200))!=0:break
        time.sleep(1)
    else:raise RuntimeError('Port busy')
    code=subprocess.call([sys.executable,'work/scripts/run_g3_capture.py','--scale','--expanded',
        '--name',f'five_batch_{start}_{time.time_ns()}','--capture-config',cfg])
    if code:
        errors+=1
        if errors>8 or len(list(root.glob('train_five*')))<=start:raise RuntimeError('Capture error')
    assert (root/'manifest.json').exists() or len(list(root.glob('train_five*')))>start
    time.sleep(5)
