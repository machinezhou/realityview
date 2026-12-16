"""Spatial self-attention ablation against the archived six-view control."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
def read(path):
    return json.loads((root / path).read_text())

control = read('reports/g3_controlled_v2/g3_v2_six/result.json')
limits = read('work/configs/resource_limits.json')
assert int(subprocess.check_output(['du','-sB1',root]).split()[0])+3_000_000_000 < limits['project_disk_bytes']
for folder, expected in control['manifest_sha256'].items():
    assert hashlib.sha256((root/folder/'manifest.json').read_bytes()).hexdigest() == expected

def run(name, script, *args):
    subprocess.run([sys.executable,'work/scripts/bounded_run.py','--name',name+'_monitor',
                    '--',sys.executable,'work/scripts/'+script,'--arm','spatial',*args],
                   cwd=root, check=True)
    return read('runs/'+name+'/result.json')

name = 'g3_v2_spatial'
training = run(name, 'train_g3_controlled_v2.py')
for key in ('steps_completed','window_schedule_sha256','baseline_sha256','weights_sha256'):
    assert training[key] == control[key], key
last = run(name+'_last_eval','eval_g3_controlled_v2.py','--checkpoint','last')
assert last['adapter_sha256']==training['last_adapter_sha256']
if training['selected_step'] not in (0,training['steps_completed']):
    best = run(name+'_eval','eval_g3_controlled_v2.py')
    assert best['adapter_sha256']==training['adapter_sha256']
print('COMPLETE',training['selected_step'])
