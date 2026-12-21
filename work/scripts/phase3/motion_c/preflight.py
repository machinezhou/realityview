"""Check model, source and frozen A before the motion ablation. No model import."""
import hashlib
from pathlib import Path
from paired_common import ROOT, meta, digest, save

out = ROOT/'runs/phase3_C'
past = ROOT/'reports/phase3/native.json'
a = meta(past)
repo = ROOT/'upstream/driverender_161'
src = meta(repo/'verified-tree.json')
assert src['commit'] == a['driverender']['source']
for item in src['files']:
    data = (repo/item['path']).read_bytes()
    assert item['sha'] == hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest(), item['path']
for name, h in a['final_scripts'].items():
    assert digest(ROOT/name) == h, name
assert digest(ROOT/'work/configs/resource_limits.json') == a['resource_config']
models = ROOT/'data/models/driverender'
assert meta(models/'verified.json') == a['driverender']['weights']
for item in a['driverender']['weights']:
    p = (models if item['repo'].endswith('DriveRender') else models/'Wan2.1') / item['file']
    assert p.stat().st_size == item['size'] and digest(p) == item['sha256'], p
prompt, = (ROOT/'.cache/drhome/inference/prompt').glob('*.safetensors')
assert digest(prompt) == a['driverender']['prompt_sha256']
for route, rec in a['routes'].items():
    base = ROOT/'runs/phase3_8m'/route
    for f, h in rec['outputs'].items():
        assert digest(base/f) == h
    assert digest(base/'native/model/measurements.json') == rec['measurements']
    assert digest(base/'conditions.json') == rec['check']['conditions']
    assert digest(base/'input/masks.npz') == rec['masks']
    assert digest(base/'input/camera_pose.npz') == rec['cameras']
control = ROOT/'reports/phase3/depth_b.json'
b = meta(control)
assert b['baseline']['native'] == digest(past)
assert b['A_metrics'] == digest(ROOT/'reports/phase3/fidelity.json')
assert b['protocol'] == digest(ROOT/'work/scripts/phase3/fidelity/protocol.json')
assert 'use_motion_mask: true' in (repo/'driverender/configs/driverender.yaml').read_text()
for route, rec in b['routes'].items():
    base = ROOT/'runs/phase3_B'/route
    assert digest(base/'native/model/measurements.json') == rec['measurements']
    assert digest(base/f'native/model/{route}_input/generated.mp4') == rec['hashes']['native']
    assert digest(base/'conditions.json') == rec['check']['conditions']
    data = meta(base/'conditions.json')
    assert digest(base/'input/masks.npz') == data['masks']
    assert digest(base/'input/camera_pose.npz') == data['camera_pose'] == a['routes'][route]['cameras']
    for tag in ('phase3_8m','phase3_B'):
        root = ROOT/'runs'/tag/route
        check = (a if tag == 'phase3_8m' else b)['routes'][route]['check']
        listing = root/'check/sha256.txt'
        assert digest(listing) == check['input_list']
        rows = listing.read_text().splitlines()
        assert len(rows) == 103
        for line in rows:
            h, f = line.split('  ',1)
            assert (ROOT/f).resolve().is_relative_to(root/'input') and digest(ROOT/f)==h
save(out/'baseline.json',dict(status='PASS',native=digest(past),B=digest(control),metrics=b['A_metrics'],
     tree=digest(repo/'verified-tree.json'),files=len(src['files']),weights=digest(models/'verified.json'),
     prompt=digest(prompt),script=digest(Path(__file__))))
print('PASS',len(src['files']),len(a['driverender']['weights']),'A, B and all 412 files')
