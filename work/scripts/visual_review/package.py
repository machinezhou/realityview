"""Verify the frozen lossless comparison and build an offline, same-position viewer."""
import base64
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2]
out = root / 'runs/phase4_5b'
data = {}
total = Counter()
fields = ('gain', 'loss', 'above15', 'above15_timer', 'better', 'worse')


def checked(path, digest):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f'Hash mismatch: {path}')
    if path.suffix == '.png':
        assert content[:8] == b'\x89PNG\r\n\x1a\n'
        assert content[16:24] == b'\x00\x00\x03@\x00\x00\x01\xe0'
    return content


for route in ('straight', 'turn'):
    folder = out / route / 'visual'
    trace = json.loads((folder / 'trace.json').read_text())
    assert (trace['route'], trace['status'], trace['arm'], trace['first']) == (route, 'PASS', 'mixlocal', 'prefer')
    inputs = json.loads(checked(folder / 'inputs.json', trace['manifest']))
    checked(here / 'delta.py', inputs['work/scripts/visual_review/delta.py'])
    table = checked(folder / 'delta.csv', trace['outputs']['delta.csv'])
    rows = [{k: int(v) for k, v in line.items()} for line in csv.DictReader(table.decode().splitlines())]
    assert [r['t'] for r in rows] == list(range(101))
    counts = Counter()
    for t, row in enumerate(rows):
        path = f'runs/phase3_8m/{route}/input/frames_pc/{t:04d}.png'
        checked(root / path, inputs[path])
        for name in ('gt', 'prefer', 'mixlocal'):
            filename = f'{name}_{t:03d}.png'
            checked(folder / filename, trace['outputs'][filename])
        key = f'{t:03d}.js'
        js = checked(folder / key, trace['outputs'][key]).decode()
        prefix = f'window.maps["{route}{t}"]='
        assert js.startswith(prefix) and js.endswith(';')
        maps = json.loads(js[len(prefix):-1])
        assert len(maps) == len(fields)
        for field, bits in zip(fields, maps):
            raw = base64.b64decode(bits, validate=True)
            assert len(raw) == 832 * 480 // 8
            assert int.from_bytes(raw, 'little').bit_count() == row[field]
        assert row['joint'] + row['empty'] + row['new'] + row['lost'] == row['n']
        assert row['above15'] == row['above15_joint'] + row['raw_coverage_change']
        counts.update(row)
    data[route] = rows
    total.update(counts)
    print(route, 'second only >15 (%):', 100 * counts['above15_timer'] / counts['n'])

template = (here / 'index.html').read_text()
assert template.count('FRAME_DATA') == 1
page = template.replace('FRAME_DATA', json.dumps(data, separators=(',', ':')))
target = out / 'compare.html'
if target.exists():
    assert target.read_text() == page, 'Refusing to overwrite an existing comparison'
else:
    with target.open('x') as f:
        f.write(page)
del total['t']
print('PASS', target, dict(total))
