"""Read-only checks for the public phase-one artifacts, with no inference or downloads."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def check(path, expected):
    with Path(path).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==expected, path


def video(path, count, rate, width, height):
    cmd = ['ffprobe','-v','error','-select_streams','v:0','-show_entries',
           'stream=width,height:frame=best_effort_timestamp_time','-of','json',str(path)]
    result = json.loads(subprocess.check_output(cmd))
    stream, = result['streams']
    assert (stream['width'],stream['height'])==(width,height)
    np.testing.assert_allclose([float(f['best_effort_timestamp_time']) for f in result['frames']],np.arange(count)/rate)
    print('verified',path,count,rate,flush=True)


def main():
    for name in ('driverender_161','pi3x_control'):
        root = Path('upstream')/name
        records = read(root/'verified-tree.json')['files']
        for item in records:
            path = root/item['path']
            raw = path.read_bytes()
            assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==item['sha']
            if path.suffix=='.py':
                ast.parse(raw)
        print('verified',name,len(records))
    for name in ['driverender','pi3x']:
        base = Path('data/models')/name
        for item in read(base/'verified.json'):
            parent = base/'Wan2.1' if item['repo'].startswith('Wan-AI/') else base
            check(parent/item['file'],item['sha256'])
    print('weights verified')
    follow = Path('runs/follow_gt/review')
    assert len(list(follow.glob('*.mp4')))==7
    for path in sorted(follow.glob('*.mp4')):
        factor = 2 if path.name=='follow.mp4' else 1
        video(path,240*factor,20,960*factor,540*factor)
    for name,frames in [('dr_161',159),('av2_small/B',37),('av2_small/D',37),('av2_small/F',37),('av2_continuity/F',101)]:
        folder = Path('runs')/name
        info = read(folder/'video.json')
        meta = read(folder/'measurements.json')
        assert meta['status']=='PASS' and meta['result']['frames']==frames
        for path in [folder/'comparison.mp4',folder/'projection.mp4',next(folder.glob('*/generated.mp4'))]:
            check(path,info[path.name]['sha256'])
            video(path,frames,10,1664 if path.name=='comparison.mp4' else 832,480)
    for name,w,h in [('av2_small/ABCD',1664,1048),('av2_small/box_audit',1248,764),
                     ('av2_small/dependency',1664,480),('av2_continuity/context',1664,480),
                     ('av2_small/masked/av2_small_missing/generated',832,480)]:
        video(Path('runs')/(name+'.mp4'),37,10,w,h)
    for name in ('av2_small','av2_continuity'):
        root = Path('runs')/name
        inputs = read(root/'inputs.json')
        for i,row in enumerate(inputs['frames']):
            for c,item in enumerate(row['sha256']):
                check(root/f'images/{i:03d}_{c}.jpg',item)
        for row in read(root/'depth.json')['frames']:
            check(root/'depth'/f"{row['index']:03d}.npz",row['sha256'])
        for arm in (['A','C','E'] if name=='av2_small' else ['E']):
            for row in read(root/arm/'stats.json')['rows']:
                check(root/arm/'frames_pc'/f"{row['index']:04d}.png",row['sha256'])
    print('PASS')


if __name__=='__main__':
    main()
