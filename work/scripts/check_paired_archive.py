"""Independently validate the frozen paired archive, without generating or replacing media."""
import hashlib
from pathlib import Path
import subprocess

import cv2

from paired_common import ROOT, N, meta, digest
from paired_receipt import REPORT, validate


def inspect(path, info):
    assert path.stat().st_size==info['bytes'] and digest(path)==info['sha256']
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==10
    count = 0
    while cap.grab():
        count += 1
    cap.release()
    assert count==N, path


def run():
    data = meta(REPORT)
    assert data['config']==digest(ROOT/'work/configs/resource_limits.json')
    for name, expected in data['scripts'].items():
        if name=='work/scripts/bounded_run.py':
            # The supervisor version used at capture predates signal-handling changes.
            old = subprocess.check_output(['git','show',data['previous_commit']+':'+name],cwd=ROOT)
            assert hashlib.sha256(old).hexdigest()==expected
        else:
            assert digest(ROOT/name)==expected, name
    for name, expected in data['records'].items():
        assert digest(ROOT/name)==expected, name
    for name, item in data['jobs'].items():
        folder = ROOT/'runs'/name
        assert digest(folder/'execution.json')==item['metadata']
        assert digest(folder/'resources.csv')==item['samples']
    validate()
    for name, info in data['playback'].items():
        inspect(ROOT/name,info)
    print('PASS',len(data['playback']),'videos',len(data['jobs']),'jobs',digest(REPORT))


if __name__=='__main__':
    run()
