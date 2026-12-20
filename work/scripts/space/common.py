"""Shared I/O, explicitly independent of the evaluation tree."""
import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_common import N, SIZE, ROOT, digest, meta, save, rays, pixels, Video

BASE = ROOT / 'runs' / os.environ.get('SPACE_RUN', 'space01')
CAM = ROOT / 'runs/camera'
if not CAM.is_dir():
    CAM = ROOT / 'runs/vision01/runs/camera'


def camera():
    ref = meta(CAM/'streams.json')
    assert ref['rig'] == digest(CAM/'rig.npz')
    rig = dict(np.load(CAM/'rig.npz'))
    assert set(rig) == {'mounts', 'mid', 'mid_k'}
    assert ref['frame_count'] == N and ref['fps'] == 10
    for t, h in enumerate(ref['frames']):
        assert digest(CAM/f'lenses/{t:03d}.npy') == h
    return rig


def version():
    return {p.name: digest(p) for p in sorted(Path(__file__).parent.glob('*'))
            if p.is_file()}


def frame(t):
    return np.load(CAM/f'lenses/{t:03d}.npy', mmap_mode='r')


def file_at(folder, t):
    return folder/f'{t:03d}.npz'


def freeze(folder, **params):
    save(folder/'frozen.json', dict(code=version(), camera=digest(CAM/'streams.json'),
         frames=[digest(file_at(folder, t)) for t in range(N)], **params))


def verify(folder):
    manifest = meta(folder/'frozen.json')
    assert manifest['camera'] == digest(CAM/'streams.json')
    assert manifest['frames'] == [digest(file_at(folder, t)) for t in range(N)]
    return manifest


def isolate():
    for name in ('runs/paired_study','runs/paired_exposure','runs/vision01/runs/visual','private'):
        assert not (ROOT/name).exists()
