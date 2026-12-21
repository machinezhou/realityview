"""Preflight on the actual upstream decoder before either GPU generation."""
from pathlib import Path
import sys

import cv2
import numpy as np
from paired_common import N, ROOT, digest, meta, save, verify_video
from driverender.dataset import inspect_input, load_sample

# Pinned from the two phase-2 8m product singles, without the evaluation tree.
FROZEN = {
    'straight': '6c788215e18c49ded225ef17bafc392fda957015b1a2996e2370d2de4a806822',
    'turn': 'ed92a59de799feac01f63334920eb80420f210ec225dc7911fcf1b225f3ba5cc',
}


def check(here):
    src = here/'input'
    frozen, selected = meta(here/'conditions.json'), meta(here/'selection/selected.json')
    assert frozen['route'] == here.name and frozen['visual'] and frozen['lookahead'] == 0
    assert frozen['replay'] == verify_video(here/'replay.mp4') == FROZEN[here.name]
    assert selected['conditions'] == digest(here/'conditions.json')
    assert selected['masks'] == digest(src/'masks.npz')
    assert frozen['camera_pose'] == digest(src/'camera_pose.npz')
    assert selected['method'] == 'GMOS-S' and selected['lookahead'] == 2
    info = inspect_input(src)
    assert info['meta']['type'] == 'realityview' and info['num_frames'] == N
    sample = load_sample(info)
    assert sample['history_video'] is sample['source_cam_c2w'] is None
    alpha = sample['point_cloud_alpha_mask']
    dynamic = sample['point_cloud_motion_mask']
    assert alpha.shape == dynamic.shape == (N, 480, 832)
    assert dynamic.any() and not (dynamic & ~alpha).any()
    np.testing.assert_array_equal(sample['target_intrinsics'], np.tile(frozen['native_k'], (N, 1)))
    poses = sample['target_cam_c2w']
    np.testing.assert_allclose(poses[0], np.eye(4), atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-6)
    with np.load(src/'camera_pose.npz') as data:
        cams = data['cam_c2w_world']
        np.testing.assert_array_equal(poses, (np.linalg.inv(cams[0]) @ cams).astype('f'))
    files = [src/'camera_pose.npz', src/'masks.npz']
    for t in range(N):
        row = frozen['frames'][t]
        png, record = src/f'frames_pc/{t:04d}.png', here/f'provenance/{t:03d}.npz'
        assert row['t'] == t and row['pts_ms'] == 100*t
        assert row['rgb'] == digest(png) and row['record'] == digest(record)
        files.append(png)
        rgb = np.asarray(sample['point_cloud_video'][t])
        np.testing.assert_array_equal(rgb, cv2.imread(str(png))[:, :, ::-1])
        with np.load(record) as f:
            np.testing.assert_array_equal(alpha[t], f['owner'] >= 0)
            assert not (dynamic[t] & ((f['age'] != 0) | (f['z'] <= 0))).any()
        assert not rgb[~alpha[t]].any() and alpha[t].sum() == row['supported']
        assert dynamic[t].sum() == selected['moving'][t]
        assert (alpha[t] & ~(rgb != 0).any(2)).sum() == row['black_supported']
    assert set(files) == {p for p in src.rglob('*') if p.is_file()}
    assert not any(p.is_symlink() for p in src.rglob('*'))
    manifest = here/'check/sha256.txt'
    with manifest.open('x') as f:
        for p in files:
            print(digest(p), p.relative_to(ROOT), sep='  ', file=f)
    receipt = dict(status='PASS', route=here.name, frames=N, replay=frozen['replay'],
                   conditions=selected['conditions'], selection=digest(here/'selection/selected.json'),
                   input_list=digest(manifest), prompt=info['prompt'], script=digest(Path(__file__)),
                   alpha_mean=float(alpha.mean()), dynamic_mean=float(dynamic.mean()),
                   no_source_video=True, supported=int(alpha.sum()), moving=int(dynamic.sum()),
                   black_supported=sum(r['black_supported'] for r in frozen['frames']))
    save(here/'check/pass.json', receipt)
    print(here.name, receipt['status'], receipt['alpha_mean'], receipt['dynamic_mean'])


if __name__ == '__main__':
    check(Path(sys.argv[1]))
