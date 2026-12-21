"""Export the frozen CARLA RGB-only replay. No target, external pose or research cache."""
from pathlib import Path
import sys

from common import BASE, CAM, ROOT, N, cv, np, camera, digest, file_at, frame, isolate, meta, save, verify
from paired_common import Video, k_matrix
from night_scene import OLD, PIX, HW, ledger, recolor
from environment import STUDY, rig_table, check_sources
from roadview import setup_view
from env_motion import OFFSET, RES
from env_shift import TRANSLATING


def validate(rig, view):
    scene = meta(BASE / 'scene/frozen.json')
    origin = meta(STUDY / 'native5/frozen.json')
    stream = digest(CAM / 'streams.json')
    assert scene['camera'] == origin['streams'] == stream
    assert scene['visual'] and origin['variant'] == 'pair'
    assert scene['lookahead'] == origin['lookahead'] == 0
    assert set(scene['prior']) == set((*OLD, 'roadview', 'road_checked', 'shift_guard8'))
    for stage, h in scene['prior'].items():
        assert digest(STUDY / stage / 'frozen.json') == h
        if stage not in ('roadview', 'road_checked'):
            verify(STUDY / stage)
    assert meta(STUDY / 'shift_guard8/frozen.json')['future'] == 0
    poses = check_sources()
    assert scene['pose'] == origin['pose']
    np.testing.assert_array_equal(poses, np.load(BASE/'motion/poses.npz')['pose'].astype('f'))
    assert digest(BASE/'motion/poses.npz') == meta(BASE/'motion/record.json')['poses']
    np.testing.assert_array_equal(view, meta(STUDY / 'roadview/frozen.json')['targets'][0])
    np.testing.assert_allclose(view[:3, 3] - rig['mounts'][0, :3, 3], [-10.48, 0, 5.15], atol=2e-6)
    theta = np.deg2rad(21)
    np.testing.assert_allclose(view[:3, 2], [np.cos(theta), 0, -np.sin(theta)], atol=1e-6)
    np.testing.assert_array_equal(rig['mid_k'], k_matrix(832, 480, 110))
    change = verify(BASE / 'lateral')
    assert change['visual'] and change['compact'] == 2 and change['lookahead'] == 0
    assert change['prior'] == digest(BASE / 'clean/frozen.json')
    return poses, scene


def cameras(rig, view, poses):
    # The raster's integer centers span 0..831. DriveRender samples 16px
    # token centers at 8,24,... from the left pixel edge, i.e. 7.5,23.5,...
    k = rig['mid_k']
    intr = k[[0, 1, 0, 1], [0, 1, 2, 2]].copy()
    intr[2:] += .5
    y, x = np.mgrid[8:480:16, 8:832:16]
    uv = np.stack([x, y], axis=-1)
    xy = (uv - .5 - k[:2, 2]) / k.diagonal()[:2]
    np.testing.assert_allclose(xy, (uv - intr[2:]) / intr[:2], atol=1e-7)
    cams = poses.astype('d') @ view
    np.testing.assert_allclose(np.linalg.inv(poses.astype('d')) @ cams,
                               np.broadcast_to(view, cams.shape), atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(cams[:, :3, :3]), 1, atol=1e-6)
    return cams, np.tile(intr, (N, 1))


def replay(t, rig, view, vec, raw, d):
    z, key, age, flat, ids, weights = ledger(t, d, vec, rig, view)
    bgr = recolor(t, key, age, raw, flat, ids, weights)
    with np.load(file_at(BASE/'lateral', t)) as changes:
        drop, new = changes['removed'], changes['added']
        assert (key.flat[drop] >= 0).all()
        key.flat[drop], age.flat[drop], z.flat[drop] = -1, 0, 0
        bgr.reshape(-1, 3)[drop] = 0
        assert (key.flat[new] < 0).all() and len(np.unique(new)) == len(new)
        src, dt = changes['owner'], changes['age']
        assert (dt <= min(t, 50)).all() and ((src >= 0) & (src < 4*PIX)).all()
        key.flat[new], age.flat[new], z.flat[new] = src, dt, changes['z']
        bgr.reshape(-1, 3)[new] = raw[t-dt.astype(int), src]
    assert not bgr[key < 0].any()
    assert np.isfinite(z).all() and age.max() <= min(t, 50)
    return bgr, key, age, z


def motion(t, rig, vec, d, key, age, z):
    # Only directly observed current returns in translating cells qualify.
    # The wider historical guard and the unseen volume are not motion labels.
    with np.load(file_at(STUDY/'shift_guard8', t)) as f:
        grid = np.zeros((2*OFFSET, 2*OFFSET), bool)
        grid.flat[f['keys'][f['state'] == TRANSLATING]] = True
    out = np.zeros(HW, bool)
    ix = np.flatnonzero((age == 0) & (key >= 0) & (z > 0))
    p = key.flat[ix]
    r = d.ravel()[p]
    xyz = rig['mounts'][p//PIX, :3, 3] + vec.reshape(-1, 3)[p]*r[:, None]
    u, v = (np.rint(xyz[:, :2]*RES).astype(int)+OFFSET).T
    ok = (u >= 0) & (u < len(grid)) & (v >= 0) & (v < len(grid))
    ok &= (r > .25) & (r < 61) & (xyz[:, 2] > .16) & (xyz[:, 2] < 4.2)
    out.flat[ix[ok]] = grid[u[ok], v[ok]]
    return out


def export(dest):
    isolate()
    assert CAM == ROOT/'runs/camera'
    assert not any((ROOT/'runs'/k).exists() for k in ['night01', 'space01', 'transfer01', 'transfer01_turn'])
    rig = camera()
    view = setup_view(rig, 8)
    poses, scene = validate(rig, view)
    vec, _ = rig_table(rig)
    raw = np.stack([frame(t).reshape(-1, 3) for t in range(N)])
    prepared = dest/'prepared'
    (prepared/'frames_pc').mkdir(parents=True)
    (dest/'provenance').mkdir()
    cams, intr = cameras(rig, view, poses)
    np.savez(prepared/'camera_pose.npz', cam_c2w_world=cams, intrinsics=intr)
    alpha, dynamic = np.zeros((2, N, *HW), bool)
    video = Video(dest/'replay.mp4', 832, 480)
    inspection = Video(dest/'motion_check.mp4', 1664, 480)
    rows = []
    for t in range(N):
        d = np.load(BASE/f'distance/{t:03d}.npy')
        im, key, age, z = replay(t, rig, view, vec, raw, d)
        alpha[t] = key >= 0
        dynamic[t] = motion(t, rig, vec, d, key, age, z)
        assert not (dynamic[t] & (~alpha[t] | (age > 0) | (z <= 0))).any()
        png = prepared/f'frames_pc/{t:04d}.png'
        assert cv.imwrite(str(png), im, [cv.IMWRITE_PNG_COMPRESSION, 2])
        np.testing.assert_array_equal(cv.imread(str(png)), im)
        rec = file_at(dest/'provenance', t)
        np.savez(rec, owner=key, age=age, z=z)
        video.write(im)
        overlay = im//2
        overlay[dynamic[t]] = (38, 236, 255)
        inspection.write(np.hstack([im, overlay]))
        rows.append(dict(t=t, pts_ms=t*100, rgb=digest(png), record=digest(rec),
                         supported=int(alpha[t].sum()), history=int((age > 0).sum()),
                         directional=int((alpha[t] & (z == 0)).sum()), moving=int(dynamic[t].sum()),
                         black_supported=int((alpha[t] & ~(im != 0).any(2)).sum())))
    masks = prepared/'masks.npz'
    np.savez_compressed(masks, alpha=np.packbits(alpha), dynamic=np.packbits(dynamic), shape=alpha.shape)
    with np.load(masks) as m:
        for k, bits in zip(('alpha', 'dynamic'), (alpha, dynamic)):
            np.testing.assert_array_equal(np.unpackbits(m[k]).reshape(m['shape']), bits)
    files = {str(f.relative_to(BASE)):digest(f) for f in
             (BASE/'scene/frozen.json', BASE/'clean/frozen.json', BASE/'lateral/frozen.json',
              STUDY/'native5/frozen.json', STUDY/'env_cal/lut.npz', BASE/'motion/record.json')}
    result = dict(route=dest.name, source=BASE.name, camera=scene['camera'], pose=scene['pose'],
                  layers=scene['prior'], manifests=files, visual=True, lookahead=0, frames=rows,
                  view=view.tolist(), raster_k=rig['mid_k'].tolist(), native_k=intr[0].tolist(),
                  camera_pose=digest(prepared/'camera_pose.npz'), masks=digest(masks),
                  replay=video.finish(), inspection=inspection.finish(), script=digest(Path(__file__)))
    save(dest/'conditions.json', result)
    print(dest.name, result['replay'], int(alpha.sum()), int(dynamic.sum()))


if __name__ == '__main__':
    export(Path(sys.argv[1]))
