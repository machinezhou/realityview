"""Build offline GMOS-S conditions, restricted to visible current owners."""
from pathlib import Path
import shutil
import sys

from common import CAM, ROOT, N, camera, cv, digest, file_at, isolate, meta, np, save
from paired_common import RIG, Video
from paired_depth import geometry
from synthetic import setup
import track


def bank(here):
    if here.name == 'turn':
        track.CACHE = here/'segmentation/runs/masks'
        manifest = track.CACHE/'mask_manifest.json'
        inputs = here/'tangents/inputs.json'
        assert meta(manifest)['inputs'] == digest(inputs)
        assert meta(inputs)['stream'] == digest(CAM/'streams.json')
        jpegs = [r['sha256'] for r in meta(inputs)['frames']]
    else:
        manifest = track.CACHE/'mask_info.json'
        inputs = track.CACHE/'rgb.json'
        jpegs = meta(inputs)
    m = meta(manifest)
    assert (m['seed'], m['window'], m['stride'], m['batch']) == (0, 5, 1, 2)
    assert m['script'] == digest(ROOT/'work/scripts/motion_gmos.py')
    assert m['source'] == '24112848a118936c959871b6cc3d47c51287c30b'
    assert [c['name'] for c in m['cameras']] == [f'{k}_{j}' for k in RIG for j in (0, 1)]
    assert len(jpegs) == N and all(len(row) == 8 for row in jpegs)
    return m, jpegs, digest(manifest), digest(inputs)


def select(here):
    isolate()
    rig = camera()
    maps, _ = geometry(rig, 2)
    _, index, _, _ = setup(rig)
    manifest, jpegs, bank_hash, inputs = bank(here)
    origin, dest, report = here/'prepared', here/'input', here/'selection'
    info = meta(here/'conditions.json')
    assert info['camera'] == digest(CAM/'streams.json')
    assert info['masks'] == digest(origin/'masks.npz')
    with np.load(origin/'masks.npz') as data:
        alpha = np.unpackbits(data['alpha']).reshape(data['shape']).view(bool)
    dynamic = np.zeros_like(alpha)
    (dest/'frames_pc').mkdir()
    shutil.copyfile(origin/'camera_pose.npz', dest/'camera_pose.npz')
    inspection = Video(report/'motion_check.mp4', 1664, 480)
    counts = []
    for t, row in enumerate(info['frames']):
        fg = track.masks(t, maps, index, manifest, jpegs)
        path = file_at(here/'provenance', t)
        assert digest(path) == row['record']
        with np.load(path) as rec:
            owner, age, z = rec['owner'], rec['age'], rec['z']
        np.testing.assert_array_equal(alpha[t], owner >= 0)
        eligible = alpha[t] & (age == 0) & (z > 0)
        dynamic[t, eligible] = fg.ravel()[owner[eligible]]
        counts.append(int(dynamic[t].sum()))
        name = f'frames_pc/{t:04d}.png'
        shutil.copyfile(origin/name, dest/name)
        assert digest(dest/name) == row['rgb']
        im = cv.imread(str(dest/name))
        overlay = im//2
        overlay[dynamic[t]] = (38, 236, 255)
        inspection.write(np.hstack([im, overlay]))
    masks = dest/'masks.npz'
    np.savez_compressed(masks, alpha=np.packbits(alpha), dynamic=np.packbits(dynamic), shape=alpha.shape)
    save(report/'selected.json', dict(conditions=digest(here/'conditions.json'), script=digest(Path(__file__)),
         bank=bank_hash, inputs=inputs, source=manifest['source'], weights=manifest['weights'],
         method='GMOS-S', lookahead=2, moving=counts, masks=digest(masks), inspection=inspection.finish()))
    print(here.name, 'GMOS-S', sum(counts), 'pixels', sum(c > 0 for c in counts), 'nonempty frames')


if __name__ == '__main__':
    select(Path(sys.argv[1]))
