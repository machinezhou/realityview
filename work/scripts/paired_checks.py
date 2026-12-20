"""Small analytic regressions plus a read-only check of the three final generation inputs."""
from pathlib import Path

import cv2
import numpy as np

from paired_common import OUT, N, SIZE, pose, rays, pixels, decode_id, decode_z, digest, meta, save
from paired_depth import geometry
from paired_environment import correspond
from paired_history import read
from paired_project import raster
from paired_temporal import cameras
from paired_volume import query


def coordinates():
    np.testing.assert_allclose(pose({'local':np.eye(4)})[:3,:3] @ np.eye(3),
                               [[0,0,1],[-1,0,0],[0,-1,0]])
    vectors, valid = rays()
    y,x = np.where(valid)
    assert np.any(vectors[valid,2]<0)  # beyond the pinhole hemisphere
    np.testing.assert_allclose(np.linalg.norm(vectors[valid], axis=1), 1., atol=1e-6)
    delta = np.max(abs(pixels(vectors[valid])-np.column_stack((x,y))))
    assert delta < .0002
    bgr = np.array([[[12,34,56]]], np.uint8)
    idx, cat = decode_id(bgr)
    assert idx.item()==12*256+34 and cat.item()==56
    np.testing.assert_allclose(decode_z(bgr), ((12*256+34)*256+56)*1000/16777215, rtol=1e-6)
    rig = dict(np.load(OUT/'poses.npz'))
    maps, ext = geometry(rig, 2)
    assert len(maps)==8
    for j, view in enumerate(maps):
        np.testing.assert_allclose(ext[j,:3,3], rig['mounts'][j//2,:3,3])
        np.testing.assert_allclose(np.linalg.det(ext[j,:3,:3]), 1, atol=1e-6)
        assert view['c']==j//2
        assert np.all((view['uv'][view['valid']]>=0) & (view['uv'][view['valid']]<SIZE))
    return float(delta)


def occlusion():
    k = np.array([[100,0,200.5],[0,100,120.5],[0,0,1]], dtype='f')
    m = np.tile(np.c_[k, np.zeros(3)], (8,1,1))
    shape = (8,294,504)
    depth = np.zeros(shape, dtype='f')
    mask = np.zeros(shape, bool)
    lookup = np.full(shape, -1, np.int32)
    depth[0,120,200], lookup[0,120,200], mask[0,120,200] = 5, 0, True
    for z, expected in [(-1,-1),(2,-1),(4.9,0),(5,0),(7.1,0),(7.3,-1)]:
        assert query(0,0.,0.,float(z),m,depth,mask,lookup)==expected
    assert cameras(0.,0.,5.,m,depth,mask,lookup)==0
    # A valid, nearer surface hides the point and cannot veto it.
    depth[2,120,200], lookup[2,120,200] = 2, 200
    assert cameras(0.,0.,5.,m,depth,mask,lookup)==0
    # A visible farther background gives evidence that the point is in free space.
    depth[2,120,200] = 8
    assert cameras(0.,0.,5.,m,depth,mask,lookup)==-2
    lookup[2,120,200] = -1
    assert cameras(0.,0.,5.,m,depth,mask,lookup)==0
    # The winner of projection should not depend on the order of source pixels.
    for distances in ([3,6,0],[6,3,0]):
        buf = np.full((480,832), np.inf, 'f')
        owners = np.full(buf.shape, -1, np.int32)
        d = np.array(distances, 'f')
        raster(np.zeros(3, np.int16), np.tile(np.array([0.,0.,1.],'f'),(3,1)), np.zeros((1,3),'f'),
               d, d.astype('int32')+100, k, buf, owners)
        hit = owners>=0
        assert hit.sum()==4 and np.all(owners[hit]==103) and np.all(buf[hit]==3)


def motion():
    k = np.array([[100.,0,415.5],[0,100.,239.5],[0,0,1]], 'f')
    y,x = np.mgrid[:480,:832].astype('f')
    grid = np.stack([x,y,np.ones_like(x)], -1) @ np.linalg.inv(k).T
    plane = dict(z=np.full(x.shape,10.,'f'), valid=np.ones_like(x,bool),
                 id=np.ones_like(x,'uint16'), **{'class':np.ones_like(x,'uint8')})
    other = {key:value.copy() for key,value in plane.items()}
    relative = np.eye(4, dtype='f')
    relative[0,3] = 1.
    xy, valid = correspond(plane, other, relative, grid, k)
    assert valid[240,400]
    np.testing.assert_allclose(xy[240,400], [410,240], atol=.0001)
    other['z'][240,410] = 9
    other['id'][240,411] = 2
    _, valid = correspond(plane, other, relative, grid, k)
    assert not valid[240,400] and not valid[240,401] and valid[240,402]


def isolate():
    paths = ['mid_moving', 'mid_estimated_guard', 'mid_estimated_guess']
    assert len({digest(OUT/name/'camera_pose.npz') for name in paths})==1
    (alpha,dyn),(keep,guard),(fill,prompt) = [read(name) for name in paths]
    trace = meta(OUT/'volume_estimated/summary.json')
    count = 0
    for t in range(N):
        file = OUT/f'volume_estimated/{t:03d}.npz'
        assert digest(file)==trace['rows'][t]['sha256']
        with np.load(file) as raw:
            indexes = raw['idx']
        possible = indexes>=0
        count += int(possible.sum())
        assert not np.any(dyn[t]&possible)
        assert np.array_equal(keep[t], alpha[t]&~possible) and np.array_equal(guard[t],dyn[t])
        assert np.array_equal(fill[t], alpha[t]|possible) and np.array_equal(prompt[t],dyn[t]|possible)
        rgb, empty, cue = [cv2.imread(str(OUT/name/f'frames_pc/{t:04d}.png')) for name in paths]
        assert np.array_equal(empty[~possible],rgb[~possible]) and not empty[possible].any()
        assert np.array_equal(cue[~possible],rgb[~possible])
        lens = np.load(OUT/f'lenses/{t:03d}.npy').reshape(-1,3)
        assert np.array_equal(cue[possible], lens[indexes[possible]])
    return count


if __name__ == '__main__':
    error = coordinates()
    occlusion()
    motion()
    count = isolate()
    save(OUT/'invariants.json', dict(script=digest(Path(__file__)), max_pixel_error=error,
                                    frames=N, candidate_count=count, status='PASS'))
    print('PASS', error, N, count)
