"""B uses the recorded simulator source-depth replay and A's fixed motion channel."""
from pathlib import Path
import shutil
import sys
from common import BASE, CAM, ROOT, N, cv, np, camera, digest, file_at, frame, isolate, meta, save, verify
from paired_common import Video, verify_video
from phase3.prepare import replay, cameras, OLD, HW, STUDY, setup_view
from driverender.dataset import inspect_input, load_sample


def main(here):
    isolate()
    route = here.name
    old = ROOT/'runs/phase3_8m'/route
    gate = meta(here.parent/'baseline.json')
    assert gate['status'] == 'PASS' and CAM == ROOT/'runs/camera'
    assert not any((ROOT/'runs'/k).exists() for k in ['night01','space01','transfer01','transfer01_turn'])
    manifest = ROOT/'reports/phase3/native.json'
    controls = ROOT/'runs/depthswap/verified.json'
    assert digest(manifest) == gate['native'] and digest(controls) == gate['depthswap']
    a = meta(manifest)['routes'][route]
    prior = meta(controls)['routes'][route]
    data = meta(BASE/'inputs.json')
    assert data['reference'] == meta(BASE.parent/'hashes.json') and len(data['reference']) == N
    assert data['lookahead'] == prior['lookahead'] == 0 and data['window_s'] == prior['time_window'] == 5
    assert data['max_m'] == 120
    rig = camera()
    assert digest(CAM/'streams.json') == a['stream'] == data['camera'] == prior['camera']
    pos = STUDY/'native5/pose.npy'
    assert digest(pos) == a['visual_pose'] == data['pose'] == prior['pose']
    assert meta(pos.parent/'frozen.json')['origin'] == a['source_manifests']['study/native5/frozen.json']
    assert prior['left'] == a['check']['replay']
    assert prior['right'] == verify_video(controls.parent/f'{route}_depth_only_right.mp4')
    assert digest(BASE/'lateral/frozen.json') == prior['source_owners'][str(BASE.relative_to(ROOT))]
    delta = verify(BASE/'lateral')
    assert delta['compact'] == 2 and delta['lookahead'] == 0 and delta['prior'] == digest(BASE/'clean/frozen.json')
    view = setup_view(rig,8)
    for layer in (*OLD,'road_checked'):
        verify(STUDY/layer)
    roads = verify(STUDY/'roadview')
    np.testing.assert_array_equal(roads['targets'][0],view)
    lut = STUDY/'env_cal/lut.npz'
    assert digest(lut) == a['source_manifests']['study/env_cal/lut.npz']
    vec = np.load(lut)['vec']
    cams,intr = cameras(rig,view,np.load(pos))
    src = here/'input'
    (src/'frames_pc').mkdir(parents=True)
    (here/'provenance').mkdir()
    (here/'check').mkdir()
    shutil.copyfile(old/'input/camera_pose.npz',src/'camera_pose.npz')
    assert digest(src/'camera_pose.npz') == a['cameras']
    with np.load(src/'camera_pose.npz') as p:
        np.testing.assert_array_equal(p['cam_c2w_world'],cams)
        np.testing.assert_array_equal(p['intrinsics'],intr)
    assert digest(old/'input/masks.npz') == a['masks']
    with np.load(old/'input/masks.npz') as m:
        packed = m['dynamic']
        dyn = np.unpackbits(packed).reshape(m['shape']).astype(bool)
    assert int(dyn.sum()) == a['check']['moving']
    raw = np.stack([frame(t).reshape(-1,3) for t in range(N)])
    alpha = np.zeros((N,*HW),bool)
    video = Video(here/'replay.mp4',832,480)
    rows = []
    for t in range(N):
        d = BASE/f'distance/{t:03d}.npy'
        assert digest(d) == roads['source_range'][t]
        im,key,age,z = replay(t,rig,view,vec,raw,np.load(d))
        alpha[t] = key >= 0
        png, rec = src/f'frames_pc/{t:04d}.png', file_at(here/'provenance',t)
        assert cv.imwrite(str(png),im,[cv.IMWRITE_PNG_COMPRESSION,2])
        np.testing.assert_array_equal(cv.imread(str(png)),im)
        np.savez_compressed(rec,owner=key,age=age,z=z)
        video.write(im)
        rows.append(dict(t=t,pts_ms=t*100,rgb=digest(png),record=digest(rec),
                         moving=int(dyn[t].sum()),supported=int(alpha[t].sum()),
                         moving_empty=int((dyn[t]&~alpha[t]).sum()),
                         moving_old_or_no_z=int((dyn[t]&alpha[t]&((age>0)|(z<=0))).sum())))
    del raw
    assert video.finish() == prior['right']
    assert int((~alpha).sum()) == prior['missing'][1]
    np.savez_compressed(src/'masks.npz',alpha=np.packbits(alpha),dynamic=packed,shape=alpha.shape)
    info = inspect_input(src)
    assert info['meta']['type'] == 'realityview' and info['num_frames'] == N
    assert info['prompt'] == a['check']['prompt']
    sample = load_sample(info)
    assert sample['history_video'] is sample['source_cam_c2w'] is None
    np.testing.assert_array_equal(sample['point_cloud_alpha_mask'],alpha)
    np.testing.assert_array_equal(sample['point_cloud_motion_mask'],dyn)
    np.testing.assert_array_equal(sample['target_intrinsics'],intr)
    np.testing.assert_array_equal(sample['target_cam_c2w'],(np.linalg.inv(cams[0])@cams).astype('f'))
    files = [src/'camera_pose.npz',src/'masks.npz']
    for t in range(N):
        p = src/f'frames_pc/{t:04d}.png'
        files.append(p)
        np.testing.assert_array_equal(np.asarray(sample['point_cloud_video'][t]),cv.imread(str(p))[:,:,::-1])
    assert set(files) == {p for p in src.rglob('*') if p.is_file()}
    assert not any(p.is_symlink() for p in src.rglob('*'))
    listing = here/'check/sha256.txt'
    with listing.open('x') as f:
        for p in files:
            print(digest(p),p.relative_to(ROOT),sep='  ',file=f)
    save(here/'conditions.json',dict(route=route,source=str(BASE.relative_to(ROOT)),frames=rows,
        camera=data['camera'],pose=data['pose'],view=view.tolist(),raster_k=rig['mid_k'].tolist(),
        camera_pose=a['cameras'],A_masks=a['masks'],masks=digest(src/'masks.npz'),replay=prior['right'],
        simulator_source_depth=True,source_manifest=digest(BASE/'inputs.json'),control=prior))
    check = dict(status='PASS',route=route,frames=N,replay=prior['right'],prompt=info['prompt'],
        conditions=digest(here/'conditions.json'),input_list=digest(listing),script=digest(Path(__file__)),
        alpha_mean=float(alpha.mean()),dynamic_mean=float(dyn.mean()),moving=int(dyn.sum()),
        moving_empty=sum(r['moving_empty'] for r in rows),
        moving_old_or_no_z=sum(r['moving_old_or_no_z'] for r in rows))
    save(here/'check/pass.json',check)
    print(route,check)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
