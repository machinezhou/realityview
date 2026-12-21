"""Copy frozen A and B conditions. Leave geometry, color, alpha and camera intact."""
import hashlib
from pathlib import Path
import shutil

import numpy as np
from paired_common import ROOT, N, meta, save, digest
from driverender.dataset import inspect_input, load_sample


def prepare(group,route,source,check):
    dst = ROOT/'runs'/('phase3_'+group)/route
    src = ROOT/'runs'/source/route
    assert not dst.exists()
    assert digest(src/'check/sha256.txt') == check['input_list']
    files = {Path(line[66:]).relative_to(src.relative_to(ROOT)/'input'):line[:64]
             for line in (src/'check/sha256.txt').read_text().splitlines()}
    assert len(files) == 103 and all(digest(src/'input'/p)==h for p,h in files.items())
    (dst/'check').mkdir(parents=True)
    out = dst/'input'
    (out/'frames_pc').mkdir(parents=True)
    for p,h in files.items():
        if p.name != 'masks.npz':
            shutil.copyfile(src/'input'/p,out/p)
            assert digest(out/p)==h
    with np.load(src/'input/masks.npz') as m:
        assert set(m.files)=={'shape','alpha','dynamic'}
        alpha,dyn,shape = m['alpha'],m['dynamic'],m['shape']
        assert list(shape)==[N,480,832]
        np.savez_compressed(out/'masks.npz',alpha=alpha,dynamic=np.zeros_like(dyn),shape=shape)
    with np.load(out/'masks.npz') as m:
        assert not m['dynamic'].any() and m['dynamic'].dtype==dyn.dtype and m['dynamic'].shape==dyn.shape
        for k,v in [('shape',shape),('alpha',alpha)]:
            assert v.dtype==m[k].dtype and v.tobytes()==m[k].tobytes()
    orig,new = (inspect_input(p) for p in (src/'input',out))
    assert orig['prompt']==new['prompt']==check['prompt']
    assert orig['meta']['type']==new['meta']['type']=='realityview'
    assert orig['num_frames']==new['num_frames']==N
    a,b = load_sample(orig),load_sample(new)
    assert b['history_video'] is b['source_cam_c2w'] is None
    for k in ('target_cam_c2w','target_intrinsics','point_cloud_alpha_mask'):
        np.testing.assert_array_equal(a[k],b[k])
    np.testing.assert_array_equal(b['point_cloud_alpha_mask'],np.unpackbits(alpha).reshape(shape))
    old=a['point_cloud_motion_mask']
    np.testing.assert_array_equal(old,np.unpackbits(dyn).reshape(shape))
    assert int(old.sum())==check['moving']>0 and not b['point_cloud_motion_mask'].any()
    for t in range(N):
        np.testing.assert_array_equal(np.asarray(a['point_cloud_video'][t]),np.asarray(b['point_cloud_video'][t]))
    assert set(files)=={p.relative_to(out) for p in out.rglob('*') if p.is_file()}
    listing=dst/'check/sha256.txt'
    with listing.open('x') as f:
        for p in files:
            print(digest(out/p),(out/p).relative_to(ROOT),sep='  ',file=f)
    rec=dict(status='PASS',route=route,group=group,source=source,frames=N,parent_list=check['input_list'],
             input_list=digest(listing),script=digest(Path(__file__)),camera=digest(out/'camera_pose.npz'),
             masks=digest(out/'masks.npz'),alpha=hashlib.sha256(alpha).hexdigest(),
             motion_parent=hashlib.sha256(dyn).hexdigest(),moving_removed=int(old.sum()),
             marked_frames=int(old.any(axis=(1,2)).sum()),dynamic_mean=0.,
             alpha_mean=float(b['point_cloud_alpha_mask'].mean()),matching_png=N)
    save(dst/'check/pass.json',rec)
    print(group,route,'PASS',rec['moving_removed'],rec['marked_frames'],flush=True)
    return rec


def main():
    base=ROOT/'runs/phase3_C'
    gate=meta(base/'baseline.json')
    assert gate['status']=='PASS'
    assert not any((ROOT/p).exists() for p in ('private','runs/space01','runs/transfer01','data/models'))
    records={}
    for route in ('straight','turn'):
        rec={}
        for tag,key,name,source in [('C1','native','native','phase3_8m'),('C2','B','depth_b','phase3_B')]:
            path=ROOT/f'reports/phase3/{name}.json'
            assert digest(path)==gate[key]
            rec[tag]=prepare(tag,route,source,meta(path)['routes'][route]['check'])
        for k in ('motion_parent','camera','moving_removed'):
            assert rec['C1'][k]==rec['C2'][k]
        assert rec['C1']['alpha']!=rec['C2']['alpha']
        records[route]=rec
    save(base/'inputs.json',dict(baseline=digest(base/'baseline.json'),routes=records))


if __name__=='__main__':
    main()
