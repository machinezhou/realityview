"""Apply a fixed spatial test to the previous AV2 clip. No future velocity or evaluation data."""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

from paired_common import ROOT,N,digest,meta,save
from paired_volume import sweep
from motion_project import read_masks, load_black_car, layer, unproject, project, composite
from av2_control import sources, vision, images, cameras

BASE=ROOT/'runs/av2_time4'
MASK=ROOT/'runs/av2_masks'
CASE=ROOT/'runs/paired_av2'


def inputs():
    info=meta(MASK/'mask_manifest.json')
    assert info['inputs']==digest(BASE/'inputs.json')
    old=meta(BASE/'C/stats.json')
    alpha,ego=read_masks(BASE/'C')
    p=dict(np.load(BASE/'poses.npz'))
    mounts,k=p['follow'],p['k']
    cams=p['ego'] @ mounts
    asset=ROOT/'data/models/dr_mesh/sedan.glb'
    assert digest(asset)==old['mesh']
    car=load_black_car(asset)
    car[0][:,0]+=mounts[0,3]+10
    mesh=layer(car,mounts,k[[0,1,0,1],[0,1,2,2]],-.36)
    maps=sources(BASE)
    y,x=np.mgrid[:480,:832]
    dirs=np.stack([x,y,np.ones_like(x)],-1).astype('f') @ np.linalg.inv(k).T @ mounts[:3,:3].T
    CASE.mkdir()
    (CASE/'candidates').mkdir()
    arms=['moving','guard','guess']
    data={}
    for arm in arms:
        d=CASE/arm
        (d/'frames_pc').mkdir(parents=True)
        (d/'camera_pose.npz').symlink_to(BASE/'C/camera_pose.npz')
        data[arm]=dict(alpha=[],dynamic=[],rgb=[])
    records=[]
    for t in range(N):
        z,valid,intr=vision(BASE,t,maps)
        src=dict(depth=z,valid=valid,moving=np.zeros_like(valid),intrinsics=intr,stats=[],
                 camera_to_world=p['views'][t])
        xyz,rgb,keep=unproject(src,images(BASE,t,maps),filter_flying_points=True)
        masks=[]
        for c,item in enumerate(info['cameras']):
            path=MASK/f"frame/{item['name']}/{t:05d}.png"
            assert digest(path)==item['masks'][t]['sha256']
            with Image.open(path) as im:
                masks.append(cameras.remap_mask(np.array(im)*255,maps[c],z.shape[1:]))
        motion=np.stack(masks)
        pc,_=project({t:(xyz[keep],rgb[keep],motion[keep])},t,cams[t],k,coverage_warping=False)
        color,ok,dyn=composite(pc,mesh)
        file=BASE/f'C/frames_pc/{t:04d}.png'
        assert digest(file)==old['rows'][t]['sha256']
        assert np.array_equal(ok,alpha[t]) and np.array_equal(color,cv2.imread(str(file))[:,:,::-1])
        assert not (ego[t]&~dyn).any()
        # One pinhole per physical centre. Duplicate the index for the two-slot selector.
        matrix=intr.copy()
        matrix[:,:2,2]+=.5
        proj=matrix @ (np.linalg.inv(p['views'][t]) @ p['ego'][t])[:,:3]
        lookup=np.arange(z.size,dtype=np.int32).reshape(z.shape)
        lookup[~valid]=-1
        first,idx=sweep(dirs.astype('f'),mounts[:3,3].astype('f'),pc[1],dyn,
                        *[np.repeat(a,2,axis=0) for a in [proj.astype('f'),np.where(valid,z,0),motion,lookup]],-.36)
        candidate=idx>=0
        assert not np.any(candidate&dyn)
        candidate_file=CASE/f'candidates/{t:03d}.npz'
        np.savez_compressed(candidate_file,z=first,idx=idx)
        records.append(dict(t=t,sha256=digest(candidate_file),added=int(candidate.sum()),
                            removed=int((ok&candidate).sum()),motion=int((dyn&~ego[t]).sum())))
        for arm in arms:
            path=CASE/arm/f'frames_pc/{t:04d}.png'
            seen,moving=ok.copy(),dyn.copy()
            if arm=='moving':
                path.symlink_to(file)
            else:
                bgr=color[:,:,::-1].copy()
                if arm=='guard':
                    bgr[candidate]=0
                    seen[candidate]=False
                else:
                    bgr[candidate]=rgb.reshape(-1,3)[idx[candidate]][:,::-1]
                    moving[candidate]=True
                    seen[candidate]=True
                assert cv2.imwrite(str(path),bgr,[cv2.IMWRITE_PNG_COMPRESSION,2])
            data[arm]['alpha'].append(seen)
            data[arm]['dynamic'].append(moving)
            data[arm]['rgb'].append(digest(path))
    for key,record in data.items():
        folder=CASE/key
        np.savez_compressed(folder/'masks.npz',shape=np.shape(record['alpha']),
                    alpha=np.packbits(record['alpha']),dynamic=np.packbits(record['dynamic']))
        save(folder/'log.json',dict(hashes=record['rgb'],masks=digest(folder/'masks.npz'),
                                    camera=digest(folder/'camera_pose.npz')))
    save(CASE/'trace.json',dict(sha256=digest(Path(__file__)),source=info['inputs'],records=records))
    print('all / truck interval',sum(r['added'] for r in records),sum(r['added'] for r in records[49:57]))


if __name__=='__main__':
    inputs()
