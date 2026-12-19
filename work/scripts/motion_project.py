"""Frozen AV2 depth. M changes only motion conditioning, H/U add masked/unmasked history."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from av2_control import ROOT, cameras, sources, vision, images, sha, height_prior
sys.path.append(str(ROOT/'.conda/envs/driverender/lib/python3.12/site-packages'))
from realityview.render import (composite, project, unproject, eligible_holes, fill_static)
from realityview.vehicle import load_black_car, layer

BASE=ROOT/'runs/av2_continuity'
HISTORY=10
ARMS='MHU'


def read_masks(path):
    with np.load(path/'masks.npz') as packed:
        return [np.unpackbits(packed[key]).reshape(packed['shape']).astype(bool) for key in ('alpha','dynamic')]


def assemble(base, masks, info, maps, poses, t):
    z,good,k=vision(base,t,maps)
    z,height=height_prior(z,good,k,poses['views'][t],poses['ego'][t],-.36)
    data=dict(depth=z,valid=good,moving=np.zeros_like(good),intrinsics=k,stats=[],
              camera_to_world=poses['views'][t])
    # Fix the original support filter. Introduce the new labels AFTER selecting points.
    xyz,rgb,keep=unproject(data,images(base,t,maps),filter_flying_points=True)
    motion=[]
    for i,cam in enumerate(info['cameras']):
        p=masks/f"frame/{cam['name']}/{t:05d}.png"
        assert sha(p)==cam['masks'][t]['sha256']
        with Image.open(p) as im:
            assert im.mode=='P' and tuple(im.size)==tuple(maps[i]['raw_size'])
            moving=cameras.remap_mask(np.array(im)*255,maps[i],z.shape[1:])
        motion.append(moving)
    return (xyz[keep],rgb[keep],np.stack(motion)[keep]),height


def history(current, clouds, t, target, k, safe):
    # Same ordering and fragments as realityview.render.project, retaining source ages.
    rgb,depth,seen,motion=current
    eligible=eligible_holes(seen,1024,9)
    owner=np.full(seen.shape,-2,dtype=np.int16)
    owner[eligible]=-1
    owner[seen]=t
    view=np.linalg.inv(target).astype('f')
    rgb,depth=rgb.copy(),depth.copy()
    for j in range(t-1,max(-1,t-HISTORY-1),-1):
        xyz,colors,mask=clouds[j]
        fill_static(xyz,colors,mask if safe else np.zeros_like(mask),view,k,j,owner,rgb,depth)
    valid=owner>=0
    age=np.where(valid,t-owner,255).astype('uint8')
    assert np.all(age[seen]==0)
    return (rgb,depth,valid,motion),age


def run(masks,out,base=BASE):
    assert base.resolve().parent==ROOT/'runs'
    assert out.resolve().parent in (ROOT/'runs',base.resolve())
    info=json.loads((masks/'mask_manifest.json').read_text())
    inputs=json.loads((base/'inputs.json').read_text())
    assert info['inputs']==sha(base/'inputs.json') and inputs['camera_order']==[c['name'] for c in info['cameras']]
    old=json.loads((base/'E/stats.json').read_text())
    ref_alpha,ref_ego=read_masks(base/'E')
    poses=dict(np.load(base/'poses.npz'))
    maps=sources(base)
    k,mount=poses['k'],poses['follow']
    cams=poses['ego']@mount
    mesh=ROOT/'data/models/dr_mesh/sedan.glb'
    assert sha(mesh)==old['mesh']
    car=load_black_car(mesh)
    car[0][:,0]+=mount[0,3]+10
    vehicle=layer(car,mount,k[[0,1,0,1],[0,1,2,2]],-.36)
    out.mkdir()
    holes={}
    rows=[]
    clouds={}
    for arm in ARMS:
        dest=out/arm
        (dest/'frames_pc').mkdir(parents=True)
        (dest/'camera_pose.npz').symlink_to((base/'E/camera_pose.npz').resolve())
        holes[arm]=dict(alpha=[],dynamic=[],age=[])
    for t in range(len(cams)):
        clouds.pop(t-HISTORY-1,None)
        clouds[t],scale=assemble(base,masks,info,maps,poses,t)
        assert abs(scale['multiplier']-old['rows'][t]['height']['multiplier'])<1.e-6
        pc,_=project(clouds,t,cams[t],k,coverage_warping=False)
        src=base/f'E/frames_pc/{t:04d}.png'
        assert sha(src)==old['rows'][t]['sha256']
        ref=cv2.imread(str(src))[:,:,::-1]
        row=dict(t=t,points=len(clouds[t][0]),moving_points=int(clouds[t][2].sum()))
        for arm in ARMS:
            path=out/arm/f'frames_pc/{t:04d}.png'
            if arm=='M':
                scene=pc
                age=np.where(pc[2],0,255).astype('uint8')
            else:
                scene,age=history(pc,clouds,t,cams[t],k,arm=='H')
                if arm=='H' and t in (0,15,40,78,100):
                    check,_=project(clouds,t,cams[t],k,coverage_warping=True,history_frames=HISTORY)
                    for left,right in zip(scene,check):
                        np.testing.assert_array_equal(left,right)
            rgb,alpha,dynamic=composite(scene,vehicle)
            age[ref_ego[t]]=0
            assert np.array_equal(alpha,age!=255)
            assert not (ref_alpha[t]&~alpha).any()
            # A newly filled background may shine through the antialiased ego edge.
            # Restore only those edge pixels so that every baseline observation stays fixed.
            changed=ref_alpha[t] & np.any(rgb!=ref,axis=2)
            if changed.any():
                assert arm!='M' and np.all(ref_ego[t][changed])
                assert np.all((vehicle[1][changed]>0)&(vehicle[1][changed]<1))
                rgb[changed]=ref[changed]
            assert np.array_equal(rgb[ref_alpha[t]],ref[ref_alpha[t]])
            if arm=='M':
                assert np.array_equal(alpha,ref_alpha[t]) and np.array_equal(rgb,ref)
                assert not (ref_ego[t]&~dynamic).any()
                path.symlink_to(src.resolve())
                current_motion=dynamic
            else:
                assert np.array_equal(current_motion,dynamic)
                assert cv2.imwrite(str(path),rgb[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,3])
            for key,m in [('alpha',alpha),('dynamic',dynamic),('age',age)]:
                holes[arm][key].append(m)
            row[arm]=dict(locked_edge=int(changed.sum()),off_ego=float(alpha[~ref_ego[t]].mean()),new=int((alpha&~ref_alpha[t]).sum()),
                          moving_px=int((dynamic&~ref_ego[t]).sum()),sha256=sha(path),
                          age_counts=np.bincount(age[alpha],minlength=HISTORY+1).tolist())
            if arm=='H':masked=rgb
            if arm=='U':
                row['affected']=int(np.any(masked!=rgb,axis=2).sum())
        rows.append(row)
    for arm,streams in holes.items():
        np.savez_compressed(out/arm/'masks.npz',shape=np.shape(streams['alpha']),
                            alpha=np.packbits(streams['alpha']),dynamic=np.packbits(streams['dynamic']))
        np.savez_compressed(out/arm/'age.npz',frames=np.stack(streams['age']))
    result={arm:dict(coverage=float(np.mean([row[arm]['off_ego'] for row in rows])),
                     new=float(np.mean([row[arm]['new'] for row in rows])),
                     age_histogram=np.sum([row[arm]['age_counts'] for row in rows],axis=0).tolist()) for arm in ARMS}
    result.update(affected=int(sum(row['affected'] for row in rows)),
                  dynamic=sum(row['M']['moving_px'] for row in rows))
    print(result)
    with (out/'projection.json').open('x') as f:
        json.dump(dict(history=HISTORY,source=info['source'],manifest=sha(masks/'mask_manifest.json'),
                       summary=result,rows=rows),f,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('masks',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.masks,args.output)
