"""Allowlist the four lossless video streams and static calibration. No scene trajectories."""
from pathlib import Path
import shutil
import subprocess
import numpy as np
from paired_common import ROOT, N, RIG, SIZE, HALF, FC, pose, k_matrix, digest, save, meta

def pack():
    used=int(subprocess.check_output(['du','-sB1',str(ROOT)]).split()[0])
    estimate=6_000_000_000
    assert used+estimate<meta(ROOT/'work/configs/resource_limits.json')['project_disk_bytes']
    assert shutil.disk_usage(ROOT).free>estimate
    root=ROOT/'runs/vision01'
    root.mkdir()
    base=root/'runs/camera'
    (base/'lenses').mkdir(parents=True)
    for sub in ('work/tmp','.cache/drhome/inference/prompt','runs/cache'):
        (root/sub).mkdir(parents=True)
    # Only the static sensor specifications, no world poses or actor traces.
    sensors=meta(ROOT/'runs/paired_exposure/rgb/sensors.json')
    mounts=np.stack([pose(sensors[name+'_forward']) for name in RIG])
    mid=sensors['mid']
    np.savez(base/'rig.npz',mounts=mounts,mid=pose(mid),mid_k=k_matrix(*mid['wh'],mid['fov']))
    src=ROOT/'runs/paired_study'
    ref=meta(src/'inputs.json')
    assert ref['order']==list(RIG) and ref['half_angle']==HALF and ref['lens_size']==SIZE
    frames=[]
    for t in range(N):
        name=f'lenses/{t:03d}.npy'
        shutil.copyfile(src/name,base/name)
        frames.append(digest(base/name))
        assert frames[-1]==ref['frames'][t]
    save(base/'streams.json',dict(frame_count=N,order=list(RIG),fps=10,half_angle=HALF,
        lens_size=SIZE,focal=FC,frames=frames,rig=digest(base/'rig.npz'),
        # Specified mounting heights above the vehicle base plane.
        heights_m=[.85,.85,1.15,1.15]))
    # GMOS-S consumes only RGB JPEGs. Require independent reproduction of all JPEG hashes.
    cache=root/'runs/cache'
    masks=ROOT/'runs/paired_masks_tangent'
    md=meta(masks/'mask_manifest.json')
    prev=src/'motion_tangent/inputs.json'
    assert md.pop('inputs')==digest(prev)
    hashes=[r['sha256'] for r in meta(prev)['frames']]
    save(cache/'rgb.json',hashes)
    save(cache/'mask_info.json',md)
    shutil.copytree(masks/'frame',cache/'frame')
    for f in (ROOT/'.cache/drhome/inference/prompt').glob('*.safetensors'):
        if digest(f)=='381acfe770e759184acfbe08486b4ff44361b6df49bf46a7698a63358bf950d5':
            shutil.copyfile(f,root/'.cache/drhome/inference/prompt'/f.name)
    print('inputs',len(frames),'bytes before',used,'reserved',estimate,'rig',digest(base/'rig.npz'))

if __name__=='__main__':
    pack()
