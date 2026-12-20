"""Match the RGB-only GMOS-S cache to the freshly resampled streams by content."""
import shutil
from paired_common import OUT, ROOT, N, meta, save, digest
from paired_motion import prepare

def verify():
    cache=ROOT/'runs/cache'
    dest=ROOT/'runs/paired_masks_tangent'
    manifest=OUT/'motion_tangent/inputs.json'
    if not manifest.exists():
        prepare('tangent')
    rgb=meta(manifest)
    old=meta(cache/'mask_info.json')
    assert rgb['camera_order']==[c['name'] for c in old['cameras']]
    assert len(rgb['frames'])==N and len(old['cameras'])==8
    assert [r['sha256'] for r in rgb['frames']]==meta(cache/'rgb.json')
    assert old['script']==digest(ROOT/'work/scripts/motion_gmos.py')
    for stream in old['cameras']:
        assert len(stream['masks'])==N
        for t,target in enumerate(stream['masks']):
            assert digest(cache/f"frame/{stream['name']}/{t:05d}.png")==target['sha256']
    dest.mkdir()
    (dest/'frame').symlink_to(cache/'frame')
    save(dest/'mask_manifest.json',dict(**old,inputs=digest(manifest),rgb_only_cache=True))
    print('PASS',N*len(old['cameras']),'JPEGs, masks; cache only, no pose-dependent features')


if __name__=='__main__':
    verify()
