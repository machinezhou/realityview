"""One preselected condition ablation. No boxes or range measurements in this path."""
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from av2_control import sha


def red(image):
    b,g,r = cv2.split(image.astype('int16'))
    y,x = np.ogrid[:480,:832]
    return (r>85)&(2*r>3*g)&(5*r>6*b)&(x>=180)&(x<600)&(y>=145)&(y<385)


def remove_support(root):
    source = root/'E'
    dest = root/'missing'
    assert (root/'F/video.json').is_file()
    dest.mkdir()
    (dest/'frames_pc').mkdir()
    (dest/'camera_pose.npz').symlink_to((source/'camera_pose.npz').resolve())
    masks = np.load(source/'masks.npz')
    shape = tuple(masks['shape'])
    assert shape==(37,480,832)
    alpha, ego = (np.unpackbits(masks[k]).reshape(shape) for k in ['alpha','dynamic'])
    log = []
    for t in range(len(alpha)):
        png = source/'frames_pc'/f'{t:04d}.png'
        path = dest/'frames_pc'/png.name
        original = cv2.imread(str(png))
        rgb = original.copy()
        if t<17:
            path.symlink_to(png.resolve())
        else:
            seed = (red(original)&(alpha[t]>0)&(ego[t]==0)).astype('uint8')
            region = cv2.dilate(seed,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(39,39)))>0
            hide = region & (ego[t]==0)
            rgb[hide] = 0
            alpha[t,hide] = 0
            assert cv2.imwrite(str(path),rgb)
        log.append(dict(t=t,red_before=int(red(original).sum()),red_after=int(red(rgb).sum()),
                        changed_pixels=int(np.any(original!=rgb,axis=2).sum()),sha256=sha(path)))
    np.savez_compressed(dest/'masks.npz',alpha=np.packbits(alpha),dynamic=masks['dynamic'],shape=shape)
    with (dest/'inputs.json').open('x') as f:
        json.dump(log,f,indent=2)


def compare(root):
    files = [next((root/p).glob('*/generated.mp4')) for p in ['F','masked']]
    metadata = [json.loads((root/p/'measurements.json').read_text()) for p in ['F','masked']]
    for key in ['seed','prompt_sha256','weights','result','source','script_sha256']:
        assert metadata[0][key]==metadata[1][key]
    videos = [cv2.VideoCapture(str(p)) for p in files]
    log = json.loads((root/'missing/inputs.json').read_text())
    for i,record in enumerate(log):
        a,b = [vid.read()[1] for vid in videos]
        assert a.shape==b.shape==(480,832,3)
        err = np.abs(a.astype('f')-b)
        record.update(output_mae=float(err.mean()),roi_mae=float(err[145:385,180:600].mean()),
                      red_control=int(red(a).sum()),red_ablated=int(red(b).sum()))
    for v in videos:
        assert not v.read()[0]
        v.release()
    dest = root/'dependency.mp4'
    subprocess.run(['ffmpeg','-v','error','-n','-i',str(files[0]),'-i',str(files[1]),
                    '-filter_complex','[0:v][1:v]hstack=shortest=1','-c:v','libx264','-pix_fmt','yuv420p',
                    '-crf','15','-threads','4','-movflags','+faststart',str(dest)],check=True)
    stamps = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','frame=best_effort_timestamp_time','-of','json',str(dest)]))
    np.testing.assert_allclose([float(v['best_effort_timestamp_time']) for v in stamps['frames']],np.arange(37)/10)
    summary = {name:{key:float(np.mean([r[key] for r in rows])) for key in log[0] if key not in ['sha256','t']}
               for name,rows in [('before',log[:17]),('after',log[17:])]}
    with (root/'dependency.json').open('x') as f:
        json.dump(dict(files={str(p):sha(p) for p in [*files,dest]},summary=summary,rows=log),f,indent=2)
    print(summary)


if __name__=='__main__':
    root = Path('runs/av2_small')
    used = int(subprocess.check_output(['du','-sB1','.']).split()[0])
    if used+65000000 >= json.load(open('work/configs/resource_limits.json'))['project_disk_bytes']:
        raise SystemExit('Insufficient headroom')
    {'prepare':remove_support,'compare':compare}[sys.argv[1]](root)
