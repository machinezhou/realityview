"""Compare identical condition frames within two different rollout contexts, after generation."""
from pathlib import Path
import json
import subprocess

import cv2
import numpy as np
import pyarrow.feather as ft

from av2_control import LOG, sha
from av2_verify import projected_box


def masks(root):
    packed = np.load(root/'E/masks.npz')
    return np.stack([np.unpackbits(packed[k]).reshape(packed['shape']) for k in ('alpha','dynamic')],axis=1)


def main():
    short = Path('runs/av2_small')
    long = Path('runs/av2_continuity')
    a = dict(np.load(long/'poses.npz'))
    first = json.loads((long/'inputs.json').read_text())['reuse_start']
    count = 37
    segment = slice(first,first+count)
    np.testing.assert_array_equal(masks(short),masks(long)[segment])
    for k in ['cam_c2w_world','intrinsics']:
        np.testing.assert_array_equal(np.load(short/'E/camera_pose.npz')[k],np.load(long/'E/camera_pose.npz')[k][segment])
    for i in range(count):
        assert sha(short/f'E/frames_pc/{i:04d}.png')==sha(long/f'E/frames_pc/{i+first:04d}.png')
    files = [next((root/'F').glob('*/generated.mp4')) for root in [short,long]]
    source = [cv2.VideoCapture(str(f)) for f in files]
    for _ in range(first):
        assert source[1].grab()
    diff = []
    for i in range(count):
        l,r = [v.read()[1] for v in source]
        diff.append(float(np.abs(l.astype('f')-r).mean()))
    for v in source:
        v.release()
    out = long/'context.mp4'
    graph = f'[1:v]trim=start_frame={first}:end_frame={first+count},setpts=PTS-STARTPTS[long];[0:v][long]hstack=shortest=1'
    subprocess.run(['ffmpeg','-v','error','-n','-i',str(files[0]),'-i',str(files[1]),'-filter_complex',graph,
                    '-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-threads','4','-movflags','+faststart',str(out)],check=True)
    probe = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                    'frame=best_effort_timestamp_time','-of','json',str(out)])
    np.testing.assert_allclose([float(v['best_effort_timestamp_time']) for v in json.loads(probe)['frames']],np.arange(count)/10)
    # Project independent AV2 cuboids only AFTER both rollouts. Do not infer actual visibility.
    data = ft.read_table(LOG/'annotations.feather').to_pylist()
    track = {}
    for prefix in ['990258','486961']:
        target = {r['timestamp_ns']:r for r in data if r['track_uuid'].startswith(prefix)}
        details = []
        for i,ts in enumerate(a['ts']):
            if ts in target:
                box = projected_box(target[ts],a['follow'],a['k'])
                y,x = np.where(box)
                details.append([i,int(box.sum()),[int(x.min()),int(y.min()),int(x.max()),int(y.max())] if x.size else None])
        track[prefix]=details
        print(prefix,'label range',details[0][0],details[-1][0],'last nonempty',[d for d in details if d[1]][-3:])
    geometry = json.loads((long/'E/stats.json').read_text())['rows']
    res=dict(time_ns=a['ts'][[0,-1]].tolist(),intersection_origin=first,shared_frames=count,context_sha256=sha(out),
             mae_by_frame=diff,mae=float(np.mean(diff)),scale_range=np.percentile([r['height']['multiplier'] for r in geometry],[0,50,100]).tolist(),
             mean_off_ego_support=float(np.mean([r['coverage_off_ego'] for r in geometry])))
    print({k:v for k,v in res.items() if k!='mae_by_frame'},int(np.argmax(diff)))
    with (long/'context.json').open('x') as f:
        json.dump(dict(summary=res,box_evaluation=track),f,indent=2)


if __name__=='__main__':
    main()
