"""Validate matched tensor hashes and export native-window synchronized comparisons."""
from pathlib import Path
import json
import subprocess

import cv2
import numpy as np
from av2_control import sha

base=Path('runs/av2_state_pair')
arms=[base/'normal',base/'reset']
inputs=[json.loads((p/'state.json').read_text())['windows'] for p in arms]
for i,(a,b) in enumerate(zip(*inputs)):
    for k in ['noise','points','point_mask','camera']:
        assert a[k]==b[k],(i,k)
    if i<3:
        assert a==b,(i,'nondeterministic prefix')
    if i==3:
        assert a['history_in']==b['history_in']
        assert a['history_used']!=b['history_used']
videos=[next(p.glob('*/generated.mp4')) for p in arms]
caps=[cv2.VideoCapture(str(p)) for p in videos]
records=[]
for i in range(101):
    a,b=[cap.read()[1].astype('f') for cap in caps]
    row={'frame':i,'mae':float(np.abs(a-b).mean())}
    if i:
        row.update(normal_change=float(np.abs(a-pa).mean()),reset_change=float(np.abs(b-pb).mean()))
    records.append(row)
    pa,pb=a,b
for cap in caps:
    assert not cap.read()[0]
    cap.release()
dest=base/'comparison.mp4'
subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(videos[0]),'-i',str(videos[1]),
                '-filter_complex','[0:v][1:v]hstack=shortest=1','-c:v','libx264','-crf','14','-pix_fmt','yuv420p',
                '-threads','4','-movflags','+faststart',str(dest)],check=True)
for path in [*videos,dest]:
    data=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                'frame=best_effort_timestamp_time','-of','json',str(path)]))
    np.testing.assert_allclose([float(v['best_effort_timestamp_time']) for v in data['frames']],np.arange(101)/10)
summary={k:float(np.mean([r['mae'] for r in records[i:j]])) for k,i,j in [
        ('prefix',0,57),('intervention',57,77),('following',77,97),('tail',97,101)]}
with (base/'differences.json').open('x') as f:
    json.dump(dict(summary=summary,sha256={str(p):sha(p) for p in [*videos,dest]},frames=records),f,indent=2)
print(summary)
