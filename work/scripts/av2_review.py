"""Synchronized, labelled review of an AV2 control. No camera rescaling."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from dr_consistency import analyze


def review(base):
    n = json.loads((base / 'inputs.json').read_text())['count']
    rows = [('A', 'B', 'Pi3X + LiDAR alignment'), ('C', 'D', 'Pi3X, no range correction')]
    clips = []
    info = dict(frames=n, fps=10, shared_dataset_poses=True, inputs={})
    for arm, key, _ in rows:
        video, = (base/key).glob('*/generated.mp4')
        evidence = json.loads((base/key/'video.json').read_text())
        for name, digest in evidence['source_hashes'].items():
            src = base/arm/('frames_pc' if name.endswith('.png') else '')/name
            assert hashlib.sha256(src.read_bytes()).hexdigest() == digest
        assert hashlib.sha256(video.read_bytes()).hexdigest() == evidence[video.name]['sha256']
        clips.append(cv2.VideoCapture(str(video)))
        data = analyze(base/arm, video)
        with (base/key/'consistency.json').open('x') as f:
            json.dump(data, f, indent=2)
        info['inputs'][key] = dict(summary=data['summary'], generated=evidence[video.name])
    dest = base/'ABCD.mp4'
    args = ['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1664x1048','-r','10',
            '-i','-','-c:v','libx264','-crf','14','-pix_fmt','yuv420p','-threads','4','-movflags','+faststart',str(dest)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as pipe:
        for t in range(n):
            frame = np.full((1048,1664,3), (35,28,22), np.uint8)
            for j, (arm, key, title) in enumerate(rows):
                y = j * 524
                names = [f'{arm}    {title}    /    Projection', f'{key}    {title}    /    DriveRender']
                for i, name in enumerate(names):
                    cv2.putText(frame, name, (16+i*832,y+29), cv2.FONT_HERSHEY_DUPLEX, .69,
                                [(201,229,131),(150,201,255)][j], 1, cv2.LINE_AA)
                cv2.putText(frame, f'{t:02d}   {t/10:.1f} s', (1520,y+29), 0,.63,(245,245,245),1,cv2.LINE_AA)
                ok, generated = clips[j].read()
                assert ok
                frame[y+44:y+524,:832] = cv2.imread(str(base/arm/f'frames_pc/{t:04d}.png'))
                frame[y+44:y+524,832:] = generated
            pipe.stdin.write(frame.tobytes())
    assert pipe.returncode == 0
    for clip in clips:
        assert not clip.read()[0]
        clip.release()
    probe = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'frame=best_effort_timestamp_time','-of','json',str(dest)])
    np.testing.assert_allclose([float(v['best_effort_timestamp_time']) for v in json.loads(probe)['frames']], np.arange(n)/10)
    info['sha256'] = hashlib.sha256(dest.read_bytes()).hexdigest()
    with (base/'review.json').open('x') as f:
        json.dump(info,f,indent=2)
    print(info)


if __name__ == '__main__':
    review(Path(sys.argv[1]))
