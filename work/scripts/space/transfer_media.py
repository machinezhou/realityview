"""Decode delivered films, verify timing and assemble labelled contact sheets for visual review."""
import common
from common import cv,BASE,np,digest,meta,N
from paired_common import verify_video

out = BASE/'review'
audit = meta(out/'audit.json')
for name in ['compare','inputs','checked']:
    p = out/(name+'.mp4')
    assert verify_video(p)==audit['hashes'][name]
    video = cv.VideoCapture(str(p))
    rows = []
    for t in range(N):
        ret,im = video.read()
        assert ret
        if name=='compare':
            rows.append(cv.resize(im,(832,266),interpolation=cv.INTER_AREA))
        if name=='inputs' and t%20==0:
            rows.append(cv.resize(im,(400,400),interpolation=cv.INTER_AREA))
    assert not video.read()[0]
    video.release()
    if name=='compare':
        for i in range(0,100,20):
            selection = rows[i:i+20]
            if i==80:
                selection += [rows[100],np.zeros_like(rows[0])]
            sheet = np.vstack([np.hstack(selection[j:j+2]) for j in range(0,len(selection),2)])
            assert cv.imwrite(str(out/f'compare_{i:03d}.jpg'),sheet,[cv.IMWRITE_JPEG_QUALITY,94])
        assert cv.imwrite(str(out/'timeline.jpg'),np.vstack(rows[::10]))
    if name=='inputs':
        assert cv.imwrite(str(out/'input_samples.jpg'),np.vstack([np.hstack(rows[:3]),np.hstack(rows[3:])]))
print('All 303 decoded frames and timestamps verified',BASE)
