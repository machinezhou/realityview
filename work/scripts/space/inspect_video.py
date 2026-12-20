"""Decode actual playback files and retain event strips at specified pixels."""
import sys
from pathlib import Path
import cv2 as cv
import numpy as np

cv.setNumThreads(2)
def strip(out,clips,times,region,width):
    assert not out.exists()
    groups = []
    for clip in clips:
        v = cv.VideoCapture(str(clip))
        assert v.isOpened(),clip
        row = []
        for t in times:
            if int(v.get(cv.CAP_PROP_POS_FRAMES))!=t:
                v.set(cv.CAP_PROP_POS_FRAMES,t)
            ok,pic = v.read()
            assert ok
            if region:
                x,y,w,h = region
                pic = pic[y:y+h,x:x+w]
            if width:
                pic = cv.resize(pic,(width,round(width*pic.shape[0]/pic.shape[1])),interpolation=cv.INTER_AREA)
            row.append(pic)
        v.release()
        groups.append(np.hstack(row))
    assert cv.imwrite(str(out),np.vstack(groups))


if __name__=='__main__':
    dest,frames,roi,w,*paths = sys.argv[1:]
    def nums(x):
        return list(map(int,x.split(',')))
    strip(Path(dest),paths,nums(frames),nums(roi) if roi!='-' else [],int(w))
