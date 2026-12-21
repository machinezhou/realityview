"""Prepare the missing RGB-only GMOS-S view sequences from the frozen rig."""
from pathlib import Path
import sys

from PIL import Image
from common import CAM, N, camera, cv, digest, frame, isolate, save
from paired_common import RIG
from paired_depth import geometry


def make(out):
    isolate()
    maps, _ = geometry(camera(), 2)
    frames = []
    (out/'images').mkdir()
    for t in range(N):
        src = frame(t)
        hashes = []
        for j, m in enumerate(maps):
            bgr = cv.remap(src[m['c']], m['uv'], None, cv.INTER_LINEAR)
            bgr[~m['valid']] = 0
            path = out/f'images/{t:03d}_{j}.jpg'
            Image.fromarray(bgr[:, :, ::-1]).save(path, quality=100, subsampling=0)
            hashes.append(digest(path))
        frames.append(dict(sha256=hashes))
    save(out/'inputs.json', dict(camera_order=[f'{k}_{j}' for k in RIG for j in (0, 1)],
          count=N, frames=frames, stream=digest(CAM/'streams.json'), script=digest(Path(__file__))))


if __name__ == '__main__':
    make(Path(sys.argv[1]))
