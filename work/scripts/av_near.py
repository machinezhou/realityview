"""Paired view with an overlapping front-left source."""
from av_pair_probe import NAMES, ROOT, Replay, inputs, paired, sha, infer, frames_for
from av_camera_probe import controls, get_input
import json
import time
import numpy as np
import torch

OUT = ROOT/'runs/av_near'


def main():
    m,routes = inputs()
    model = Replay()
    with (OUT/'records.jsonl').open('x') as log:
        for n in NAMES:
            start = time.monotonic()
            rows,front,follow = get_input(m,n,routes[n])
            _,cases = controls(m,n,routes[n])
            cam = cases['front_left'][1]
            W = cam['world2cam']
            rel = W[0].double() @ torch.linalg.inv(W[1].double())
            sideW = rel @ follow['world2cam'][1].double()
            side = frames_for(rows,'front_left')
            pred = paired(model,front,follow,side,cam['intrinsics'][0],sideW.float())
            path = OUT/(n+'.npy')
            np.save(path,(pred.permute(0,2,3,1).numpy()*255.).round().astype('uint8'))
            infer.save_video(pred,str(path.with_suffix('.mp4')),10)
            print(json.dumps(dict(scene=n,seconds=time.monotonic()-start,sha=sha(path))),
                  file=log,flush=True)


if __name__=='__main__':
    main()
