"""Identical source, pose and projection test for the frozen paired adapter."""
import json
import time
import numpy as np
import torch
from av_pair_probe import NAMES, ROOT, Replay, get_input, inputs, paired, sha, infer

OUT = ROOT/'runs/av_dup'


def main():
    m,routes = inputs()
    model = Replay()
    differences = []
    def check(_,args,kw):
        views = kw['x_B_T_H_W_D']
        assert len(views)==3
        differences.append(float((views[1]-views[2]).abs().max()))
    # paired() inserts the stream in its pre-hook, so observe it in a post-hook.
    def after(module,args,kw,out):
        check(module,args,kw)
    handle = model.pipe.dit.blocks[0].register_forward_hook(after,with_kwargs=True)
    with (OUT/'records.jsonl').open('x') as f:
        for n in NAMES:
            start = time.monotonic()
            rows,front,cams = get_input(m,n,routes[n])
            differences.clear()
            pred = paired(model,front,cams,front,cams['intrinsics'][1],cams['world2cam'][1])
            path = OUT/(n+'.npy')
            np.save(path,(pred.permute(0,2,3,1).numpy()*255.).round().astype('uint8'))
            infer.save_video(pred,str(path.with_suffix('.mp4')),10)
            print(json.dumps(dict(scene=n,seconds=time.monotonic()-start,sha=sha(path),
                                  passes=len(differences),max_projection_delta=max(differences))),
                  file=f,flush=True)
    handle.remove()


if __name__=='__main__':
    main()
