"""Single-window generated-latent reset after mask packing. Leave the two VAE caches intact."""
from pathlib import Path
import argparse
import hashlib
import json
import runpy
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'upstream/driverender_161'))
from driverender.pipelines.wan_video_driverender import DriveRenderPipeline


def tensor_hash(tensor):
    if tensor is None:
        return None
    t=tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
    return hashlib.sha256(t.tobytes()).hexdigest()


def run(out,reset):
    original=DriveRenderPipeline.forward
    start=[]
    rows=[]
    def forward(pipe,**kwargs):
        prepare=pipe.dit.prepare_window
        def fixed(x,history,history_mask,points,point_mask,camera,refs,ref_camera):
            assert refs is None and ref_camera is None
            window=len(rows)
            assert history is not None and history.shape[2]==3
            if window==0:
                start.append((history.clone(),None if history_mask is None else history_mask.clone()))
            before=tensor_hash(history)
            if reset and window==3:
                history,history_mask=start[0]
            rows.append(dict(index=window,noise=tensor_hash(x),history_in=before,
                             history_used=tensor_hash(history),history_mask=tensor_hash(history_mask),
                             points=tensor_hash(points),point_mask=tensor_hash(point_mask),camera=tensor_hash(camera)))
            return prepare(x,history,history_mask,points,point_mask,camera,refs,ref_camera)
        pipe.dit.prepare_window=fixed
        try:
            result=original(pipe,**kwargs)
            rows[-1]['generated_latents']=tensor_hash(result)
            return result
        finally:
            pipe.dit.prepare_window=prepare
    DriveRenderPipeline.forward=forward
    script=ROOT/'work/scripts/dr_example.py'
    sys.argv=[str(script),'--prepared','runs/av2_continuity/E','--out',str(out)]
    runpy.run_path(str(script),run_name='__main__')
    assert len(rows)==6
    if reset:
        assert rows[3]['history_used']==rows[0]['history_used']!=rows[3]['history_in']
    with (out/'state.json').open('x') as f:
        json.dump(dict(probe_script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       intervention_at=57 if reset else None,windows=rows),f,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--reset',action='store_true')
    args=parser.parse_args()
    run(args.out,args.reset)
