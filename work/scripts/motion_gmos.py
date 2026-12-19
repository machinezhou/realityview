"""Run the pinned GMOS-S proposer on the exact seven exposure streams of the AV2 sample."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'upstream/gmos'
MODELS=ROOT/'data/models/gmos'
BASE=ROOT/'runs/av2_continuity'
sys.path.insert(0,str(SRC))

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run(out,batch):
    start=time.monotonic()
    import torch
    import numpy as np
    from PIL import Image
    from safetensors.torch import load_file
    from inference_gmos_s import (Pi3Encoder, SAM2Encoder, GMOS_S, LoadedImageDirVideo,
                                  video_dataset, inference, DataLoader)
    assert out.parent.resolve()==ROOT/'runs'
    manifest=json.loads((BASE/'inputs.json').read_text())
    weights=json.loads((MODELS/'verified.json').read_text())
    assert len(weights)==3 and all(sha(MODELS/m['file'])==m['sha256'] for m in weights)
    assert torch.cuda.is_bf16_supported() and os.environ['HF_HUB_OFFLINE']=='1'
    source=json.loads((SRC/'verified.json').read_text())
    assert source['revision']=='24112848a118936c959871b6cc3d47c51287c30b'
    out.mkdir(exist_ok=False)
    meta=dict(weights=weights,source=source['revision'],seed=0,window=5,stride=1,batch=batch,
              script=sha(Path(__file__)),inputs=sha(BASE/'inputs.json'),torch=torch.__version__,
              device=torch.cuda.get_device_name(),states={},cameras=[])
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    def load(model,state,name):
        missing,unexpected=model.load_state_dict(state,strict=False)
        if missing:raise ValueError(f'{name} missing keys {missing}')
        meta['states'][name]=dict(keys=len(state)-len(unexpected),extra=len(unexpected))
        return model.eval().requires_grad_(False).cuda()
    pi=load(Pi3Encoder(),load_file(MODELS/'model.safetensors'),'pi3')
    sam_file=torch.load(MODELS/'sam2.1_hiera_large.pt',map_location='cpu',weights_only=True)
    sam=load(SAM2Encoder(),{k:v for k,v in sam_file['model'].items() if
             any(x in k for x in ('image_encoder','sam_mask_decoder.conv_s0','sam_mask_decoder.conv_s1','no_mem_embed'))},'sam2')
    del sam_file
    state=torch.load(MODELS/'gmos-s.pth',map_location='cpu',weights_only=True)['model_state_dict']
    proposer=load(GMOS_S(),{k.removeprefix('module.'):v for k,v in state.items()},'gmos_s')
    del state
    gc.collect()
    torch.cuda.synchronize()
    meta['ready_s']=time.monotonic()-start
    for c,name in enumerate(manifest['camera_order']):
        inp=out/'images'/name
        inp.mkdir(parents=True)
        for t,row in enumerate(manifest['frames']):
            p=BASE/f'images/{t:03d}_{c}.jpg'
            assert sha(p)==row['sha256'][c]
            (inp/f'{t:06d}.jpg').symlink_to(p.resolve())
        video=LoadedImageDirVideo(str(inp),fps=10)
        dataset=video_dataset(video=video,seq_name=name,strides=[1],num_objs=20,sam_version='v2')
        assert all(v[2]==i for i,v in enumerate(dataset.samples)) and len(dataset)==manifest['count']
        loader=DataLoader(dataset,num_workers=2,batch_size=batch,shuffle=False,pin_memory=True)
        inference(SimpleNamespace(save_base_dir=out),pi,sam,proposer,loader,torch.device('cuda'),
                  save_mode='mask',fps=10,stride=1,use_dino_cache=True,offload_cpu=True)
        torch.cuda.synchronize()
        masks=[]
        for t in range(len(dataset)):
            path=out/f'frame/{name}/{t:05d}.png'
            with Image.open(path) as im:
                assert im.mode=='P'
                seg=np.array(im)
                assert seg.shape==video.shape[1:3] and seg.max()<=1
            masks.append(dict(t=t,pixels=int(seg.sum()),sha256=sha(path)))
        meta['cameras'].append(dict(name=name,masks=masks,elapsed_s=time.monotonic()-start))
        print('complete',name,meta['cameras'][-1]['elapsed_s'],flush=True)
        del loader,dataset,video
        gc.collect()
    meta.update(peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                elapsed_s=time.monotonic()-start)
    with (out/'mask_manifest.json').open('x') as f:
        json.dump(meta,f,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--batch',type=int,choices=[1,2],default=2)
    a=parser.parse_args()
    run(a.out,a.batch)
