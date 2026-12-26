"""Five frozen, independent Difix forward calls. No target, reference view or scene labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch


ROOT = Path('data/models/difix/2b0c6fb5797c26b01154dfdeb19d36e5e2eaf388')
SRC = Path('upstream/Difix3D/c76edc595586e16732c91ddee82f3a6d83a8a9cc/src')
SEED = 4127
OPTIONS = dict(prompt='remove degradation', num_inference_steps=1, timesteps=[199],
               guidance_scale=0.0, width=1280, height=720, output_type='np')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=1, allow_nan=False)


def build(dtype,device='cuda'):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    # Load the audited, local upstream code. Do not resolve any dependencies online.
    assert sha(SRC/'pipeline_difix.py') == '2f73e2708b3f9ce560800163554f869e5e43e3a42049f67da3609f7736cbab3a'
    assert sha(ROOT/'vae/autoencoder_kl.py') == 'a0c16e2fe489d0386b04274b25e6cec212f37264283f8ce1c042270d27250edf'
    sys.path[:0] = [str(SRC), str(ROOT/'vae')]
    from pipeline_difix import DifixPipeline
    from autoencoder_kl import AutoencoderKL
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    from safetensors.torch import load_file

    # Instantiate using the published configs. Strictly match all keys, including VAE LoRA.
    vae = AutoencoderKL.from_config(read(ROOT/'vae/config.json'))
    unet = UNet2DConditionModel.from_config(read(ROOT/'unet/config.json'))
    text = CLIPTextModel(CLIPTextModel.config_class.from_pretrained(ROOT/'text_encoder', local_files_only=True))
    for key, net, file in [('vae', vae, 'diffusion_pytorch_model.safetensors'),
                           ('unet', unet, 'diffusion_pytorch_model.safetensors'),
                           ('text_encoder', text, 'model.safetensors')]:
        net.load_state_dict(load_file(str(ROOT/key/file)), strict=True)
        net.eval().requires_grad_(False).to(device=device, dtype=dtype)
        print('strict load', key, flush=True)
    index = read(ROOT/'model_index.json')
    assert index['safety_checker'] == index['feature_extractor'] == [None, None]
    pipe = DifixPipeline(vae=vae, unet=unet, text_encoder=text,
        tokenizer=CLIPTokenizer.from_pretrained(ROOT/'tokenizer', local_files_only=True),
        scheduler=DDPMScheduler.from_pretrained(ROOT/'scheduler', local_files_only=True),
        safety_checker=None, feature_extractor=None)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def run(out, inputs, verified, dtype):
    from importlib.metadata import version
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    checks = read(verified)
    assert all(sha(p) == h for p, h in checks.items())
    assert len([p for p in checks if p.endswith('.safetensors')]) == 3
    state = read(inputs/'sealed.json')
    assert len(state['frames']) == 5
    assert all(sha(inputs/p) == h for p, h in state['files'].items())
    save(out/'config.json', dict(source=sha(__file__), input=str(inputs),
        input_seal=sha(inputs/'sealed.json'), verified=checks, seed_each=SEED, options=OPTIONS,
        versions={k:version(k) for k in ('torch','diffusers','transformers','accelerate',
            'tokenizers','peft','huggingface-hub','safetensors','numpy','pillow')},
        device=torch.cuda.get_device_name(), dtype=str(dtype), code=str(SRC), model=str(ROOT)))
    pipe = build(dtype)
    torch.cuda.synchronize()
    initialized = time.monotonic()-start
    frames = []
    for row in state['frames']:
        key = row['key']
        image = Image.open(inputs/(key+'_m.png')).convert('RGB')
        assert image.size == (1280,720)
        generator = torch.Generator(device='cuda').manual_seed(SEED)
        tick = time.monotonic()
        pred = pipe(image=image, generator=generator, **OPTIONS).images[0]
        torch.cuda.synchronize()
        seconds = time.monotonic()-tick
        assert pipe.scheduler.timesteps.tolist() == OPTIONS['timesteps']
        assert pred.shape == (720,1280,3) and np.isfinite(pred).all()
        raw = np.rint(pred.clip(0,1)*255).astype('u1')
        m = np.asarray(image).astype('i4')
        a = np.asarray(Image.open(inputs/(key+'_alpha.png'))).astype('i4')[...,None]
        protected = ((m*(255-a) + raw.astype('i4')*a + 127)//255).astype('u1')
        assert np.array_equal(protected[a[...,0]==0],m[a[...,0]==0])
        assert np.array_equal(protected[a[...,0]==255],raw[a[...,0]==255])
        direct, guard = out/(key+'_direct.png'), out/(key+'_guard.png')
        Image.fromarray(raw).save(direct)
        Image.fromarray(protected).save(guard)
        frames.append(dict(key=key, direct=sha(direct), guard=sha(guard), seconds=seconds))
        print(key, round(seconds,3), flush=True)
    save(out/'sealed.json', dict(frames=frames, config=sha(out/'config.json'),
        init_seconds=initialized, peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('verified', type=Path)
    parser.add_argument('--half', action='store_true')
    args = parser.parse_args()
    run(args.out, args.inputs, args.verified, torch.float16 if args.half else torch.float32)
