"""Matched batch-one, offline inference. Only sealed M RGBs enter the two models."""
import argparse
from importlib.metadata import version
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from difix_restore import OPTIONS, SEED, build, read, save, sha

INPUT = Path('runs/difix_input02')
SEAL = '1ea070ec82274e0aed9435ff5ccee2a5112db58adc0e8aed4c672322581ed0be'
DTYPE = torch.bfloat16


def difix():
    original = read('runs/difix_restore01/config.json')
    assert original['input_seal'] == SEAL and original['options'] == OPTIONS
    assert original['source'] == sha(Path(__file__).with_name('difix_restore.py'))
    assert all(sha(k) == h for k, h in original['verified'].items())
    pipe = build(DTYPE)

    def forward(image):
        rng = torch.Generator(device='cuda').manual_seed(SEED)
        options = dict(OPTIONS, width=image.width, height=image.height)
        pred = pipe(image=image, generator=rng, **options).images[0]
        assert pipe.scheduler.timesteps.tolist() == OPTIONS['timesteps']
        assert pred.shape == (image.height, image.width, 3) and np.isfinite(pred).all()
        return Image.fromarray(np.rint(pred.clip(0, 1)*255).astype('u1'))

    nets = [pipe.unet, pipe.vae, pipe.text_encoder]
    return forward, dict(original=original, params=sum(p.numel() for m in nets for p in m.parameters()))


def benchmark(out, images, forward, size):
    # Include in-memory resampling, preprocessing, CPU/GPU copies and conversion to PIL.
    # Exclude PNG codec, file I/O, model loading, and one warm-up per shape.
    def call(image):
        torch.manual_seed(SEED)
        torch.cuda.synchronize()
        tick = time.perf_counter()
        low = image if size == image.size else image.resize(size, Image.Resampling.BILINEAR)
        result = forward(low)
        assert result.size == size and result.mode == 'RGB'
        if size != image.size:
            result = result.resize(image.size, Image.Resampling.BILINEAR)
        torch.cuda.synchronize()
        return result, time.perf_counter() - tick

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    first, warmup = call(images[0][1])
    warm_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for key, image in images:
        result, seconds = call(image)
        file = out/f'{key}_{size[0]}.png'
        assert not file.exists()
        result.save(file)
        rows.append(dict(key=key, name=file.name, digest=sha(file), seconds=seconds))
        print(key, size, round(seconds, 5), flush=True)
        if len(rows) == 1:
            repeat = int(np.abs(np.asarray(first, 'i2')-np.asarray(result, 'i2')).max())
    record = dict(size=size, frames=rows, warmup_s=warmup, warmup_peak=warm_peak,
                  warmup_max_abs_rgb=repeat, peak_bytes=torch.cuda.max_memory_allocated(),
                  reserved_bytes=torch.cuda.max_memory_reserved())
    save(out/f'{size[0]}.json', record)
    return record


@torch.no_grad()
def run(out, name):
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    assert torch.cuda.is_bf16_supported() and sha(INPUT/'sealed.json') == SEAL
    seal = read(INPUT/'sealed.json')
    images = []
    for row in seal['frames']:
        path = INPUT/(row['key']+'_m.png')
        assert sha(path) == seal['files'][path.name]
        image = Image.open(path).convert('RGB')
        assert image.size == (1280, 720)
        images.append((row['key'], image))
    assert len(images) == 5
    started = time.perf_counter()
    if name == 'fixer':
        from fixer_backend import fixer
        forward, details = fixer()
    else:
        forward, details = difix()
    torch.cuda.synchronize()
    versions = {k: version(k) for k in ('torch', 'torchvision', 'numpy', 'pillow')}
    save(out/'config.json', dict(name=name, source=sha(__file__), input=str(INPUT), seal=SEAL,
                                  versions=versions, gpu=torch.cuda.get_device_name(),
                                  dtype=str(DTYPE), seed=SEED, batch=1, compile=False,
                                  init_seconds=time.perf_counter()-started, details=details))
    records = [benchmark(out, images, forward, size) for size in [(1024, 576), (1280, 720)]]
    assert sha(INPUT/'sealed.json') == SEAL
    assert all(sha(INPUT/(k+'_m.png')) == seal['files'][k+'_m.png'] for k, _ in images)
    save(out/'sealed.json', dict(config=sha(out/'config.json'), results=records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('model', choices=['difix', 'fixer'])
    args = parser.parse_args()
    run(args.out, args.model)
