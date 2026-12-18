"""Measure the stock TRI-ML AnyView-DVS CLI without changing its sampling."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'upstream/AnyView-DVS'


def main():
    start = time.monotonic()
    episode, output = (Path(arg).resolve() for arg in sys.argv[1:])
    if output.exists() or not output.is_relative_to(ROOT):
        raise ValueError('Expected a new project-local output directory')
    if episode.is_relative_to(ROOT / 'private') and not output.is_relative_to(ROOT / 'private'):
        raise ValueError('Private output required')
    os.chdir(SOURCE)
    sys.path.insert(0, str(SOURCE))
    import torch
    from scripts import infer

    hashes = {}
    for name in ('anyview_dvs_2b.pt', 'tokenizer.pth', 'default_text_emb.pt'):
        path = Path('checkpoints') / name
        with path.open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        if hashes[name] != Path(str(path) + '.sha256').read_text().split()[0]:
            raise ValueError('Checkpoint checksum mismatch')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA bfloat16 required')
    torch.cuda.reset_peak_memory_stats()
    stats = dict(hashes=hashes, torch=torch.__version__, cuda=torch.version.cuda,
                 gpu=torch.cuda.get_device_name(), python=sys.version)
    generate = infer.generate_target_view

    def measured(*args, **kwargs):
        torch.cuda.synchronize()
        before = time.monotonic()
        pred, info = generate(*args, **kwargs)
        torch.cuda.synchronize()
        stats['generate_seconds'] = time.monotonic() - before
        if not torch.isfinite(pred).all() or pred.shape[0] != 41:
            raise ValueError('Invalid inference output')
        return pred, info

    infer.generate_target_view = measured
    sys.argv = ['scripts/infer.py', '--episode', str(episode), '--out', str(output),
                '--ckpt', 'checkpoints/anyview_dvs_2b.pt', '--tokenizer', 'checkpoints/tokenizer.pth',
                '--fps', '10', '--num-steps', '35', '--num-frames', '41', '--seed', '0']
    infer.main()
    stats.update(total_seconds=time.monotonic() - start,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved())
    (output / 'measurement.json').write_text(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
