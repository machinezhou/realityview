"""Bounded single-GPU feasibility check using the official AnyView-DVS objective."""
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'upstream/AnyView-DVS'
DATA = ROOT / 'data/carla/g3_five'
os.chdir(SOURCE)
sys.path.insert(0, str(SOURCE))
from scripts import train_dvs as train
from anyview.config import AnyViewConfig
from anyview.pipe import load_dit, AnyViewPipeline, load_text_emb
from anyview.vae import load_vae


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def camera(rig, fov, ego):
    # CARLA axes forward/right/up -> optical right/down/forward.
    _, x, y, z, yaw, pitch = rig
    assert yaw == 0
    a = np.deg2rad(pitch)
    local = np.array([[0, np.sin(a), np.cos(a), x], [1, 0, 0, y],
                      [0, -np.cos(a), np.sin(a), z], [0, 0, 0, 1]])
    poses = []
    for px, py, pz, heading in ego:
        c, s = np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))
        body = np.array([[c, -s, 0, px], [s, c, 0, py], [0, 0, 1, pz], [0, 0, 0, 1]])
        poses.append(np.diag([1, -1, 1, 1]) @ body @ local)
    assert np.allclose(np.linalg.det(poses), 1, atol=1e-5)
    f = 192 / np.tan(np.deg2rad(fov / 2))
    return (torch.tensor([[f, 0, 191.5], [0, f, 127.5], [0, 0, 1]]).float(),
            torch.from_numpy(np.linalg.inv(poses)).float())


def sample(m, name, route):
    rows = [r for r in m['frames'] if r['scene'] == name][:41]
    assert [r['index'] for r in rows] == list(range(41))
    assert all(r['split'] == 'train' and set(r['camera_frame_ids'].values()) == {r['world_frame']} for r in rows)
    assert np.allclose(np.diff([r['timestamp'] for r in rows]), .1, atol=.0001)
    path = DATA / name / 'tracks.npy'
    assert sha(path) == route['tracks']
    ego = np.load(path)[:41, 0].astype(float)
    ego[:, :3] -= ego[0, :3].copy()
    item = dict(scale_factor=1/16)
    for cam, key, fov in [('front', 'input', m['fov']), ('follow', 'target', m['follow_fov'])]:
        frames = []
        for r in rows:
            p = DATA / r['files'][cam]
            assert sha(p) == r['sha256'][cam]
            with Image.open(p) as im:
                assert im.size == (384, 256) and im.mode == 'RGB'
                frames.append(np.array(im))
        item[key if key == 'input' else 'target_gt'] = torch.from_numpy(np.stack(frames))
        rig = next(v for v in m['rig'] if v[0] == cam)
        item['intrinsics_'+key], item['world2cam_'+key] = camera(rig, fov, ego)
    relative = item['world2cam_target'] @ torch.linalg.inv(item['world2cam_input'])
    assert torch.allclose(relative, relative[:1].expand_as(relative), atol=1e-4)
    return item


class LoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, 4, bias=False, device='cuda')
        self.up = nn.Linear(4, base.out_features, bias=False, device='cuda')
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


if __name__ == "__main__":
    OUT = ROOT / 'runs' / sys.argv[1]
    assert OUT.is_dir() and OUT.resolve().parent == ROOT / 'runs'
    torch.manual_seed(1234)
    device = torch.device('cuda')
    frozen = json.loads((ROOT/'reports/g3_five/freeze.json').read_text())
    assert sha(DATA/'manifest.json') == frozen['manifest']
    manifest = json.loads((DATA/'manifest.json').read_text())
    names = [next(n for n,r in frozen['routes'].items() if tag in r['tags']) for tag in ('straight','turn')]
    assert len(set(names)) == 2
    hashes = json.loads((ROOT/'runs/av_demo/measurement.json').read_text())['hashes']
    assert all(sha(Path('checkpoints')/n) == h for n,h in hashes.items())
    cfg = AnyViewConfig(checkpoint_path='checkpoints/anyview_dvs_2b.pt', tokenizer_path='checkpoints/tokenizer.pth')
    vae = load_vae(cfg.tokenizer_path, device)
    batches = [train.prepare_batch([sample(manifest,n,frozen['routes'][n])],vae,cfg,576,device) for n in names]
    del vae, manifest
    gc.collect()
    torch.cuda.empty_cache()
    print('Paired latents ready', names, flush=True)
    dit = load_dit(cfg).to(device=device, dtype=torch.bfloat16).requires_grad_(False).train()
    for block in dit.blocks[-2:]:
        for key in ('q_proj','v_proj'):
            setattr(block.self_attn,key,LoRA(getattr(block.self_attn,key)))
    pipe = AnyViewPipeline(dit,load_text_emb(cfg),device='cuda',dtype=torch.bfloat16)
    params = {k:p for k,p in dit.named_parameters() if p.requires_grad}
    assert len(params)==8 and all(p.dtype==torch.float32 for p in params.values())
    initial = {k:p.detach().clone() for k,p in params.items()}
    opt = torch.optim.AdamW(params.values(),lr=1e-4,betas=(.9,.99),weight_decay=.1)


    @torch.no_grad()
    def probe():
        with torch.random.fork_rng(),torch.autocast('cuda',dtype=torch.bfloat16):
            torch.manual_seed(1234)
            return float(train.training_loss(pipe,batches[0]))


    before = probe()
    history = []
    for i in range(4):
        start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss = train.training_loss(pipe,batches[i%2])
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
        norm = sum(float(p.grad.norm())**2 for p in params.values())**.5
        assert norm>0
        opt.step()
        torch.cuda.synchronize()
        history.append(dict(loss=loss.item(),grad_norm=norm,seconds=time.monotonic()-start))
    assert all(p.grad is None for p in dit.parameters() if not p.requires_grad)
    after = probe()
    path = OUT/'adapter.pt'
    assert not path.exists()
    torch.save({k:p.detach().cpu() for k,p in params.items()},path)
    saved = torch.load(path,map_location='cpu',weights_only=True)
    with torch.no_grad():
        for k,p in params.items():
            assert torch.isfinite(p).all() and not torch.equal(p,initial[k])
            p.copy_(initial[k])
        assert np.isclose(probe(),before,rtol=1e-5)
        for k,p in params.items():
            p.copy_(saved[k])
        restored = probe()
    assert np.isfinite(after) and np.isclose(restored,after,rtol=1e-5) and before!=after
    result = dict(status='PASS',scenes=names,weights=hashes,manifest=frozen['manifest'],seed=1234,
                  frames=41,resolution=[576,384],trainable=sum(p.numel() for p in params.values()),
                  history=history,probe=[before,after,restored],adapter_sha256=sha(path),
                  script_sha256=sha(Path(__file__)),peak_bytes=torch.cuda.max_memory_allocated())
    (OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS')
