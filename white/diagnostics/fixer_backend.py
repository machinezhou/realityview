"""Offline, single-GPU adapter for NVIDIA Fixer. Built on NVIDIA Cosmos.

Use upstream inference methods directly, without importing the distributed
training stack. No changes to upstream files, checkpoints or RealityView.
"""
from __future__ import annotations

import ast
from dataclasses import fields
from importlib.metadata import distribution, version
import io
import logging
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torchvision import transforms

from difix_restore import read, sha

SOURCE = Path('upstream/Fixer/b39dfcaf4eeec90dc943b057ff368c16252c6c6e/src')
WEIGHTS = Path('data/models/Fixer/ca20a25b55baa15dfc557db4c9b99168da8c2e14')
PIX = SOURCE/'pix2pix_turbo_nocond_cosmos_base_faster_tokenizer.py'
CLI = SOURCE/'inference_pretrained_model.py'
COSMOS = Path(distribution('cosmos-predict2').locate_file('cosmos_predict2'))
DTYPE = torch.bfloat16


def rotary(x, freqs, tensor_format, fused):
    """Non-interleaved RoPE. Cosmos repeats the full vector of half frequencies twice."""
    assert tensor_format == 'bshd' and freqs.shape == (x.size(1), 1, 1, x.size(-1))
    left, right = x.float().chunk(2, dim=-1)
    angles = freqs.transpose(0, 1).float()
    return (x.float()*angles.cos() + torch.cat((-right, left), -1)*angles.sin()).to(x.dtype)


def inference_code():
    assert version('cosmos-predict2') == '1.0.9'
    assert sha(PIX) == '1a00112c72c2a9e193629717eb4267ab9509b4d568e06adfd05d9ba4a78492e0'
    assert sha(CLI) == '3ab495b7de8050483e9374076f5a7e8454b74f9c387054dceace56cbb7d061f6'
    assert sha(COSMOS/'models/text2image_dit.py') == '65cf184a8522545ad93763b224abdc86b59b161cc55b2ea40116bcc871aa3152'
    ns = dict(__name__=__name__, torch=torch, transforms=transforms, io=io, fields=fields, Image=Image,
              log=logging.getLogger(__name__), apply_rotary_pos_emb=rotary)
    hashes = {}

    def source(path):
        hashes[str(path)] = sha(path)
        return path.read_text()

    def include(path, names=None, methods=None, substitutions=()):
        # Compile only definitions needed on the image inference path. Unrelated
        # CLI, distributed, training and optional backend imports are excluded.
        text = source(path)
        for old, new in substitutions:
            assert old in text
            text = text.replace(old, new)
        nodes = []
        for item in ast.parse(text).body:
            if names is not None:
                if getattr(item, 'name', None) not in names:
                    continue
                if methods:
                    # Bind original methods to a module with our local path loader.
                    nodes.extend(n for n in item.body if getattr(n, 'name', None) in methods)
                    continue
            if isinstance(item, (ast.Import, ast.ImportFrom)):
                mod = item.module if isinstance(item, ast.ImportFrom) else item.names[0].name
                if mod.split('.')[0] not in {'abc', 'torch', 'collections', 'dataclasses', 'enum',
                                              'math', 'typing', 'numpy', 'einops', 'torchvision'}:
                    continue
            nodes.append(item)
        exec(compile(ast.Module(nodes, type_ignores=[]), str(path), 'exec'), ns)

    include(COSMOS/'networks/model_weights_stats.py')
    include(COSMOS/'networks/selective_activation_checkpoint.py')
    ns['_SACConfig'] = ns['SACConfig']
    include(COSMOS/'conditioner.py', {'DataType', 'BaseCondition', 'TextCondition'})
    include(COSMOS/'module/denoise_prediction.py')
    include(COSMOS/'module/denoiser_scaling.py')
    include(COSMOS/'tokenizers/interface.py')
    include(COSMOS/'tokenizers/tokenizer.py', {'CosmosImageTokenizer'})
    include(COSMOS/'models/text2image_dit.py', substitutions=[
        ('te.pytorch.RMSNorm', 'RMSNorm'),  # local FP32 reduction + BF16 affine
        ('TEXT_ENCODER_CLASS is TextEncoderClass.COSMOS_REASON1', 'False'),
        ('isinstance(self.attn_op, (NattenA2AAttnOp, NeighborhoodAttention))', 'self.backend == "natten"'),
    ])
    include(COSMOS/'pipelines/text2image.py', {'Text2ImagePipeline'}, {'denoise'})
    include(PIX, {'Pix2Pix_Turbo'}, {'sample_batch_image', 'vae_encode', 'vae_decode', 'forward'})
    include(CLI, {'preprocess_image', 'postprocess_output', 'model_inference', 'get_resolution_size'})
    cfg = ast.parse(source(COSMOS/'configs/base/config_text2image.py'))
    network, = [x.value for x in cfg.body if isinstance(x, ast.Assign)
                and getattr(x.targets[0], 'id', None) == '_PREDICT2_TEXT2IMAGE_NET_0P6B']
    settings = {kw.arg: ast.literal_eval(kw.value) for kw in network.keywords}
    return SimpleNamespace(**ns), hashes, settings


def strict(net, state):
    # Transformer Engine's serialised FP8 context has no role in BF16 SDPA.
    extra = [k for k in state if k.endswith('._extra_state')]
    net.load_state_dict({k: v for k, v in state.items() if k not in extra}, strict=True)
    return dict(loaded=len(state)-len(extra), te_metadata=len(extra))


def fixer():
    verified = read('runs/fixer_fetch01/verified.json')
    base = WEIGHTS/'base/model_fast_tokenizer.pt'
    fast = WEIGHTS/'base/tokenizer_fast.pth'
    ckpt = WEIGHTS/'pretrained/pretrained_fixer.pkl'
    for path in (base, fast, ckpt):
        assert sha(path) == verified[str(path)]
    c, sources, settings = inference_code()
    assert c.get_resolution_size(1024) == (1024, 576)

    class Pipeline(torch.nn.Module):
        denoise = c.denoise

    class Fixer(torch.nn.Module):
        forward = c.forward
        vae_encode = c.vae_encode
        vae_decode = c.vae_decode
        sample_batch_image = c.sample_batch_image

    model = Fixer()
    model.sigma_data = 1.0
    model.vae_skip_connection = False
    model.batch_size = 1
    model.timesteps = torch.tensor([250], device='cuda')
    batch = model.sample_batch_image()
    # The T5 input is identically zero even before dropout. FPS and padding
    # are passed through unchanged by ReMapkey in the fast tokenizer config.
    model.condition = c.TextCondition(crossattn_emb=batch['t5_text_embeddings'],
                                      fps=batch['fps'], padding_mask=batch['padding_mask'],
                                      data_type=c.DataType.IMAGE)
    del batch
    pipe = model.unet = Pipeline()
    pipe.tensor_kwargs = dict(device='cuda', dtype=DTYPE)
    pipe.scaling = c.RectifiedFlowScaling(1.0, 1.0, True)
    pipe.tokenizer = c.CosmosImageTokenizer(vae_pth=str(fast), name='tokenizer')
    pipe.dit = c.MiniTrainDIT(**settings, atten_backend='torch', sac_config=c.SACConfig(mode='none'))
    initial = torch.load(base, weights_only=True, map_location='cpu', mmap=True)
    coverage = {'base': strict(pipe.dit, {k.removeprefix('net.'): v for k, v in initial.items()})}
    del initial
    print('base checked', coverage, flush=True)
    sd = torch.load(ckpt, weights_only=True, map_location='cpu', mmap=True)
    coverage['pipeline'] = strict(pipe, sd['state_dict_unet'])
    model.vae = pipe.tokenizer
    coverage['tokenizer'] = strict(model.vae, sd['state_dict_vae'])
    del sd
    print('Fixer checked', coverage, flush=True)
    model.eval().requires_grad_(False).to(device='cuda', dtype=DTYPE)
    assert all(not m.training for m in model.modules())
    details = dict(params=sum(p.numel() for p in model.parameters()), source=sha(__file__),
                   upstream=sources, verified=verified, coverage=coverage, timestep=250,
                   cosmos=version('cosmos-predict2'), einops=version('einops'),
                   options=settings, backend='torch SDPA, Cosmos RMSNorm, split-half RoPE',
                   vae_skip_connection=False, attribution='Built on NVIDIA Cosmos')

    def forward(image):
        device = torch.device('cuda')
        x = c.preprocess_image(image, device, DTYPE)
        y = c.model_inference(model, 1, image.height, image.width, DTYPE, device, x=x)
        assert y.shape == x.shape and torch.isfinite(y).all()
        return c.postprocess_output(y, image.size)

    return forward, details
