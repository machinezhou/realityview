"""Run inside bounded_run. Stage the official fixed text features before loading DiT."""
import argparse, hashlib, json, os, sys, time, gc
from pathlib import Path
start = time.monotonic()
root = Path(__file__).resolve().parents[2]
code = root/'upstream/driverender_161'
ckpt = root/'data/models/driverender'
wan = ckpt/'Wan2.1'
tree = json.loads((code/'verified-tree.json').read_text())
files = json.loads((ckpt/'verified.json').read_text())
assert len(files)==7
sys.path.insert(0,str(code))
import torch
import numpy as np
import realityview
from realityview.inference import main
from driverender import inference_cache as cache, rollout
from driverender.assets import TEXT_ENCODER, TOKENIZER
from driverender.models.wan_video_text_encoder import HuggingfaceTokenizer,WanTextEncoder
from driverender.loading import _weights

parser = argparse.ArgumentParser()
parser.add_argument('--out', required=True, type=Path)
parser.add_argument('--prepared', type=Path)
parser.add_argument('--seed',type=int,default=0)
a = parser.parse_args()
assert a.out.resolve().is_relative_to(root/'runs')
a.out.mkdir(exist_ok=False)
cache_dir = root/'.cache/drhome/inference'
meta = dict(source=tree['commit'], torch=torch.__version__, cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(), bf16=torch.cuda.is_bf16_supported(),
            weights=files, timelog=[],seed=a.seed, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
def stamp(stage):
    torch.cuda.synchronize()
    meta['timelog'].append(dict(stage=stage,elapsed_s=time.monotonic()-start,
        torch_peak_allocated=torch.cuda.max_memory_allocated(),torch_peak_reserved=torch.cuda.max_memory_reserved()))
    (a.out/'measurements.json').write_text(json.dumps(meta,indent=2))
    torch.cuda.reset_peak_memory_stats()

@torch.inference_mode()
def stage_prompt():
    text_path = wan/TEXT_ENCODER
    tok_path = wan/TOKENIZER
    dest = cache.entry(cache_dir,'prompt',realityview.PROMPT,cache.fingerprint(text_path),
                        [cache.fingerprint(p) for p in sorted(tok_path.iterdir()) if p.is_file()])
    context = cache.read_tensor(dest,(1,512,4096))
    meta['existing_prompt_cache'] = context is not None
    if context is None:
        with torch.device('meta'):
            net = WanTextEncoder()
        net.load_state_dict(_weights(text_path),strict=True,assign=True)
        net.eval().requires_grad_(False).to(device='cuda',dtype=torch.bfloat16)
        ids,mask = HuggingfaceTokenizer(tok_path)(realityview.PROMPT)
        mask = mask.cuda()
        context = net(ids.cuda(),mask)
        context.masked_fill_(mask[:,:,None]==0,0)
        assert torch.isfinite(context).all()
        cache.write_tensor(dest, context.cpu())
        assert torch.equal(cache.read_tensor(dest,(1,512,4096)), context.cpu())
    meta['prompt_sha256'] = hashlib.sha256(dest.read_bytes()).hexdigest()

# The upstream prepared RealityView branch omits run.json. Keep its exact rollout return.
original_generate = rollout.generate
def measured(pipe, sample, *args, **kw):
    stamp('pipeline_ready')
    meta['alpha_mean'] = float(sample['point_cloud_alpha_mask'].mean())
    meta['dynamic_mean'] = float(sample['point_cloud_motion_mask'].mean())
    meta['no_source_video'] = sample['history_video'] is None
    meta['dit_parameters'] = sum(p.numel() for p in pipe.dit.parameters())
    result = original_generate(pipe, sample, *args, **kw)
    meta['result'] = result
    stamp('rollout_finished')
    return result
rollout.generate = measured
args = ['--model','1.3b','--steps','2','--seed',str(a.seed),'--attention-backend','sdpa',
        '--no-compile-dit','--no-dit-cuda-graph','--no-vae-cuda-graph','--no-fused-rope',
        '--checkpoint',str(ckpt/'1.3b_2step.safetensors'),'--wan-dir',str(wan),
        '--inference-cache-dir',str(cache_dir),'--output',str(a.out)]
if a.prepared is None:
    args += ['--config',str(code/'realityview/config/examples.yaml'),'--scene','161']
else:
    args += ['--input-dir',str(a.prepared.resolve())]
meta['args'] = args
assert meta['bf16'] and os.environ.get('HF_HUB_OFFLINE')=='1'
try:
    main(args+['--dry-run'])
    stamp('dry_run')
    stage_prompt()
    gc.collect()
    torch.cuda.empty_cache()
    stamp('prompt_staged')
    main(args)
    meta['status']='PASS'
finally:
    stamp('exit')
