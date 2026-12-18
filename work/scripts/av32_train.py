"""Frozen paired data run. Invoke through bounded_run from the repository root."""
import gc
import json
import random
import time
from pathlib import Path
import torch
from anyview_smoke import (ROOT, DATA, sha, sample, train, LoRA, AnyViewConfig, load_vae,
                           load_dit, AnyViewPipeline, load_text_emb)

REPORT = ROOT/'reports/av32'
RUN = ROOT/'runs/av32'
plan = json.loads((REPORT/'plan.json').read_text())
hashes = json.loads((ROOT/'reports/anyview_smoke/result.json').read_text())['weights']


def config():
    assert all(sha(Path('checkpoints')/n) == h for n,h in hashes.items())
    return AnyViewConfig(checkpoint_path='checkpoints/anyview_dvs_2b.pt',
                         tokenizer_path='checkpoints/tokenizer.pth')


def attach(dit):
    for block in dit.blocks[-2:]:
        for key in ('q_proj','v_proj'):
            setattr(block.self_attn,key,LoRA(getattr(block.self_attn,key)))
    params = {k:p for k,p in dit.named_parameters() if p.requires_grad}
    assert len(params)==8 and sum(p.numel() for p in params.values())==65536
    return params


def main():
    torch.manual_seed(1234)
    rng = random.Random(1234)
    cfg = config()
    assert sha(DATA/'manifest.json')==plan['train_manifest']
    m = json.loads((DATA/'manifest.json').read_text())
    frozen = json.loads((ROOT/'reports/g3_five/freeze.json').read_text())
    names = list(plan['train'])
    assert len(names)==32 and not (RUN/'steps.jsonl').exists()
    vae = load_vae(cfg.tokenizer_path,torch.device('cuda'))
    batches = {}
    for n in names:
        item = sample(m,n,frozen['routes'][n])
        batches[n] = train.prepare_batch([item],vae,cfg,576,torch.device('cuda'))
    del vae, item, m
    gc.collect()
    torch.cuda.empty_cache()
    dit = load_dit(cfg).to(device='cuda',dtype=torch.bfloat16).requires_grad_(False).train()
    params = attach(dit)
    pipe = AnyViewPipeline(dit,load_text_emb(cfg),device='cuda',dtype=torch.bfloat16)
    opt = torch.optim.AdamW(params.values(),lr=1e-4,betas=(.9,.99),weight_decay=.1)
    stamps = {}
    print('Ready',flush=True)
    with (RUN/'steps.jsonl').open('x') as log:
        for i in range(500):
            if i%32==0:
                rng.shuffle(names)
            name = names[i%32]
            start = time.monotonic()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss = train.training_loss(pipe,batches[name])
            assert torch.isfinite(loss)
            loss.backward()
            norm = sum(float(p.grad.norm())**2 for p in params.values())**.5
            assert 0<norm<float('inf')
            opt.step()
            torch.cuda.synchronize()
            print(json.dumps(dict(step=i+1,scene=name,loss=loss.item(),grad=norm,
                                  seconds=time.monotonic()-start)),file=log,flush=True)
            if i+1 in (100,250,500):
                assert all(torch.isfinite(p).all() for p in params.values())
                path = RUN/f'{i+1}.pt'
                torch.save({k:p.detach().cpu() for k,p in params.items()},path)
                stamps[i+1] = sha(path)
    assert all(p.grad is None for p in dit.parameters() if not p.requires_grad)
    result = dict(weights=hashes,adapters=stamps,plan=sha(REPORT/'plan.json'),steps=sha(RUN/'steps.jsonl'),
                  peak=torch.cuda.max_memory_allocated(),torch=str(torch.__version__),
                  scripts={n:sha(ROOT/'work/scripts'/n) for n in ['av32_train.py','anyview_smoke.py','av32_plan.py']})
    (RUN/'train.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
