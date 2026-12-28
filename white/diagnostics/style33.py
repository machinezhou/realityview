"""Independent, offline frame-wise runners for the sealed 2.12 CARLA replay."""
from importlib.metadata import version
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

from difix_restore import OPTIONS, SEED, build, read, save, sha


def load_model(key, config):
    if key=="Difix":
        manifest = Path("runs/difix_fetch02/verified.json")
        checks = read(manifest)
        assert sum(p.endswith(".safetensors") for p in checks)==3
        assert all(sha(p)==v for p,v in checks.items())
        config.update(verified=checks,manifest=sha(manifest),options=OPTIONS,seed_each=SEED,
                      packages={p:version(p) for p in ("diffusers","transformers","peft","safetensors")})
        pipe = build(torch.float32)

        def difix(image):
            rng = torch.Generator(device="cuda").manual_seed(SEED)
            prediction = pipe(image=image,generator=rng,**OPTIONS).images[0]
            assert pipe.scheduler.timesteps.tolist()==OPTIONS["timesteps"]
            assert prediction.shape==(720,1280,3) and np.isfinite(prediction).all()
            return np.rint(prediction.clip(0,1)*255).astype("u1")

        return difix
    assert key=="nuScenes"
    from style28 import gan
    model = gan("nuscenes",config)
    prior = read(Path("runs/style28nuscenes/config.json"))
    assert all(config[k]==prior[k] for k in ("source","weights","precision","parameters"))
    return lambda image:model(np.array(image))


@torch.no_grad()
def run(out, key, base):
    start = time.monotonic()
    assert read(out/"execution.json")["kind"]=="model" and read(base/"execution.json")["exit_code"]==0
    ref = read(base/"audit.json")
    source = ref["spec"]
    assert source["split"]=="blind" and source["name"]=="e27blind14b0a1"
    assert len(ref["frames"])==len(source["times"])==100
    assert ref["entry"]=="observation_choice.ChoiceGenerator"
    assert ref["seed"]==SEED and sha("runs/m27train01/best16.pt")==ref["weights"]
    assert sha(base/"audit.json")==read(Path("reports/white/corr32.json"))["clips"][source["name"]]["audits"][-1]
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    scripts = ["style33.py","difix_restore.py","style28.py","style28_fetch.py"]
    config = dict(key=key,precision="fp32",seed=SEED,updates=0,base=str(base),audit=sha(base/"audit.json"),
                  variant="boundary",clip=source["name"],device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),numpy=version("numpy"),pillow=version("pillow"),
                  scripts={k:sha(Path(__file__).with_name(k)) for k in scripts})
    process = load_model(key,config)
    torch.cuda.synchronize()
    init = time.monotonic()-start
    save(out/"config.json",config)
    (out/"frames").mkdir()
    frames = []
    for t,row in enumerate(ref["frames"]):
        p = base/"boundary"/f"{t:03}.png"
        assert sha(p)==row["png"]["boundary"] and row["ns"]==source["times"][t][1]
        with Image.open(p) as image:
            assert image.mode=="RGB" and image.size==(1280,720)
            image.load()
            tick = time.monotonic()
            result = process(image)
            torch.cuda.synchronize()
            elapsed = time.monotonic()-tick
        assert result.dtype==np.uint8 and result.shape==(720,1280,3) and result.max()>result.min()
        path = out/"frames"/p.name
        with path.open("xb") as stream:
            Image.fromarray(result).save(stream,format="PNG",compress_level=1)
        frames.append(dict(t=t,ns=row["ns"],input=row["png"]["boundary"],png=sha(path),seconds=elapsed))
    assert len({r["png"] for r in frames})==100
    save(out/"sealed.json",dict(config=sha(out/"config.json"),init_s=init,frames=frames,
                               peak_bytes=torch.cuda.max_memory_allocated()))
    print(key,len(frames),round(init,3),round(sum(r["seconds"] for r in frames),3))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
