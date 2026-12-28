"""Offline style comparison. Prepare once, then run each candidate under bounded_run."""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import runpy
import subprocess
import time

import cv2
import numpy as np
from PIL import Image

from style28_fetch import DRIVE, ROOT, SRC, HF

SOURCE = Path("runs/m27train01/best/e27blind14b0a1.mp4")
SOURCE_SHA = "b2266e612635423ff93789f5097e06dff828b236df9fd6876f45e8da57cac22a"
INPUT = Path("runs/style28input")
N, W, H, FPS = 100, 1280, 720, 10
CANDIDATES = ("hyper", *DRIVE, "control")
SEED = 4127
PROMPT = ("real documentary photograph, elevated rear view of cars driving along a divided highway, "
          "natural daylight, realistic automotive paint and reflections, asphalt texture, natural colors, "
          "roadside vegetation, detailed landscape, photorealistic")
NEGATIVE = ("illustration, CGI, video game, cartoon, 3d render, painting, miniature, tilt shift, "
            "oversaturated, motion blur, deformed cars, duplicate objects, text, watermark")
CONTROL = dict(prompt=PROMPT, negative_prompt=NEGATIVE, strength=0.44, num_inference_steps=25,
               guidance_scale=5.5, controlnet_conditioning_scale=0.9, width=W, height=H)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def probe(path, size):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,avg_frame_rate,duration:frame=best_effort_timestamp_time",
        "-of", "json", str(path)])
    data = json.loads(raw)
    info, = data["streams"]
    times = [float(f["best_effort_timestamp_time"]) for f in data["frames"]]
    if (info["width"], info["height"]) != size or times != [i/FPS for i in range(N)] or float(info["duration"]) != N/FPS:
        raise ValueError((path, info, times))
    return dict(info, pts_s=times, sha256=sha(path))


def frame(root, i):
    return root/"frames"/f"{i:03}.png"


def encode(root):
    video = root/"video.mp4"
    subprocess.run(["ffmpeg","-v","error","-n","-framerate",str(FPS),"-i",str(frame(root,0).with_name("%03d.png")),
                    "-c:v","libx264","-pix_fmt","yuv420p","-crf","14","-preset","fast",
                    "-movflags","+faststart",str(video)],check=True)
    return probe(video,(W,H))


def prepare():
    info = probe(SOURCE,(2*W,H))
    if info["sha256"] != SOURCE_SHA:
        raise ValueError("Unexpected source")
    (INPUT/"frames").mkdir(parents=True)
    subprocess.run(["ffmpeg","-v","error","-n","-i",str(SOURCE),"-vf",f"crop={W}:{H}:{W}:0,format=rgb24",
                    "-fps_mode","passthrough","-start_number","0",str(INPUT/"frames/%03d.png")],check=True)
    hashes = [sha(frame(INPUT,i)) for i in range(N)]
    if len(set(hashes))!=N:
        raise ValueError("duplicate frame")
    save(INPUT/"manifest.json",dict(source=str(SOURCE),info=info,crop=[W,0,W,H],frames=hashes,
                                    script=sha(__file__),preview=encode(INPUT)))


def checked_file(path):
    record = json.loads(path.with_name(path.name+".receipt.json").read_text())
    if sha(path)!=record["sha256"]:
        raise ValueError(path)
    return record


def gan(key, config):
    import torch
    src = SRC/("video_test.py" if key=="hyper" else "networks.py")
    weights = ROOT/(key+".pth")
    config.update(source=checked_file(src), weights=checked_file(weights), precision="fp32")
    if config["source"]["sha256"] != ("1a2370ab7e4f4b762d2bdc202c86ed4c0406df43e1a214554117c553cf99ec0d"
            if key=="hyper" else "9dcca453a1e67bdb2a3e4c17dcb5a9dc7713e7ec0d89e5df0ad9b0f0436e4d11"):
        raise ValueError(src)
    source = runpy.run_path(str(src))
    state = torch.load(weights,map_location="cpu",weights_only=True)
    if key=="hyper":
        model = source["UNetGenerator"]()
    else:
        model = source["GlobalGenerator"](3,3,64,4,9,source["get_norm_layer"]("instance"))
    model.load_state_dict(state,strict=True)
    model.requires_grad_(False).eval().cuda()
    config["parameters"] = sum(p.numel() for p in model.parameters())

    def run(rgb):
        x = torch.from_numpy(rgb).cuda().permute(2,0,1).unsqueeze(0).float()/127.5-1
        y = model(x)[0].permute(1,2,0)
        if not torch.isfinite(y).all():
            raise ValueError("Non-finite output")
        return ((y+1)*127.5).clamp(0,255).byte().cpu().numpy()

    return run


def diffusion(config, out):
    import torch
    from diffusers import (AutoencoderKL, ControlNetModel, StableDiffusionControlNetImg2ImgPipeline,
                           DPMSolverMultistepScheduler)
    config.update(settings=CONTROL, canny=[70,150], precision="fp16", noise="reset generator for each frame",
                  artifacts=[checked_file(ROOT/key/f) for key,(_,_,files) in HF.items() for f in files])
    local = dict(local_files_only=True, use_safetensors=True, torch_dtype=torch.float16)
    vae = AutoencoderKL.from_pretrained(str(ROOT/"vae"),**local)
    control = ControlNetModel.from_pretrained(str(ROOT/"canny"),variant="fp16",**local)
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        str(ROOT/"rv"),controlnet=control,vae=vae,**local)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++",solver_order=2,use_karras_sigmas=True)
    # Keep the solver's unbounded lower clip intact. JSON has no infinity literal.
    config["scheduler"] = {k:("-inf" if isinstance(v,float) and v==-np.inf else v)
                           for k,v in pipe.scheduler.config.items() if not k.startswith("_")}
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for component in pipe.components.values():
        if isinstance(component,torch.nn.Module):
            component.requires_grad_(False).eval()
    (out/"edges").mkdir()

    def run(rgb):
        edge = cv2.Canny(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),*config["canny"])
        result = pipe(image=Image.fromarray(rgb),control_image=Image.fromarray(edge).convert("RGB"),
                      generator=torch.Generator(device="cuda").manual_seed(SEED),**CONTROL)
        run.edge = edge
        return np.asarray(result.images[0])

    return run


def infer(key,out):
    import torch
    manifest = json.loads((INPUT/"manifest.json").read_text())
    if manifest["info"]["sha256"]!=SOURCE_SHA or manifest["crop"]!=[W,0,W,H]:
        raise ValueError("wrong clip")
    config = dict(key=key,seed=SEED,script=sha(__file__),input_manifest=sha(INPUT/"manifest.json"),
                  packages={p:metadata.version(p) for p in ("torch","torchvision","opencv-python","numpy",
                            "Pillow","diffusers","transformers","safetensors","accelerate")})
    (out/"frames").mkdir()
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    run = diffusion(config,out) if key=="control" else gan(key,config)
    torch.cuda.synchronize()
    config.update(load_s=time.monotonic()-start, gpu=torch.cuda.get_device_name())
    save(out/"config.json",config)
    times,hashes = [],[]
    with torch.inference_mode():
        for i in range(N):
            src = frame(INPUT,i)
            if sha(src)!=manifest["frames"][i]:
                raise ValueError(src)
            rgb = np.array(Image.open(src).convert("RGB"))
            torch.cuda.synchronize()
            start = time.monotonic()
            result = run(rgb)
            torch.cuda.synchronize()
            times.append(1000*(time.monotonic()-start))
            if result.shape!=(H,W,3) or result.dtype!=np.uint8 or result.max()==result.min():
                raise ValueError((i,result.shape,result.dtype))
            if key=="control":
                Image.fromarray(run.edge).save(out/"edges"/src.name)
            Image.fromarray(result).save(frame(out,i),compress_level=1)
            hashes.append(sha(frame(out,i)))
    if len(set(hashes))!=N:
        raise ValueError("duplicate frames")
    stats = dict(frames=hashes,preview=encode(out),frame_ms=times,median_ms=np.median(times),
                 mean_ms=np.mean(times),p95_ms=np.percentile(times,95),
                 allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    save(out/"result.json",stats)
    print(key,stats["median_ms"],stats["allocated_mib"],stats["preview"]["sha256"])


if __name__=="__main__":
    from collect24 import guard
    parser = argparse.ArgumentParser()
    parser.add_argument("key",choices=["input",*CANDIDATES])
    parser.add_argument("--suffix",default="")
    args = parser.parse_args()
    guard(5_000_000_000)
    cv2.setNumThreads(2)
    if args.key=="input":
        prepare()
    else:
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        out = Path("runs")/("style28"+args.key+args.suffix)
        if not (out/"execution.json").is_file():
            raise ValueError("Run via bounded_run.py with the matching name")
        infer(args.key,out)
