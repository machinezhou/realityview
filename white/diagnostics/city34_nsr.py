"""Town05 NeuralSRender proxy-conditioning experiment, no supervision or target video."""
from importlib.metadata import version
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import types

import cv2
import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from collect24 import digest, guard, read, write
from city34_video import export, rgb, save_frame, source
from city34_fetch import MODELS, ROOT

REPO = Path("upstream/city34/NeuralSRender")
COMMIT = "52b9621dafd0f3fbfe89fae9b3e87ce33538e0c1"
WAN = ROOT/"Wan-AI/Wan2.2-TI2V-5B"
LORA = ROOT/"stardustlu/NeuralSRender"
OPTIONS = dict(width=832,height=480,num_frames=201,num_inference_steps=30,cfg_scale=5.,
               sliding_window_size=20,sliding_window_stride=10,tiled=True,tile_size=[30,52],
               tile_stride=[15,26],seed=1)
PROMPT = ("Real continuous daytime driving footage, steady elevated rear chase camera following "
          "a dark sedan on a city street. Vehicles approach a crossroads, stop while traffic passes "
          "across the road and then drive straight through. Buildings, sidewalks, traffic lights, "
          "road markings, natural sunlight and shadows, realistic cars, asphalt and glass.")
NEGATIVE = ("oversaturated, overexposed, still image, blurry details, subtitles, illustration, "
            "painting, still frame, low quality, compression artifacts, warped cars, bent railings, "
            "duplicate cars, unstable camera")


def verify_models():
    records = {}
    for model in MODELS:
        for receipt in sorted((ROOT/model).rglob("*.receipt.json")):
            path = receipt.with_name(receipt.name.removesuffix(".receipt.json"))
            info = read(receipt)
            with path.open("rb") as f:
                assert path.stat().st_size==info["size"] and hashlib.file_digest(f,"sha256").hexdigest()==info["sha256"]
            records[str(path)] = info["sha256"]
    required = [WAN/f"diffusion_pytorch_model-{i:05}-of-00003.safetensors" for i in range(1,4)]
    required += [WAN/"Wan2.2_VAE.pth",WAN/"models_t5_umt5-xxl-enc-bf16.pth",
                 LORA/"synthetic_city_lora.safetensors",LORA/"real_dv_lora.safetensors"]
    assert all(str(p) in records for p in required)
    assert subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"]).decode().strip()==COMMIT
    assert not subprocess.check_output(["git","-C",str(REPO),"status","--porcelain","--","diffsynth"])
    return records


def conditions(base, seal, opts):
    geom = Path(seal["geom"])
    assert digest(geom/"geometry.json")==seal["geometry"]
    geo = read(geom/"geometry.json")
    size = opts["width"],opts["height"]
    channels = dict(basecolor_video=[],depth_video=[],normal_video=[])
    for row,rec in zip(seal["frames"],geo["records"],strict=True):
        path = geom/f"rt{row['t']:03}.npz"
        assert rec["ns"]==row["ns"] and digest(path)==rec["rt"]
        with np.load(path) as f:
            z,n = f["z"],f["n"].astype("f4")
        # Camera xyz originally right/down/forward. Proxy normals use right/up/back.
        normal = (n*np.array([1,-1,-1],"f4")+1)*127.5
        normal[z<=0] = 0
        disp = np.zeros_like(z)
        np.divide(4.,z,out=disp,where=z>0)
        depth = cv2.cvtColor(np.rint(255*disp.clip(0,1)).astype("u1"),cv2.COLOR_GRAY2RGB)
        arrays = (rgb(base,row),depth,np.rint(normal.clip(0,255)).astype("u1"))
        for target,array in zip(channels.values(),arrays,strict=True):
            target.append(Image.fromarray(cv2.resize(array[:,16:-16],size,interpolation=cv2.INTER_AREA)))
    for name in ("metallic_video","roughness_video"):
        channels[name] = [Image.new("RGB",size)]*len(seal["frames"])
    return channels


def move_stage(pipe, names):
    # Keep a whole component resident during its own stage, then release it before the next.
    for name,module in pipe.named_children():
        if name not in names and next(module.parameters(),torch.empty(0)).is_cuda:
            module.to("cpu")
    torch.cuda.empty_cache()
    for name,module in pipe.named_children():
        if name in names:
            module.to("cuda")


def pipeline():
    sys.path.insert(0,str(REPO))
    from diffsynth.pipelines.wan_video_contlora_infer import WanVideoPipeline, ModelConfig
    parts = sorted(str(p) for p in WAN.glob("diffusion_pytorch_model-*.safetensors"))
    assert len(parts)==3
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,device="cpu",
        additional_model_configs={"additional_cond_num":5, "no_clip":True},
        model_configs=[ModelConfig(path=parts), ModelConfig(path=str(WAN/"Wan2.2_VAE.pth")),
                       ModelConfig(path=str(WAN/"models_t5_umt5-xxl-enc-bf16.pth"))],
        tokenizer_config=ModelConfig(path=str(WAN/"google/umt5-xxl")))
    # Apply the released adapters to this in-memory evaluation instance only.
    for stage,name in enumerate(("synthetic_city_lora.safetensors","real_dv_lora.safetensors")):
        state = load_file(str(LORA/name),device="cpu")
        before = pipe.dit.blocks[0].cross_attn.k.weight.detach().clone()
        if stage==0:
            pipe.load_lora_and_patch_embedding(pipe.dit,state_dict=state,alpha=1)
            assert torch.equal(pipe.dit.patch_embedding.weight,state["patch_embedding.weight"].bfloat16())
        else:
            pipe.load_lora(pipe.dit,state_dict=state,alpha=1)
        assert not torch.equal(before,pipe.dit.blocks[0].cross_attn.k.weight)
    assert pipe.dit.patch_embedding.in_channels==288 and pipe.vae.upsampling_factor==16
    pipe.device = "cuda"
    pipe.device_type = "cuda"
    pipe.load_models_to_device = types.MethodType(move_stage,pipe)
    return pipe.eval().requires_grad_(False)


@torch.no_grad()
def run(out,base,prompt=PROMPT):
    assert read(out/"execution.json")["kind"]=="model"
    guard(5_000_000_000)
    os.environ.update(DIFFSYNTH_SKIP_DOWNLOAD="True",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    cv2.setNumThreads(1)
    torch.set_num_threads(6)
    torch.manual_seed(OPTIONS["seed"])
    data = source(base)
    start = time.monotonic()
    models = verify_models()
    cfg = dict(models=models,revisions=MODELS,code=COMMIT,script=digest(Path(__file__)),
               options=OPTIONS,prompt=prompt,negative=NEGATIVE,updates=0,dtype="bf16",base=str(base),
               input_sha=digest(base/"sealed.json"),geometry=data["geometry"],
               proxy=["M RGB","white 4m/Z","white normal right up back","zero","zero"],crop=[16,0,1264,720],
               versions={k:version(k) for k in ("torch","transformers","modelscope","safetensors","einops","Pillow")})
    write(out/"config.json",cfg)
    pipe = pipeline()
    print("models loaded",time.monotonic()-start,flush=True)
    videos = conditions(base,data,OPTIONS)
    write(out/"controls.json",{k:[hashlib.sha256(im.tobytes()).hexdigest() for im in v] for k,v in videos.items()})
    print("conditions ready",time.monotonic()-start,flush=True)
    results = pipe(prompt=prompt,negative_prompt=NEGATIVE,**videos,**OPTIONS)
    assert len(results)==len(data["frames"])==201
    (out/"frames").mkdir()
    rows = []
    for i,im in enumerate(results):
        assert im.size==(OPTIONS["width"],OPTIONS["height"])
        rows.append(save_frame(out,i,np.asarray(im),data["frames"][i]))
    write(out/"sealed.json",dict(frames=rows,config=digest(out/"config.json"),controls=digest(out/"controls.json"),
          peak_bytes=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-start))
    export(out,"nsr",out,rows)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
