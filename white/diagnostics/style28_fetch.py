"""Fetch only the six offline candidates' artifacts. Never transmit inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import requests
import zipfile

ROOT = Path("data/models/style28")
SRC = Path("upstream/style28")
HYPER = "f8fa3700ddd2ab822d54e5ed955497a9d46fdc58"
REGEN = "de240056522d066235b48b541e7d49f28c80f1ed"
DRIVE = dict(city="1Ge6lszsM1jg_6zCa7dcHhFSpYQi6IL5r", kitti="1pEA0RI4YLfnhGON4W92cv71e6wh1U9Hq",
             nuscenes="1cU43CFXAUqZHwdCVUcykTBdFvbCzmUe5", flux="1deJ7g4Lo52ZdeXIiEz10lZ2Gp2RC4mgR")
HF = {
    "rv": ("SG161222/Realistic_Vision_V5.1_noVAE", "1e9f017a7b1eaefb63a1900ea6c5953d2739fd21",
           ("model_index.json","scheduler/scheduler_config.json","text_encoder/config.json","text_encoder/model.safetensors",
            "tokenizer/merges.txt","tokenizer/special_tokens_map.json","tokenizer/tokenizer_config.json","tokenizer/vocab.json",
            "unet/config.json","unet/diffusion_pytorch_model.safetensors")),
    "vae": ("stabilityai/sd-vae-ft-mse", "31f26fdeee1355a5c34592e401dd41e45d25a493",
            ("config.json","diffusion_pytorch_model.safetensors")),
    "canny": ("lllyasviel/control_v11p_sd15_canny", "115a470d547982438f70198e353a921996e2e819",
              ("config.json","diffusion_pytorch_model.fp16.safetensors")),
}


def get(url, dest, size=None, sha=None):
    dest.parent.mkdir(exist_ok=True, parents=True)
    receipt = dest.with_name(dest.name + ".receipt.json")
    if dest.exists():
        record = json.loads(receipt.read_text())
        with dest.open("rb") as f:
            if record["url"] != url or hashlib.file_digest(f, "sha256").hexdigest() != record["sha256"]:
                raise ValueError(dest)
        return
    part = dest.with_suffix(dest.suffix+".part")
    while part.exists():
        part = part.with_suffix(part.suffix+".part")
    h = hashlib.sha256()
    with requests.get(url, stream=True, timeout=(15,90)) as resp:
        resp.raise_for_status()
        if "text/html" in resp.headers.get("Content-Type",""):
            raise ValueError(f"Expected file, got HTML: {dest}")
        with part.open("xb") as f:
            for block in resp.iter_content(1024*1024):
                h.update(block)
                f.write(block)
    n = part.stat().st_size
    if (size and n != size) or (sha and h.hexdigest()!=sha):
        raise ValueError((dest, n, size, h.hexdigest(), sha))
    if dest.suffix==".pth":
        with zipfile.ZipFile(part) as z:
            if z.testzip() is not None:
                raise ValueError(dest)
    if dest.suffix==".json":
        json.loads(part.read_text())
    receipt.write_text(json.dumps(dict(url=url,size=n,sha256=h.hexdigest()),indent=2))
    part.rename(dest)
    print(dest, n, h.hexdigest(), flush=True)


def hf(key):
    name, commit, files = HF[key]
    r = requests.get(f"https://huggingface.co/api/models/{name}?blobs=true",timeout=25)
    r.raise_for_status()
    info = r.json()
    if info["sha"]!=commit:
        raise ValueError(name)
    meta = {e["rfilename"]:e for e in info["siblings"]}
    for file in files:
        ent = meta[file]
        get(f"https://huggingface.co/{name}/resolve/{commit}/{file}",
            ROOT/key/file,ent["size"],ent.get("lfs",{}).get("sha256"))


def main():
    from collect24 import guard
    guard(20_000_000_000)
    raw = "https://raw.githubusercontent.com/stefanos50/"
    h,r = raw+"HyPER-GAN/"+HYPER+"/", raw+"REGEN/"+REGEN+"/"
    with ThreadPoolExecutor(4) as p:
        tasks = [p.submit(get,h+"video_test.py",SRC/"video_test.py"),
                 p.submit(get,r+"code/models/networks.py",SRC/"networks.py"),
                 p.submit(get,h+"pretrained_models/carla2dlss.pth",ROOT/"hyper.pth",24700258)]
        for name,fid in DRIVE.items():
            tasks.append(p.submit(get, "https://drive.usercontent.google.com/download?id="+fid+
                                  "&export=download&confirm=t",ROOT/(name+".pth"),729795098))
        tasks.extend(p.submit(hf,key) for key in HF)
        tasks.extend([p.submit(get,h+"LICENSE",SRC/"LICENSE.hyper"),
                      p.submit(get,r+"LICENSE",SRC/"LICENSE.regen")])
        for t in tasks:
            t.result()


if __name__ == "__main__":
    main()
