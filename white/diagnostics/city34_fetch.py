"""NeuralSRender adapters and shared range downloader. Use city34_wan for the base."""
import hashlib
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from collect24 import guard, read, write

ROOT = Path("data/models/city34")
CHUNK = 32 * 1024**2
MODELS = {"stardustlu/NeuralSRender":"ba8e9c61d2b65b11a4ddb5ca6c18294432ee1f0b",
          "Wan-AI/Wan2.2-TI2V-5B":"921dbaf3f1674a56f47e83fb80a34bac8a8f203e"}


def fetch(url, file, entry):
    n = entry["size"]
    expected = entry.get("lfs", {}).get("sha256")
    file.parent.mkdir(parents=True, exist_ok=True)
    pending = file.with_name(file.name+".part")
    record = file.with_name(file.name+".receipt.json")
    if file.exists():
        assert read(record)["url"] == url
        with file.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == read(record)["sha256"]
        return
    fd = os.open(pending, os.O_CREAT | os.O_WRONLY, 0o600)
    marks = pending.with_suffix(pending.suffix+".ranges")
    marks.mkdir(exist_ok=True)

    def chunk(start):
        end = min(start+CHUNK,n)-1
        mark = marks/str(start)
        if mark.exists():
            return
        pos = start
        for pause in (0, 2, 8):
            time.sleep(pause)
            try:
                headers = {"Range":f"bytes={pos}-{end}"} if n > CHUNK or pos else {}
                with requests.get(url, stream=True, headers=headers, timeout=(15,70)) as r:
                    if headers:
                        assert r.status_code == 206 and r.headers["Content-Range"] == f"bytes {pos}-{end}/{n}", r.status_code
                    else:
                        assert r.status_code == 200, r.status_code
                    for b in r.iter_content(512*1024):
                        assert pos+len(b) <= end+1
                        written = os.pwrite(fd,b,pos)
                        assert written == len(b)
                        pos += len(b)
                    assert pos == end+1
                mark.touch(exist_ok=False)
                return
            except Exception as err:
                print(file.name,pos,type(err).__name__,str(err)[:65],flush=True)
                if pause == 8:
                    raise RuntimeError((file,pos)) from None
    try:
        with ThreadPoolExecutor(8) as pool:
            jobs = [pool.submit(chunk,start) for start in range(0,n,CHUNK)]
            try:
                for task in jobs:
                    task.result()
            except Exception:
                for job in jobs:
                    job.cancel()
                raise
    finally:
        os.close(fd)
    with pending.open("rb") as f:
        sha = hashlib.file_digest(f,"sha256").hexdigest()
    assert pending.stat().st_size == n and (not expected or sha == expected)
    write(record,dict(url=url,sha256=sha,size=n))
    pending.rename(file)
    print("verified",file,n,flush=True)


def main(out):
    guard(85_000_000_000)
    model = "stardustlu/NeuralSRender"
    rev = MODELS[model]
    r = requests.get(f"https://huggingface.co/api/models/{model}?blobs=true",timeout=25)
    r.raise_for_status()
    data = r.json()
    assert data["sha"] == rev
    write(out/(model.split("/")[-1]+".json"),data)
    for e in sorted(data["siblings"], key=lambda x:x["size"]):
        name = e["rfilename"]
        if name in ("synthetic_city_lora.safetensors","real_dv_lora.safetensors"):
            assert not name.startswith("/") and ".." not in name
            fetch(f"https://huggingface.co/{model}/resolve/{rev}/{name}", ROOT/model/name, e)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
