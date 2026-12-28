"""Fetch from the official Wan-AI mirror, enforcing HF pinned weight hashes."""
from pathlib import Path
import sys

import requests

from city34_fetch import fetch, MODELS, ROOT, guard, write


def main(out):
    model = "Wan-AI/Wan2.2-TI2V-5B"
    guard(75_000_000_000)
    meta = requests.get(f"https://huggingface.co/api/models/{model}?blobs=true",timeout=25).json()
    assert meta["sha"] == MODELS[model]
    write(out/"inventory.json",meta)
    for entry in sorted(meta["siblings"], key=lambda e:-e["size"]):
        file = entry["rfilename"]
        if not (file.endswith((".safetensors",".pth")) or file.startswith("google/umt5-xxl/")):
            continue
        assert ".." not in file and not file.startswith("/")
        if entry.get("lfs"):
            url = f"https://modelscope.cn/models/{model}/resolve/master/{file}"
        else:
            url = f"https://huggingface.co/{model}/resolve/{meta['sha']}/{file}"
        fetch(url,ROOT/model/file,entry)


if __name__=="__main__":
    main(Path(sys.argv[1]))
