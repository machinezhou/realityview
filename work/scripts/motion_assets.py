"""Fetch only pinned source and three published GMOS-S weights into an isolated workspace."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
import zipfile

import requests
from dr_transfer import acquire, digest

REV='24112848a118936c959871b6cc3d47c51287c30b'
WEIGHTS=[
 ('yyfz233/Pi3','ae722e7039287d0c8fde9f11f197f804f44b510c','model.safetensors',3834909248,
  '33580e4702ac671558aedeab1148fd08118f7ce45bdbeb99f3e3cf340062875d'),
 ('facebook/sam2.1-hiera-large','665f8e2ad61cf5f53d65644ff27c8ee525124610','sam2.1_hiera_large.pt',898083611,
  '2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318')]
GMOS_ID='1SAyc4maUcpZNgpHjkKN9jxyrHkVp2JBq'
# First verified local download via the author's link. No publisher digest supplied.
PROPOSER_SHA='e1bda0a4f70d41ac04614bb6c143749861357bf820fe487484b59c05ee83b18c'
BASE=Path('data/models/gmos')
SRC=Path('upstream/gmos')


def preflight():
    used=int(subprocess.check_output(['du','-sB1','.']).split()[0])
    # 4.8 GB of weights, copied runtime, downloads, masks and matched video controls.
    estimate=used+24000000000
    print('Projected peak with setup and outputs',estimate,flush=True)
    if estimate>=json.load(open('work/configs/resource_limits.json'))['project_disk_bytes']:
        raise SystemExit('Insufficient disk budget')


def source():
    data=requests.get(f'https://api.github.com/repos/Jyxarthur/gmos/git/trees/{REV}?recursive=1',timeout=30).json()
    assert data['sha']==REV and not data['truncated']
    files=[x for x in data['tree'] if x['type']=='blob' and x['path'].endswith(('.py','.yaml','.yml','.txt','.cu','.cpp','.h','LICENSE','README.md'))]
    assert sum(x['size'] for x in files)<10000000
    def fetch(row):
        name=row['path']
        dest=SRC/name
        assert dest.resolve().is_relative_to(SRC.resolve())
        dest.parent.mkdir(exist_ok=True,parents=True)
        for i in range(4):
            try:
                raw=dest.read_bytes() if dest.exists() else requests.get(f'https://raw.githubusercontent.com/Jyxarthur/gmos/{REV}/{name}',timeout=45).content
                if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==row['sha']:
                    if not dest.exists():
                        with dest.open('xb') as f:f.write(raw)
                    return
            except requests.RequestException:
                pass
            time.sleep(2**i)
        raise RuntimeError(name)
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(fetch,files))
    with (SRC/'verified.json').open('x') as f:json.dump(dict(revision=REV,files=files),f,indent=2)
    print('verified',len(files),flush=True)


def huggingface(record):
    repo,rev,name,size,sha=record
    dest=BASE/name
    p=dest if dest.exists() else acquire(f'https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true',dest,size)
    assert p.stat().st_size==size and digest(p)==sha
    if p!=dest:p.rename(dest)
    print('verified',name,flush=True)
    return dict(file=name,repo=repo,revision=rev,bytes=size,sha256=sha)


def proposer():
    dest=BASE/'gmos-s.pth'
    if not dest.exists():
        for i in range(3):
            try:
                with requests.get(f'https://drive.usercontent.google.com/download?id={GMOS_ID}&export=download&confirm=t',
                                  stream=True,timeout=(25,120)) as r:
                    r.raise_for_status()
                    assert 'gmos-s.pth' in r.headers.get('Content-Disposition','')
                    data=r.raw.read(57028234,decode_content=True)
                    if len(data)==57028233 and hashlib.sha256(data).hexdigest()==PROPOSER_SHA:
                        with dest.open('xb') as f:f.write(data)
                        break
            except requests.RequestException:
                pass
    if dest.stat().st_size!=57028233 or digest(dest)!=PROPOSER_SHA:
        raise ValueError('GMOS-S archive is missing or differs from the pinned download')
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None
    return dict(file=dest.name,drive_id=GMOS_ID,bytes=dest.stat().st_size,sha256=digest(dest))


if __name__=='__main__':
    preflight()
    if sys.argv[1]=='source':
        source()
    elif sys.argv[1]=='weights':
        BASE.mkdir(exist_ok=True)
        with ThreadPoolExecutor(3) as pool:
            jobs=[pool.submit(huggingface,r) for r in WEIGHTS]+[pool.submit(proposer)]
            results=[job.result() for job in jobs]
        with (BASE/'verified.json').open('x') as f:json.dump(results,f,indent=2)
        print(results)
