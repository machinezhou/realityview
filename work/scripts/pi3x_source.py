"""Pinned source for a small, view-synchronous Pi3X control, without repository media."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, requests

repo='yyfz/Pi3'
rev='a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99'
out=Path('upstream/pi3x_control')
out.mkdir(exist_ok=True)
t=requests.get(f'https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1',timeout=40).json()
assert t['sha']==rev and not t['truncated']
items=[f for f in t['tree'] if f['type']=='blob' and
       (f['path'].startswith('pi3/') or f['path'] in ('LICENSE','README.md','pyproject.toml','requirements.txt'))]
assert sum(f['size'] for f in items)<10000000
def get(f):
    name=f['path']
    p=out/name
    assert p.resolve().is_relative_to(out.resolve())
    p.parent.mkdir(parents=True,exist_ok=True)
    for _ in range(3):
        data=p.read_bytes() if p.exists() else requests.get(f'https://raw.githubusercontent.com/{repo}/{rev}/{name}',timeout=50).content
        if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==f['sha']:
            if not p.exists():
                p.write_bytes(data)
            return
    raise ValueError(name)
with ThreadPoolExecutor(8) as pool:
    list(pool.map(get,items))
(out/'verified-tree.json').write_text(json.dumps(dict(commit=rev,files=items),indent=2))
