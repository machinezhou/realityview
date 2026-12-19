"""Materialize the pinned public repo source + example 161, verify each Git blob."""
import concurrent.futures, hashlib, json, requests, time
from pathlib import Path
rev = '1179cbdd0229e3dc89946d66f1fa25508086a627'
repo = 'XUjiayi777/DriveRender'
out = Path('upstream/driverender_161')
out.mkdir(exist_ok=True)
tree = requests.get(f'https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1', timeout=40).json()
assert tree['sha']==rev and not tree['truncated']

def verify(t):
    name = t['path']
    dest = out/name
    assert dest.resolve().is_relative_to(out.resolve())
    dest.parent.mkdir(exist_ok=True,parents=True)
    def ok(data):
        return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==t['sha']
    for p in [dest,Path('work/tmp/phase1/src')/name]:
        if p.exists():
            data=p.read_bytes()
            assert ok(data)
            if p!=dest:
                dest.write_bytes(data)
            return
    for i in range(4):
        try:
            data=requests.get(f'https://raw.githubusercontent.com/{repo}/{rev}/{name}',timeout=60).content
            if ok(data):
                dest.write_bytes(data)
                return
        except requests.RequestException:
            pass
        time.sleep(2**i)
    raise RuntimeError(name)

files=[x for x in tree['tree'] if x['type']=='blob' and
       (not x['path'].startswith(('assets/','realityview/examples/')) or
       x['path'].startswith('realityview/examples/argoverse2/161/'))]
with concurrent.futures.ThreadPoolExecutor(12) as pool:
    list(pool.map(verify, files))
(out/'verified-tree.json').write_text(json.dumps(dict(commit=rev,files=files),indent=2))
print(len(files),sum(x['size'] for x in files),flush=True)
