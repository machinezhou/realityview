"""Download only the released two-step example dependencies, verifying exact HF revisions."""
import hashlib, json, os, sys, subprocess
from dr_transfer import digest, acquire
from pathlib import Path
import requests

base = Path('data/models/driverender')
base.mkdir(exist_ok=True)
repos = [
    ('jxugl777/DriveRender', '2bf753832547b2f66eebcdae7bf3099f6dc4fbe8', base,
     ['1.3b_2step.safetensors']),
    ('Wan-AI/Wan2.1-T2V-1.3B', '37ec512624d61f7aa208f7ea8140a131f93afc9a', base/'Wan2.1',
     ['Wan2.1_VAE.pth', *['google/umt5-xxl/'+p for p in
      ['spiece.model', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json']],
      'models_t5_umt5-xxl-enc-bf16.pth'])]
if '--pi3x' in sys.argv:
    # Project measured blocks include sparse partials and original evidence.
    base = Path('data/models/pi3x')
    base.mkdir(exist_ok=True)
    repos = [('yyfz233/Pi3X','bb1deea4d7423de5b30691739cb451a3f57dc1d5',base,
              ['config.json','model.safetensors'])]
    def blocks(p):
        return int(subprocess.check_output(['du','-sB1',str(p)]).split()[0])
    # Reserve the full, uncompressed files even during concurrent acquisition.
    other = blocks('.') - blocks(base) - blocks('data/models/driverender')
    forecast = other + 14390000000 + 5441000000 + 615000000
    print('Projected peak bytes, including staging and small pilot',forecast,flush=True)
    if forecast >= json.load(open('work/configs/resource_limits.json'))['project_disk_bytes']:
        raise SystemExit('Insufficient space for both verified weight sets plus evidence')
records = []
for repo, rev, folder, names in repos:
    r = requests.get(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true', timeout=40)
    r.raise_for_status()
    meta = r.json()
    assert meta['sha'] == rev
    for name in names:
        info = next(k for k in meta['siblings'] if k['rfilename']==name)
        size = info['size']
        path = folder/name
        path.parent.mkdir(parents=True, exist_ok=True)
        sha = info.get('lfs',{}).get('sha256')
        old = Path('upstream/AnyView-DVS/checkpoints/tokenizer.pth')
        reused = name=='Wan2.1_VAE.pth' and old.is_file() and digest(old)==sha
        if not path.exists() and reused:
            path.symlink_to(os.path.relpath(old, path.parent))
        p = path if path.exists() else acquire(f'https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true', path, size)
        assert p.stat().st_size == size
        actual = digest(p)
        if sha:
            assert actual == sha
        else:
            assert hashlib.sha1(f'blob {size}\0'.encode()+p.read_bytes()).hexdigest()==info['blobId']
        if p!=path:
            p.rename(path)
        item = dict(repo=repo,revision=rev,file=name,size=size,sha256=actual,linked=path.is_symlink())
        print(item,flush=True)
        records.append(item)
with (base/'verified.json').open('x') as f:
    json.dump(records, f, indent=2)
