"""Verify or explicitly restore training G-buffers. Never overwrite data or remove caches."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import stat
import subprocess
import time

from rebuild.replay import CONFIG_SHA, Clip, Replay, archive, checked, clips, digest, require

ROOTS = ('runs/s23/pairs','runs/s24/pairs','runs/s24r1/attempts','runs/sideCap01/pairs')


def training_path(clip, i):
    spec = clip.spec
    require(spec['split']=='train' and spec['map'] in ('Town01','Town02','Town03','Town04'),spec['name'])
    path = clip.path(i)
    base = clip.root.relative_to(Path.cwd())
    prefix = '/'.join(base.parts[:3])
    require(prefix in ROOTS and len(base.parts)==(5 if prefix==ROOTS[2] else 4),path)
    require(clip.root.name==spec['name'] and path.resolve()==path and
            path.parent==clip.root/'input' and path.name==f'{i:03}.npz',path)
    return path


def identity(path):
    s = path.lstat()
    require(stat.S_ISREG(s.st_mode) and s.st_nlink==1,path)
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_blocks*512]


def verify_one(clip,i,arrays,restore):
    path = training_path(clip,i)
    row = clip.frames[i]
    checked(clip.src/f'{i:03}.json',row['source'])
    rebuilt = archive(arrays,clip.compressed)
    require(digest(rebuilt)==row['geometry'],('reconstruction',path))
    if restore and not path.exists():
        with path.open('xb') as f:
            f.write(rebuilt)
            f.flush()
            os.fsync(f.fileno())
    before = identity(path)
    require(path.read_bytes()==rebuilt and identity(path)==before,('changed',path))
    return [str(path.relative_to(Path.cwd())),row['geometry'],before]


def sources():
    return {str(p):digest(p.read_bytes()) for p in (
        Path('white/rebuild/replay.py'),Path('white/geometry.py'),Path('white/scenery.py'),
        Path('white/diagnostics/cache26.py'))}


def run(out,restore):
    start = time.monotonic()
    specs = [c for c in clips() if c['split']=='train']
    require(len(specs)==440 and len({c['name'] for c in specs})==440,'train split')
    if restore:
        specs = [c for c in specs if c['name'] in restore or restore==['ALL']]
        require(len(specs)==len(restore) or restore==['ALL'],'unknown or repeated clip')
        charge = sum(24_000_000 if Path(c['dst']).parent==Path(ROOTS[0]) else 6_000_000
                     for c in specs for i in range(100)
                     if not (Path(c['dst'])/'input'/f'{i:03}.npz').exists())
        limit = json.loads(Path('work/configs/resource_limits.json').read_text())['project_disk_bytes']
        used = int(subprocess.check_output(['du','-sB1','.']).split()[0])
        require(used+charge+2_000_000_000<limit,'restore would exceed budget')
    source = sources()
    counts = Counter()
    paths = set()
    seen = set()
    reader = Replay()
    receipt = out/'checked.jsonl'
    with receipt.open('x') as f, ThreadPoolExecutor(max_workers=7) as pool:
        for spec in sorted(specs,key=lambda c:(c['map'],c['name'])):
            clip = Clip(spec)
            require(digest((clip.root/'supervision.json').read_bytes())==spec['labels'],clip.root)
            jobs = []
            for i in range(100):
                arrays = reader.read(clip,i)
                jobs.append(pool.submit(verify_one,clip,i,arrays,restore))
                if len(jobs)>12:
                    jobs[-13].result()
            rows = [job.result() for job in jobs]
            for name,sha,meta in rows:
                inode = tuple(meta[:2])
                require(name not in paths and inode not in seen,name)
                paths.add(name)
                seen.add(inode)
                counts[name.split('/')[1]] += meta[-1]
            print(json.dumps(dict(name=spec['name'],audit=spec['audit'],files=rows)),file=f,flush=True)
    gl = reader.renderer.ctx.info['GL_RENDERER']
    reader.close()
    require(len(paths)==len(specs)*100 and sources()==source,'input version changed')
    report = dict(status='PASS',operation='restore' if restore else 'verify',
                  config=CONFIG_SHA,source=source,renderer=gl,count=len(paths),
                  bytes=dict(counts),total=sum(counts.values()),
                  checked=digest(receipt.read_bytes()),elapsed=time.monotonic()-start)
    with (out/'verified.json').open('x') as f:
        json.dump(report,f,indent=2)
    print(report)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--restore',nargs='+',help='Explicit training clip names or ALL')
    args = p.parse_args()
    run(args.out,args.restore)
