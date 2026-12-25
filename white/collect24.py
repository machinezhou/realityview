"""Stage 2.4 collection. Append sealed successful batches, never overwrite attempts."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from collect23 import colors, models, ports

ROOT = Path('runs/s24')
OLD = Path('runs/s23')
LIMITS = Path('work/configs/resource_limits.json')
SEED = 4127


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix('.pending')
    with tmp.open('x') as f:
        json.dump(data, f, indent=1, allow_nan=False)
    assert not path.exists()
    tmp.rename(path)


def guard(reserve):
    used = int(subprocess.check_output(['du','-sB1','.']).split()[0])
    capacity = read(LIMITS)['project_disk_bytes']
    if min(capacity-used, shutil.disk_usage('.').free) < reserve:
        raise RuntimeError(('Insufficient space', used, reserve, capacity))
    return used


def jobs():
    # 12 batches per town. Each yields five routes and one or two single-factor variants.
    factors = ['left','right','brake','light','empty','missing']*2 + ['left','right','brake']
    for j in range(12):
        for i in range(4):
            town = f'Town{i+1:02}'
            prefix = f't{i+1}b{j:02}'
            events, omitted = [], []
            for k, family in enumerate(['straight','curve','bend','stop','free']):
                index = 5*j+k
                name = f't{i+1}r{index:02}'
                if i in (2,3) and k == 2 and j%3 == 0:
                    family = 'merge'
                elif i == 3 and k == 4 and j%4 == 1:
                    family = 'slope'
                speed = dict(straight=.46,curve=.38,bend=.40,stop=.34,free=.59,
                             merge=.45,slope=.49)[family]
                gap = 28 if family == 'merge' else min(34, int(10/speed)+((index+2*i)%9))
                factor = factors[j] if k == 0 else (factors[12+j//4] if k == 1 and j%4 == 0 else '')
                mode = 'traffic'+str((i+index)%3)
                if factor in ('left','right','brake','empty','light'):
                    mode = 'off'
                elif not factor and k == 4 and j%3 == 0:
                    mode = 'empty'
                elif not factor and k == 3 and j%3 == 1:
                    mode = 'hazard'
                alt = [12,24,36,48,62,75][(index+3*i)%6]
                row = [name, family+'_'+name, speed, gap, alt, (index*19+i*21)%91,
                       [0,0,25,0,55,75][(index+i)%6], mode]
                events.append(row)
                if factor == 'missing':
                    omitted.append(name)
                elif factor:
                    variant = row.copy()
                    variant[0] += '_'+factor
                    if factor == 'light':
                        variant[4] = 65 if alt<40 else 12
                    else:
                        variant[-1] = factor
                    events.append(variant)
            yield dict(town=town, prefix=prefix, omit=omitted, dense=True, events=events,
                       model=models[(i+j)%4], color=colors[(2*i+j)%6])


def old_tracks():
    tracks = {}
    for c in read(Path('runs/s23train/config.json'))['clips']:
        if c['split'] == 'train':
            tracks.setdefault(c['map'],set()).add(str(Path(c['src']).parent/'tracks.json'))
    return {k:sorted(v) for k,v in tracks.items()}


def plan():
    batches = list(jobs())
    names = [e[0] for b in batches for e in b['events']]
    names += [n+'_missing' for b in batches for n in b['omit']]
    assert len(set(names)) == len(names) == 300
    files = [Path('white')/n for n in ('capture.py','multi_scene.py','coverage23.py','collect24.py',
                                      'collect23.py','markings.py','geometry.py','scenery.py','pair.py')]
    files += [Path('work/scripts/space/truth_capture.py'), Path('work/scripts/paired_capture.py'),
              Path('runs/s23train/config.json')]
    recovery=ROOT/'recovery.json'
    earlier=read(recovery) if recovery.exists() else dict(reuse={},exclude={})
    skip=old_tracks()
    for town,paths in earlier['exclude'].items():
        skip[town].extend(paths)
    return dict(seed=SEED, train=40000, validation=1000, frames_per_clip=100,
                source={str(f):digest(f) for f in files}, avoid=skip, batches=batches,
                recovery=earlier,track_hashes={f:digest(Path(f)) for v in skip.values() for f in v})


def collect():
    p = plan()
    for name in ['pairs','batches','logs']:
        (ROOT/name).mkdir(parents=True,exist_ok=True)
    manifest = ROOT/'plan.json'
    if not manifest.exists():
        # Upper estimate includes labels, videos and transient files. Check again per batch.
        guard(540_000_000_000)
        write(manifest,p)
    assert read(manifest) == p
    avoid = p['avoid']
    for batch in p['batches']:
        town, prefix = batch['town'], batch['prefix']
        done = ROOT/'batches'/(prefix+'.json')
        reuse=p['recovery']['reuse'].get(prefix,{})
        if not done.exists():
            events=[e for e in batch['events'] if e[0] not in reuse]
            for event in batch['events']:
                if event[0] in reuse:
                    folder=Path(reuse[event[0]])
                    assert event in read(folder/'plan.json')['settings']
                    assert read(folder/'rig.json')['map']==town
            for attempt in range(3):
                # The shared CARLA launcher requires a direct child of runs/.
                raw = ROOT.parent/f's24_{prefix}_v2_{attempt}'
                log = ROOT/'logs'/(raw.name+'.log')
                if raw.exists() or log.exists():
                    if (raw/'tracks.json').exists():
                        avoid[town].append(str(raw/'tracks.json'))
                    continue
                guard(44_000_000_000)
                ports()
                for wait in range(60):
                    free = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                                                        '--format=csv,noheader,nounits']))
                    if free >= 12000:
                        break
                    time.sleep(2)
                else:
                    raise RuntimeError('CARLA GPU unavailable')
                spec = dict(batch,events=events,avoid=avoid[town])
                env = dict(os.environ,WHITE_MAP=town,RV_BATCH=json.dumps(spec),
                           RV_CAPTURE_PATH=str(raw.resolve()))
                assert not env.get('WHITE_CHILD') and not int(env.get('WHITE_VARIANTS',0))
                print('Collect', raw, flush=True)
                with log.open('x') as out:
                    r = subprocess.run([sys.executable,'-B','white/capture.py'],env=env,
                                       stdout=out,stderr=subprocess.STDOUT)
                if r.returncode:
                    detail = log.read_text(errors='replace')
                    if (raw/'tracks.json').exists() and any(s in detail for s in
                            ['assert_allclose','no ground','Spawn failed because of collision']):
                        avoid[town].append(str(raw/'tracks.json'))
                        continue
                    raise RuntimeError(str(log))
                assert read(raw/'plan.json')['settings'] == events
                assert read(raw/'rig.json')['map'] == town
                for event in events:
                    for suffix in ('_fish.npy','_gt.npy','_witness.npy','_seg.npz','_labels.json'):
                        assert len(list((raw/event[0]).glob('*'+suffix))) == 100
                write(done,dict(batch=batch,raw=str(raw),reuse=reuse,avoid=avoid[town],
                                tracks=digest(raw/'tracks.json'),log=digest(log)))
                break
            else:
                raise RuntimeError('No verified attempt for '+prefix)
        receipt = read(done)
        raw = Path(receipt['raw'])
        assert receipt['batch'] == batch and receipt['tracks'] == digest(raw/'tracks.json')
        if str(raw/'tracks.json') not in avoid[town]:
            avoid[town].append(str(raw/'tracks.json'))
    write(ROOT/'collected.json',{f.name:digest(f) for f in sorted((ROOT/'batches').glob('*.json'))})
    print('PASS: 48 batches',flush=True)


if __name__ == '__main__':
    collect()
