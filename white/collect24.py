"""Stage 2.4 collection. Append sealed successful batches, never overwrite attempts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from collect23 import colors, models, ports

PREVIOUS = Path('runs/s24')
ROOT = Path('runs/s24r1')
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


def original_jobs():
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


def jobs():
    """Move the six unrecorded Town02 batches in pairs. Keep all event factors."""
    for batch in original_jobs():
        j = int(batch['prefix'][3:])
        if batch['town']=='Town02' and j>=6:
            i = (1,3,4)[(j-6)%3]
            number = 12+(j-6)//3
            batch['town'] = f'Town{i:02}'
            batch['prefix'] = f't{i}b{number:02}'
            def rename(name):
                return f't{i}r{5*number+int(name[3:5])%5:02}'+name[5:]
            for row in batch['events']:
                row[0] = rename(row[0])
                row[1] = row[1].split('_')[0]+'_'+row[0].split('_')[0]
            batch['omit'] = [rename(n) for n in batch['omit']]
        yield batch


def groups(batch):
    by_route = {}
    for event in batch['events']:
        by_route.setdefault(event[1],[]).append(event)
    return by_route


def members(batch, events):
    for event in events:
        yield event[0], event[0], False
        if event[0] in batch['omit']:
            yield event[0]+'_missing', event[0], True


def allocation(batches):
    clips, routes = Counter(), Counter()
    for batch in batches:
        clips[batch['town']] += len(batch['events'])+len(batch['omit'])
        routes[batch['town']] += len(groups(batch))
    assert sum(clips.values())==300 and sum(routes.values())==240
    return dict(clips=clips,routes=routes)


def plan():
    from prepare24 import verify_pair
    batches = list(jobs())
    assert len({b['prefix'] for b in batches})==len(batches)
    names = [name for b in batches for name,_,_ in members(b,b['events'])]
    assert len(set(names))==len(names)==300
    old = read(PREVIOUS/'plan.json')
    assert old['batches']==list(original_jobs()) and old['seed']==SEED
    assert read(PREVIOUS/'recovery.json')==old['recovery']
    assert all(digest(Path(f))==h for f,h in old['track_hashes'].items())
    files = sorted(Path('white').glob('*.py'))+[Path(f) for f in old['source'] if not f.startswith('white/')]
    avoid = old['avoid']
    retained, receipts, failed = {}, {}, []
    for b in batches:
        path = PREVIOUS/'batches'/(b['prefix']+'.json')
        if not path.exists():
            continue
        record = read(path)
        assert record['batch']==b
        assert record.get('reuse',{})==old['recovery']['reuse'].get(b['prefix'],{})
        raw = Path(record['raw'])
        assert digest(raw/'tracks.json')==record['tracks']
        assert digest(PREVIOUS/'logs'/(raw.name+'.log'))==record['log']
        receipts[str(path)] = digest(path)
        paths = avoid[b['town']]
        if str(raw/'tracks.json') not in paths:
            paths.append(str(raw/'tracks.json'))
        for key,events in groups(b).items():
            found = {}
            for name,base,omit in members(b,events):
                dst = PREVIOUS/'pairs'/name
                src = Path(record.get('reuse',{}).get(base,raw))/base
                if not (dst/'audit.json').is_file():
                    failed.append(name)
                    continue
                assert read(src.parent/'rig.json')['map']==b['town']
                assert next(e for e in events if e[0]==base) in read(src.parent/'plan.json')['settings']
                found[name] = verify_pair(src,dst,omit)
            # Never split a matched trajectory across different recordings.
            if found:
                assert len(found)==len(list(members(b,events)))
                retained[key] = found
    assert len(receipts)==25 and sum(map(len,retained.values()))==157 and len(failed)==1
    assert set(p.parent.name for p in (PREVIOUS/'pairs').glob('*/audit.json'))=={
        n for g in retained.values() for n in g}
    return dict(seed=SEED,train=40000,validation=1000,frames_per_clip=100,
                source={str(f):digest(f) for f in files},avoid=avoid,batches=batches,
                allocation=allocation(batches),previous=digest(PREVIOUS/'plan.json'),
                receipts=receipts,retained=retained,replace=failed,
                track_hashes={f:digest(Path(f)) for v in avoid.values() for f in v})


def initialize():
    p = plan()
    if not ROOT.exists():
        guard(260_000_000_000)
        ROOT.mkdir()
    for name in ['pairs','batches','logs','attempts','accepted']:
        (ROOT/name).mkdir(exist_ok=True)
    manifest = ROOT/'plan.json'
    if not manifest.exists():
        write(manifest,p)
    assert read(manifest)==p
    return p


def capture(batch, events, avoid, attempt):
    tag = f"{batch['prefix']}_{attempt}"
    raw = ROOT.parent/f'{ROOT.name}_{tag}'
    log = ROOT/'logs'/(tag+'.log')
    receipt = ROOT/'attempts'/(tag+'.json')
    spec = dict(batch,events=events,avoid=list(avoid),spacing=[12.,6.,3.][min(attempt,2)])
    if not receipt.exists():
        assert not raw.exists() and not log.exists(), ('Unsealed capture',raw)
        guard(44_000_000_000)
        ports()
        for _ in range(60):
            free = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                                                '--format=csv,noheader,nounits']))
            if free>=12000:
                break
            time.sleep(2)
        else:
            raise RuntimeError('CARLA GPU unavailable')
        env = dict(os.environ,WHITE_MAP=batch['town'],RV_BATCH=json.dumps(spec),
                   RV_CAPTURE_PATH=str(raw.resolve()))
        assert not env.get('WHITE_CHILD') and not int(env.get('WHITE_VARIANTS',0))
        print('Collect',raw,flush=True)
        with log.open('x') as stream:
            rc = subprocess.run([sys.executable,'-B','white/capture.py'],env=env,
                                stdout=stream,stderr=subprocess.STDOUT).returncode
        if rc:
            detail = log.read_text(errors='replace')
            # A server, resource, synchronization or software failure is not a bad route.
            if not any(s in detail for s in ("ValueError: ('no valid route'", "ValueError: ('no ground'",
                         'Spawn failed because of collision','assert_allclose(im.transform.get_matrix()')):
                raise RuntimeError(log)
        tracks = raw/'tracks.json'
        finished = []
        if (raw/'plan.json').exists():
            assert read(raw/'plan.json')['settings']==events
            assert read(raw/'rig.json')['map']==batch['town']
            for e in events:
                if all(len(list((raw/e[0]).glob('*'+s)))==100 for s in
                       ('_fish.npy','_gt.npy','_witness.npy','_seg.npz','_labels.json')):
                    finished.append(e[0])
        if not rc:
            assert finished==[e[0] for e in events]
        write(receipt,dict(spec=spec,raw=str(raw),rc=rc,finished=finished,log=digest(log),
                           tracks=digest(tracks) if tracks.exists() else None))
    rec = read(receipt)
    assert rec['spec']==spec and rec['log']==digest(log) and rec['raw']==str(raw)
    if rec['tracks']:
        assert rec['tracks']==digest(raw/'tracks.json')
        avoid.append(str(raw/'tracks.json'))
    return raw,rec['finished']


def collect():
    from prepare24 import qualify
    p = initialize()
    todo = [(b,{k:v for k,v in groups(b).items() if k not in p['retained']}) for b in p['batches']]
    todo = [(b,g) for b,g in todo if g]
    # Process one CARLA session at a time while two isolated EGL workers audit prior groups.
    with ThreadPoolExecutor(2) as workers:
        for attempt in range(4):
            pending = []
            for b,g in todo:
                events = [e for rows in g.values() for e in rows]
                raw,done = capture(b,events,p['avoid'][b['town']],attempt)
                futures = {k:workers.submit(qualify,b,raw,rows) for k,rows in g.items()
                           if all(e[0] in done for e in rows)}
                pending.append((b,g,futures))
                for _,_,tasks in pending:
                    for task in tasks.values():
                        if task.done():
                            task.result()
            todo = []
            for b,g,futures in pending:
                failed = {k:v for k,v in g.items() if k not in futures or not futures[k].result()}
                if failed:
                    todo.append((b,failed))
            if not todo:
                break
            print('Rejected groups pending replacement',[list(g) for _,g in todo],flush=True)
        if todo:
            raise RuntimeError(('Unfilled routes',[list(g) for _,g in todo]))
    for b in p['batches']:
        data = {}
        for key in groups(b):
            if key in p['retained']:
                data[key] = p['retained'][key]
            else:
                data[key] = read(ROOT/'accepted'/(key+'.json'))
        dst = ROOT/'batches'/(b['prefix']+'.json')
        record = dict(batch=b,routes=data)
        if not dst.exists():
            write(dst,record)
        assert read(dst)==record
    write(ROOT/'collected.json',{str(f):digest(f) for folder in ['attempts','batches']
                                 for f in sorted((ROOT/folder).glob('*.json'))})
    print('PASS: all route groups',flush=True)


if __name__ == '__main__':
    collect()
