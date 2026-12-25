"""Build the 300 additional clips, audit 400 train + 10 validation and seal inputs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from collect24 import ROOT, OLD, read, digest, guard, write, plan
from coverage23 import trace, overlap


def prepare(src, omit=False):
    name = src.name+('_missing' if omit else '')
    dst = ROOT/'pairs'/name
    if not (dst/'audit.json').exists():
        assert not dst.exists(), dst
        guard(8_000_000_000)
        # One process per clip releases its EGL context at exit.
        with (ROOT/'logs'/(name+'.log')).open('x') as log:
            subprocess.run([sys.executable,'-B',__file__,'clip',str(src),str(dst),str(int(omit))],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    audit = read(dst/'audit.json')
    manifest = read(dst/'manifest.json')
    assert audit['frames']==100 and manifest['source']==str(src)
    assert manifest['omit_traffic']==omit
    assert audit['manifest']==digest(dst/'manifest.json')
    assert audit['inputs']==digest(dst/'inputs.json')
    return name,dict(audit=digest(dst/'audit.json'),supervision=digest(dst/'supervision.json'))


def describe(dst):
    meta = read(dst/'manifest.json')
    src = Path(meta['source'])
    rig = read(src.parent/'rig.json')
    setting, = [e for e in read(src.parent/'plan.json')['settings'] if e[0]==src.name]
    poses, requests, states = [], [], []
    for i in range(100):
        poses.append(read(src/f'{i:03}.json')['poses'][0])
        request = read(src/f'{i:03}_labels.json')['request']
        if len(request)>1:
            cmd = request[1]
            state = read(src/f'{i:03}_optical2.json')['actors'][1]['state']
            if all(cmd[1:]) and state[1]!=state[2]:
                state[1:]=[None,None]
            requests.append(cmd)
            states.append(state)
    # Count an optically resolved request once even if multiple blinks occur.
    resolved = [0]*3
    for k in range(3):
        active=False
        for cmd, state in zip(requests,states):
            if not cmd[k]:
                active=False
            elif not active and state[k] is True:
                active=True
                resolved[k]+=1
    yaw = np.unwrap(np.arctan2(np.array(poses)[:,1,0],np.array(poses)[:,0,0]))
    row = dict(town=rig['map'],split=rig['split'],route=str(src.parent/setting[1]),
               model=rig.get('fleet',[{},dict(model='tesla.model3')])[1]['model'] if requests else None,
               setting=setting,omit=meta.get('omit_traffic',False),turn=float(np.degrees(np.ptp(yaw))),
               resolved_requests=resolved)
    return row,trace(poses)


def coverage():
    records, routes, duplicate = {}, {}, []
    for folder in [OLD/'pairs',ROOT/'pairs']:
        for audit in sorted(folder.glob('*/audit.json')):
            name = audit.parent.name
            assert name not in records
            row, pts = describe(audit.parent)
            records[name] = row
            key = row['route']
            if key in routes:
                np.testing.assert_allclose(pts,routes[key][2],atol=.001,rtol=0)
                continue
            for town, other, path in routes.values():
                if town!=row['town'] or np.linalg.norm(pts[0]-path[0])>len(pts)+len(path)+4:
                    continue
                value = overlap(pts,path)
                if value>=.30:
                    duplicate.append([name,other,value])
            routes[key] = (row['town'],name,pts)
    summary = {}
    for split in ['train','validation']:
        data=[r for r in records.values() if r['split']==split]
        groups=Counter(r['route'] for r in data)
        summary[split]=dict(clips=len(data),frames=100*len(data),routes=len(groups),
                            towns=Counter(r['town'] for r in data),largest_group=max(groups.values()),
                            lead=Counter(r['model'] or 'none' for r in data),
                            resolved_requests=np.sum([r['resolved_requests'] for r in data],axis=0).tolist())
    write(ROOT/'coverage.json',dict(summary=summary,records=records,overlap=duplicate))
    assert not duplicate, duplicate
    assert summary['train']['towns']=={f'Town{i:02}':100 for i in range(1,5)}
    assert summary['validation']['towns']=={'Town05':10}
    assert summary['train']['routes']==320
    print(summary,flush=True)


def wait_for(path, collector):
    while not path.is_file():
        status=read(collector/'execution.json')
        if 'exit_code' in status:
            if path.is_file():
                break
            raise RuntimeError(('Collection stopped before',path,status['exit_code']))
        time.sleep(10)


def run(collector):
    p=read(ROOT/'plan.json')
    assert p==plan()
    verified={}
    with ThreadPoolExecutor(2) as workers:
        for batch in p['batches']:
            receipt=ROOT/'batches'/(batch['prefix']+'.json')
            wait_for(receipt,collector)
            record=read(receipt)
            assert record['batch']==batch
            raw=Path(record['raw'])
            assert digest(raw/'tracks.json')==record['tracks']
            reuse=record.get('reuse',{})
            assert reuse==p['recovery']['reuse'].get(batch['prefix'],{})
            sources=[Path(reuse.get(e[0],raw))/e[0] for e in batch['events']]
            for name,info in workers.map(prepare,sources):
                verified[name]=info
            # Derived SR-only omissions use the original clip's verified optical records.
            for name in batch['omit']:
                key,info=prepare(Path(reuse.get(name,raw))/name,True)
                verified[key]=info
            print('Audited',batch['prefix'],len(verified),flush=True)
    wait_for(ROOT/'collected.json',collector)
    assert len(verified)==300 and len(read(ROOT/'collected.json'))==48
    for name,h in read(ROOT/'collected.json').items():
        assert digest(ROOT/'batches'/name)==h
    coverage()
    write(ROOT/'prepared.json',dict(clips=verified,plan=digest(ROOT/'plan.json'),
          collected=digest(ROOT/'collected.json'),coverage=digest(ROOT/'coverage.json'),
          sources={str(p):digest(p) for p in Path('white').glob('*.py')},
          cache='npz-deflate-1-bitwise-verified',project_bytes=guard(35_000_000_000)))
    print('PASS: 40000 train + 1000 validation',flush=True)


if __name__=='__main__':
    if sys.argv[1]=='clip':
        from multi_pair import process
        process(Path(sys.argv[2]),Path(sys.argv[3]),bool(int(sys.argv[4])),compressed=True)
    else:
        run(Path(sys.argv[1]))
