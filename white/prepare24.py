"""Audit candidate groups, verify 400 train + 10 validation clips and seal inputs."""
from collections import Counter
from pathlib import Path
import os
import subprocess
import sys

import numpy as np

from collect24 import ROOT, OLD, PREVIOUS, read, digest, guard, write, plan, groups, members
from coverage23 import trace, overlap


def verify_pair(src,dst,omit):
    audit = read(dst/'audit.json')
    manifest = read(dst/'manifest.json')
    assert audit['frames']==len(manifest['frames'])==100 and manifest['source']==str(src)
    assert manifest['omit_traffic']==omit
    for key in ('manifest','inputs','review'):
        assert audit[key]==digest(dst/(key+'.json'))
    assert audit['optical']==digest(dst/'optical_hashes.json')
    assert len(list((dst/'input').glob('*.npz')))==100
    return dict(src=str(src),dst=str(dst),audit=digest(dst/'audit.json'),
                supervision=digest(dst/'supervision.json'))


def qualify(batch,raw,events):
    """Keep all attempts. Only publish a whole, verified single-track family."""
    route = events[0][1]
    receipt = ROOT/'accepted'/(route+'.json')
    result = {}
    for name,base,omit in members(batch,events):
        src = raw/base
        dst = ROOT/'attempts'/raw.name/name
        log = ROOT/'logs'/(raw.name+'_'+name+'.log')
        rejection = log.with_suffix('.rejected')
        if rejection.exists():
            assert digest(log)==read(rejection)['log']
            return False
        if not (dst/'audit.json').is_file():
            guard(8_000_000_000)
            dst.parent.mkdir(exist_ok=True)
            with log.open('x') as stream:
                rc = subprocess.run([sys.executable,'-B',__file__,'clip',str(src),str(dst),str(int(omit))],
                                    stdout=stream,stderr=subprocess.STDOUT).returncode
            if rc==42:
                write(rejection,dict(route=route,log=digest(log)))
                return False
            if rc:
                raise RuntimeError(log)
        result[name] = verify_pair(src,dst,omit)
    if not receipt.exists():
        write(receipt,result)
    assert read(receipt)==result
    return True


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


def coverage(p):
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
    original = read(Path('runs/s23train/config.json'))['clips']
    original_towns = Counter(c['map'] for c in original if c['split']=='train')
    assert summary['train']['towns']==original_towns+Counter(p['allocation']['clips'])
    assert summary['train']['frames']==40000 and summary['validation']['frames']==1000
    assert summary['validation']['routes']==8
    new_routes = {(row['town'],row['route']) for name,row in records.items()
                  if (ROOT/'pairs'/name).exists()}
    assert Counter(t for t,_ in new_routes)==p['allocation']['routes']
    assert summary['validation']['towns']=={'Town05':10}
    assert summary['train']['routes']==320
    print(summary,flush=True)


def seal():
    p = read(ROOT/'plan.json')
    assert p==plan()
    inventory = read(ROOT/'collected.json')
    assert all(digest(Path(f))==h for f,h in inventory.items())
    verified = {}
    for b in p['batches']:
        path = ROOT/'batches'/(b['prefix']+'.json')
        assert str(path) in inventory
        record = read(path)
        assert record['batch']==b and record['routes'].keys()==groups(b).keys()
        for route,events in groups(b).items():
            items = record['routes'][route]
            assert set(items)=={n for n,_,_ in members(b,events)}
            assert len({Path(x['src']).parent for x in items.values()})==1
            if route in p['retained']:
                assert items==p['retained'][route]
            for name,base,omit in members(b,events):
                row = items[name]
                dst,src = Path(row['dst']),Path(row['src'])
                assert name not in verified and dst.name==name and src.name==base
                assert verify_pair(src,dst,omit)==row
                rig = read(src.parent/'rig.json')
                assert rig['map']==b['town'] and rig['split']=='train'
                assert rig['fleet'][1]['model']==b['model']
                assert next(e for e in events if e[0]==base) in read(src.parent/'plan.json')['settings']
                if route not in p['retained']:
                    receipt = ROOT/'attempts'/(src.parent.name.removeprefix(ROOT.name+'_')+'.json')
                    assert str(receipt) in inventory
                    capture = read(receipt)
                    assert capture['raw']==str(src.parent) and base in capture['finished']
                    assert capture['tracks']==digest(src.parent/'tracks.json')
                    assert dst==ROOT/'attempts'/src.parent.name/name
                else:
                    assert dst==PREVIOUS/'pairs'/name
                link = ROOT/'pairs'/name
                if not link.is_symlink():
                    link.symlink_to(os.path.relpath(dst,link.parent),target_is_directory=True)
                assert link.resolve(strict=True)==dst.resolve(strict=True)
                verified[name] = row
    assert set(x.name for x in (ROOT/'pairs').iterdir())==set(verified) and len(verified)==300
    coverage(p)
    write(ROOT/'prepared.json',dict(clips=verified,plan=digest(ROOT/'plan.json'),
          collected=digest(ROOT/'collected.json'),coverage=digest(ROOT/'coverage.json'),
          sources={str(f):digest(f) for f in Path('white').glob('*.py')},
          cache='npz-deflate-1-bitwise-verified',project_bytes=guard(35_000_000_000)))
    print('PASS: 40000 train + 1000 validation',flush=True)


if __name__=='__main__':
    if sys.argv[1]=='clip':
        from multi_pair import process,RouteRejected
        try:
            process(Path(sys.argv[2]),Path(sys.argv[3]),bool(int(sys.argv[4])),compressed=True)
        except RouteRejected as exc:
            print('Rejected',exc)
            sys.exit(42)
    elif sys.argv[1]=='seal':
        seal()
    else:
        raise ValueError(sys.argv[1])
