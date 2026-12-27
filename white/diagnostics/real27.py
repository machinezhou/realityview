"""Replay exactly the prior public-road transfers. All inputs and evidence stay private."""
from pathlib import Path
import sys

import numpy as np

from collect24 import guard
from diagnostics.appearance import analyze
from diagnostics.real24_camera import local,read,save,sha
from diagnostics.real24_infer import replay
from diagnostics.real24_review import write_video
from diagnostics.side_replay import compatible
from diagnostics.report27 import verify


def compare(stage,out):
    guard(14*10**9)
    private=Path.cwd()/'private'
    cfg,selection=verify(stage)
    assert selection['within_tolerance']
    manifest=local(out/'execution.json')
    assert read(manifest)['kind']=='model'
    candidates={}
    for config in private.rglob('model/config.json'):
        spec=read(local(config))
        if spec.get('checkpoint')!=cfg['checkpoint'] or 'input_sha' not in spec:
            continue
        folder=config.parent
        if (folder/'full.npy').exists() and (folder/'result.json').exists():
            candidates.setdefault(spec['input_sha'],[]).append(folder)
    rows=[]
    for path in sorted(private.rglob('road08/sealed.json')):
        previous=candidates.get(sha(local(path)),[])
        if not previous:
            continue
        root=path.parent
        base=root.parent
        old=previous[0]
        sources=[old/'full.npy',old/'config.json',old/'result.json']
        fingerprint=[sha(local(p)) for p in sources]
        dst=out/f'sequence{len(rows)+1}'
        dst.mkdir()
        new=dst/'continued'
        new.mkdir()
        (new/'execution.json').symlink_to(manifest)
        replay(root,new,stage)
        a,b=read(old/'config.json'),read(new/'config.json')
        assert a['updates']==b['updates']==0
        assert b['checkpoint']==selection['best_sha']
        assert all(a[k]==b[k] for k in ('input_sha','source','rig','reset','precision','seed','cuda','torch'))
        meta=read(path)
        runs=[old,new]
        frames=[np.load(local(d/'full.npy'),mmap_mode='r') for d in runs]
        lossless=write_video(dst/'raw.mp4',frames,meta['times'])
        preview=compatible(dst/'raw.mp4',dst/'comparison.mp4',meta['times'])
        # Independent observations only enter after both full movies are sealed.
        analyze(base,root,local(base/'roadobs03'),local(base/'roadeval08'),runs,dst)
        assert fingerprint==[sha(local(p)) for p in sources]
        row=dict(times=meta['times'],input=sha(path),models=[a['checkpoint'],b['checkpoint']],
                 display=preview,lossless=lossless,independent=sha(dst/'appearance.json'),
                 effects=[{k:float(np.mean(v)) for k,v in read(d/'result.json')['delta'].items()} for d in runs])
        save(dst/'check.json',row)
        rows.append(sha(dst/'check.json'))
    assert len(rows)==2
    save(out/'result.json',dict(records=rows,source=sha(Path(__file__)),updates=0))


if __name__=='__main__':
    compare(Path(sys.argv[1]),local(sys.argv[2]))
