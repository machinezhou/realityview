"""Wait for completed capture receipts, freeze sources, submit exactly one bounded run."""
from pathlib import Path
import subprocess
import sys
import time

from collect24 import digest, guard, read, write
from side.plan_side import BASE_HASH


def sources():
    paths = [Path('work/configs/resource_limits.json'), Path('work/scripts/bounded_run.py')]
    for root in [Path('white'),Path('white/side')]:
        paths.extend(sorted(root.glob('*.py')))
    return {str(p):digest(p) for p in paths}


def start(name,batches):
    assert name.isalnum() and all(k.isalnum() for k in batches)
    dest = Path('runs')/name
    queue = Path('runs')/(name+'Queue')
    assert not dest.exists()
    queue.mkdir()
    roots = [Path('runs')/k for k in batches]
    cmd = ['/usr/bin/python3','-B','work/scripts/bounded_run.py','--name',name,'--kind','model','--',
           '.conda/envs/white_fit/bin/python','-B','white/side/train_side.py',str(dest),*map(str,roots)]
    frozen = sources()
    write(queue/'submitted.json',dict(time=time.time(),cmd=cmd,source=frozen,parent=BASE_HASH,
                                      init='best10.pt with optimizer',seed=4127))
    try:
        for root in roots:
            while 'exit_code' not in read(root/'execution.json'):
                time.sleep(45)
        last = read(roots[-1]/'execution.json')
        assert last['exit_code']==0 and not last['stop_reason']
        receipt = read(roots[-1]/'receipt.json')
        plan = read(roots[-1]/'plan.json')
        assert receipt['plan']==digest(roots[-1]/'plan.json')
        clips = [p.parent.name for root in roots for p in (root/'pairs').glob('*/audit.json')]
        assert sorted(receipt['complete']+plan['accepted'])==sorted(clips)
        assert len(clips)==len(set(clips))==42
        assert sources()==frozen and not dest.exists()
        write(queue/'ready.json',dict(time=time.time(),used=guard(32*10**9),clips=sorted(clips)))
        subprocess.run(cmd,check=True)
        result = read(dest/'result.json')
        assert result['updates']==15000 and result['steps']==115000
        assert result['config']==digest(dest/'config.json')
        assert read(dest/'checked.json')['prefix_delta']<1e-5
        for tag,filename in [('best',f"best{result['best_epoch']}.pt"),('final','final.pt')]:
            assert digest(dest/filename)==result[tag+'_sha'] and len(result[tag])==452
        write(queue/'complete.json',dict(time=time.time(),result=digest(dest/'result.json')))
    except BaseException as error:
        write(queue/'failed.json',dict(time=time.time(),error=repr(error)))
        raise


if __name__=='__main__':
    start(sys.argv[1],sys.argv[2:])
