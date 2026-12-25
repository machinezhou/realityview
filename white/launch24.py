"""Hand off verified stage 2.4 data to one bounded training job. No restarts or cleanup."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

from collect24 import ROOT, LIMITS, digest, guard, plan, read, write


def await_inputs(dirs):
    while True:
        complete = True
        for folder in dirs:
            try:
                status = read(folder/'execution.json')
            except json.JSONDecodeError:
                # The executor replaces the initial record with exit fields at teardown.
                time.sleep(1)
                status = read(folder/'execution.json')
            if status.get('exit_code',0) or status.get('stop_reason'):
                raise RuntimeError(f'{folder} did not complete, see stdout.log')
            if 'exit_code' not in status:
                complete = False
                if time.time()>status['started_unix']+status['timeout_s']+120:
                    raise TimeoutError(str(folder))
        if complete:
            return
        time.sleep(30)


def sources():
    paths = sorted(Path('white').glob('*.py'))+[LIMITS,Path('work/scripts/bounded_run.py')]
    return {str(f):digest(f) for f in paths}


def launch(queue,collector,prepare,name):
    jobs = [Path('runs')/s for s in (collector,prepare)]
    dest = Path('runs')/name
    assert not dest.exists()
    cmd = [sys.executable,'-B','work/scripts/bounded_run.py','--name',name,'--',
           '.conda/envs/white_fit/bin/python','-B','white/multi_train.py',
           str(dest),str(ROOT/'pairs'),'--expanded','--medium','--stage24']
    frozen=sources()
    assert read(ROOT/'plan.json')==plan()
    write(queue/'submitted.json',dict(submitted=time.time(),jobs=list(map(str,jobs)),
          command=cmd,sources=frozen,plan=digest(ROOT/'plan.json'),seed=4127,
          init='random',grid='40000 train, 1000 validation, full M',max_epochs=25))
    print('Waiting for two bounded setup jobs',flush=True)
    await_inputs(jobs)
    assert sources()==frozen and read(ROOT/'plan.json')==plan()
    data=read(ROOT/'prepared.json')
    assert len(data['clips'])==300 and data['plan']==digest(ROOT/'plan.json')
    coverage=read(ROOT/'coverage.json')
    assert not coverage['overlap']
    assert coverage['summary']['train']['frames']==40000
    assert coverage['summary']['validation']['frames']==1000
    assert all(digest(Path(k))==v for k,v in data['sources'].items())
    assert not dest.exists()
    write(queue/'ready.json',dict(time=time.time(),project_bytes=guard(35_000_000_000),
                                  prepared=digest(ROOT/'prepared.json')))
    print('Launching one bounded run',flush=True)
    subprocess.run(cmd,check=True)
    final=read(dest/'result.json')
    assert final['steps']==10000*final['epoch']
    assert 1<=final['best_epoch']<=final['epoch']<=25
    assert read(dest/'checked.json')['prefix_delta']<1e-5
    for tag in ('best','final'):
        assert len(final[tag])==410
        assert len(list((dest/tag).glob('*.mp4')))==410
        checkpoint='final.pt' if tag=='final' else f"best{final['best_epoch']}.pt"
        assert final[tag+'_sha']==digest(dest/checkpoint)
    write(queue/'completed.json',dict(finished=time.time(),result=digest(dest/'result.json'),
          epoch=final['epoch'],best_epoch=final['best_epoch'],reason=final['reason'],
          steps=final['steps'],visual_review='NOT_RUN'))
    print('Training and export complete, visual assessment pending',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('queue','collector','prepare','name'):
        parser.add_argument(key)
    args=parser.parse_args()
    for key in vars(args).values():
        assert key.isalnum()
    directory=Path('runs')/args.queue
    directory.mkdir()
    try:
        launch(directory,args.collector,args.prepare,args.name)
    except BaseException as exc:
        write(directory/'failed.json',dict(time=time.time(),error=repr(exc)))
        raise
