"""Pin the final validation decision while the two simulator replays run."""
import argparse
from pathlib import Path

from diagnostics.real24_camera import local,read,save,sha


def selection(stage):
    result=read(stage/'result.json')
    history=result['history']
    if not (result['epoch']==25 and result['steps']==250000 and (stage/'final.pt').is_file()):
        raise ValueError('Training incomplete')
    assert [r['epoch'] for r in history]==[1,5,10,15,20,25]
    for row in history:
        assert read(stage/f"eval{row['epoch']}.json")==row
        valid=row['validation']
        assert row['score']==valid['mae']+valid['gradient']
    best=min(history,key=lambda row:row['score'])
    assert best['epoch']==result['best_epoch'] and best['score']==history[-1]['best']
    name=f"best{best['epoch']}.pt"
    checkpoint=sha(stage/name)
    assert 'best_sha' not in result or result['best_sha']==checkpoint
    return dict(best_epoch=best['epoch'],best_sha=checkpoint,score=best['score'],
                checkpoint=name,config=sha(stage/'config.json'),decision=sha(stage/'eval25.json'),
                final=sha(stage/'final.pt'),epoch=25,steps=250000)


def infer(root,out):
    from diagnostics.real24_infer import replay
    stage=Path('runs/m24train01')
    spec=selection(stage)
    assert read(stage/'config.json')['seed']==4127
    # replay() takes a checkpoint directory. Keep a local read-only reference
    # and the selection facts only. This does not certify either simulator replay.
    pointer=out/'selection'
    pointer.mkdir()
    (pointer/spec['checkpoint']).hardlink_to(stage/spec['checkpoint'])
    save(pointer/'result.json',dict(**spec,selector=sha(Path(__file__))))
    replay(root,out,pointer)
    assert sha(stage/spec['checkpoint'])==read(out/'config.json')['checkpoint']==spec['best_sha']


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('out')
    args=parser.parse_args()
    infer(local(args.input),local(args.out))
