"""Run once from the project root after starting the bounded AV2 download."""
import sys, subprocess, os, json, time
from core import DATA,RUN,ROOT,sha,read,put,room
ft=ROOT/'work/scripts/pi3ft'
def call(*cmd):
    subprocess.run(list(map(str,cmd)),check=True,cwd=ROOT)
def record(event):
    print(event,time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
    with (RUN/'events.jsonl').open('a') as f: print(json.dumps(dict(event=event,at=time.time())),file=f)
def wait_for(log):
    p=RUN/'logs'/log/'execution.json'
    while True:
        try:m=read(p)
        except json.JSONDecodeError:
            time.sleep(1)
            continue
        if 'exit_code' in m:
            if m['exit_code']:raise RuntimeError((log,m['exit_code'],m['stop_reason']))
            return
        if time.time()>m['started_unix']+m['timeout_s']+120:raise TimeoutError(log)
        time.sleep(30)
def run():
    assert len(read(RUN/'anchors.json'))==32
    assert len(read(DATA/'carla/split.json')['train'])==60
    assert not (RUN/'train').exists()
    record('waiting for public AV2')
    wait_for(sys.argv[1] if len(sys.argv)>1 else 'download')
    assert (DATA/'av2/split.json').exists()
    room(70*10**9)
    record('prepare')
    cpu=os.environ['CPU']
    call(cpu,'-B','work/scripts/bounded_run.py','--name','pi3ft1/logs/prepare','--kind','setup','--',cpu,'-u',ft/'prepare.py')
    for stage in ['train','validation']:
        room(35*10**9)
        record(stage)
        call('bash',ft/'stage.sh',stage)
    for stage in ['predict','source','render','score']:
        record(stage)
        for route in ('straight','turn'):
            room(15*10**9)
            if stage=='render':
                call('bash','work/scripts/follow8/run.sh',route,'pi3ft1','render')
            else:
                call('bash',ft/'stage.sh',stage,route)
    record('finished')
if __name__=='__main__':
    try:run()
    except BaseException:
        record('stopped')
        raise
