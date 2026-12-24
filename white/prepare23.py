"""Generate independent caches in the new stage, preserving frozen 2.2 records."""
import os,time,json,subprocess,sys
from pathlib import Path
from collect23 import root,jobs

def items():
    for path in sorted(Path('runs/multi_pairs02').glob('*/audit.json')):
        yield Path(json.loads((path.parent/'manifest.json').read_text())['source']),False
    for town,i,j,b in jobs():
        path=root/f's23m{i+1}b{j}.json'
        if not path.exists():continue
        rec=json.loads(path.read_text())
        assert rec['batch']['events']==b['events']
        for row in b['events']:
            src=Path(rec['directory'])/row[0]
            yield src,False
            if row[0] in ('m2r04','m4r04'):yield src,True

def prepare(src,omit):
    name=src.name+('_missing' if omit else '')
    dst=root/'pairs'/name
    if (dst/'audit.json').exists():return
    assert not dst.exists(),dst
    with (root/(name+'.log')).open('x') as f:
        subprocess.run([sys.executable,'-B','-c',
            'import sys;sys.path.insert(0,"white");from multi_pair import process,Path;process(Path(sys.argv[1]),Path(sys.argv[2]),bool(int(sys.argv[3])))',
            str(src),str(dst),str(int(omit))],stdout=f,stderr=f,check=True)
    print(name,flush=True)

if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    # Derived missing-traffic clips must follow their original optical files.
    with ThreadPoolExecutor(2) as pool:
        while True:
            todo=list(items())
            list(pool.map(lambda x:prepare(*x),[x for x in todo if not x[1]]))
            for src,omit in todo:
                if omit:prepare(src,omit)
            if len(todo)==106:break
            if not Path('/proc',sys.argv[1]).exists() and len(list(items()))==len(todo):break
            time.sleep(15)
