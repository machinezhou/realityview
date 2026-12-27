"""Bounded cohort allocation from accepted receipts. Never overwrite or replay a failed route."""
from collections import Counter
from pathlib import Path
import random
import subprocess
import sys

from collect24 import read,write,digest,guard
from expand.plan import FIRST,HELD,TOTAL,SEED,TOWNS
from expand.catalog import load_batch,summary

ORIGINAL=Path("runs/s27plan02")

VARIANTS=dict(traffic=60,parking=40,change=20,far=0,vru=0,large=0)


def work(kind,j):
    i=j-FIRST[kind]
    task=dict(kind=kind,index=j,split='train',slot=f'{kind}{j:03}')
    if i<VARIANTS[kind]:
        task['variant']=('lamp' if kind=='traffic' else
                         ('empty' if i%2==0 else 'sun') if kind=='parking' else 'sun')
    if kind=='change' and i%5!=0:
        # Approach from both sides; v=0 headings get dedicated straight-follow exposure.
        yaw=[45,90,135,180,-135,-90,-45][(i-i//5-1)%7]
        task['layout']=dict(type='cross',yaw=yaw)
    elif kind=='parking':
        task['layout']=dict(type='park',yaws=[i%8*45,((i+3)%8)*45])
        task['preferred_sign']=1-2*((i//8)%2)
    elif kind=='far':
        cells=[(k%3-1,k//3*45) for k in range(24)]
        task['layout']=dict(type='distant',cells=[cells[i%24],cells[(i+10)%24]])
    return task


def requests():
    by_round=[[] for _ in range(5)]
    for kind,total in TOTAL.items():
        for j in range(FIRST[kind],total-VARIANTS[kind]):
            t=work(kind,j)
            by_round[(j-FIRST[kind])%5].append(t)
    assert sum(1+('variant' in t) for b in by_round for t in b)==480
    return by_round


def prior(folders):
    rows=[s for d in folders for s in load_batch(d)]
    jobs=[read(Path(s['src'])/'job.json') for s in rows]
    done=set()
    held=read(ORIGINAL/'held.json')
    for j in jobs:
        if 'slot' in j:
            done.add(j['slot']+('v' if 'group' in j else ''))
            if j['split']!='train':
                held.append(j)
    return rows,jobs,done,held


def allocate(round_id,attempt,folders):
    rows,jobs,done,held=prior(folders)
    rng=random.Random(SEED+round_id*100+attempt)
    tasks=[]
    suffix=f'b{round_id}a{attempt}'
    counts=Counter(j['town'] for j in jobs if j['split']=='train')
    if round_id==0:
        for job in read(ORIGINAL/'held.json'):
            slot=job['name']
            if slot in done:
                continue
            task=dict(slot=slot,split=job['split'],kind=job['kind'],index=job['index'],
                      name=slot+suffix,maps=['Town03','Town04','Town01','Town02'])
            if attempt==0:
                task.update(maps=[job['town']],fixed=dict(job,slot=slot,name=slot+suffix))
            tasks.append(task)
    else:
        for task in requests()[round_id-1]:
            slot=task['slot']
            if slot in done and ('variant' not in task or slot+'v' in done):
                continue
            if slot in done or slot+'v' in done:
                # Keep an accepted singleton, fill the other place with a fresh group.
                original=next(j for j in jobs if j.get('slot')==slot)
                if slot not in done:
                    raise ValueError(('orphan variant',original['name']))
                task.pop('variant')
                task.update(slot=slot+'v')
            name='e27'+task['slot']+suffix
            maps=['Town04']
            if round_id<=3 and attempt==0:
                if task['kind'] in ['traffic','change','vru','large'] and counts['Town01']<36 and rng.random()<.25:
                    maps.insert(0,'Town01')
                if task['kind']=='traffic' and counts['Town02']<7 and rng.random()<.16:
                    maps.insert(0,'Town02')
                if counts['Town03']<116 and rng.random()<.52:
                    maps.insert(0,'Town03')
            if attempt>0:
                maps=['Town01','Town03','Town04']
            tasks.append(dict(task,name=name,maps=maps))
    # Holdout choices use only collision, visibility anchors and route distance.
    rng.shuffle(tasks)
    tasks.sort(key=lambda x:x['kind'] not in ('large','far','change'))
    return dict(round=round_id*100+attempt+20,order=['Town02','Town01','Town03','Town04'],
                tasks=tasks,reserved=held,old=[j for j in jobs if j['split']=='train'],
                references={str(d):digest(d/'receipt.json') for d in folders})


def run(out,folders,first,last):
    guard(370*10**9 if first==0 else 145*10**9)
    for rnd in range(first,last+1):
        for attempt in range(4):
            req=allocate(rnd,attempt,folders)
            if not req['tasks']:
                break
            tag=out.name.removeprefix('s27')+f'R{rnd}A{attempt}'
            path=out/(tag+'.json')
            write(path,req)
            print('cohort',rnd,'attempt',attempt,'groups',len(req['tasks']),flush=True)
            with (out/(tag+'.log')).open('x') as log:
                ret=subprocess.run(['bash','white/expand/batch.sh',tag,str(path)],stdout=log,stderr=subprocess.STDOUT)
            plan=Path('runs/s27screen'+tag)/'plan.json'
            if plan.exists() and not read(plan.parent/'jobs.json'):
                continue
            ret.check_returncode()
            folder=Path('runs/s27match'+tag)
            folders.append(folder)
            rows=[s for d in folders for s in load_batch(d)]
            result=summary(rows)
            write(out/(tag+'-coverage.json'),result)
            write(out/(tag+'-folders.json'),[str(d) for d in folders])
            print('accepted',result['splits'],result['near_budget'],flush=True)
        if allocate(rnd,4,folders)['tasks']:
            raise RuntimeError(('remaining slots',rnd))
        write(out/f'round{rnd}.json',[str(d) for d in folders])
    write(out/'completed.json',[str(d) for d in folders])


if __name__=='__main__':
    run(Path(sys.argv[1]),list(map(Path,sys.argv[4:])),int(sys.argv[2]),int(sys.argv[3]))
