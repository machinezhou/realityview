"""Find replacements with simulator collision and white-model visibility tests, before capture."""
import os
from pathlib import Path
import sys

import numpy as np

from capture import c, launch, out
from collect24 import read,write,digest,guard
from expand.capture27 import measure,Unsuitable
from expand.inputs import template,ASSETS
from expand.plan import (Planner,TOWNS,VEHICLES,LIGHTS,SURVEY,CONFIG_SHA,SEED,scenario,track,
                         pattern,category,separated,footprint,axis,FIRST)
from geometry import snapshot
from coverage23 import trace
from rebuild.scene import SurveyRenderer

ORIGINAL=Path('runs/s27plan02')


def setup(client,town):
    world=client.load_world(town)
    config=world.get_settings()
    config.no_rendering_mode=True
    config.synchronous_mode=True
    config.fixed_delta_seconds=.1
    world.apply_settings(config)
    world.tick()
    assert world.get_map().name.split('/')[-1]==town
    return world


class Screen:
    def __init__(self):
        self.plan=Planner()
        self.rejected=[]
        self.selected=[]
        self.used=set()

    def remember(self,job,held=False):
        road,town=job['road'],job['town']
        pts=track(*road)
        self.plan.registry[town].add(pts)
        if held:
            self.plan.reserved[town].add(pts)
        self.used.add((town,*road))

    def test(self,world,renderer,job):
        names,poses=scenario(job)
        fleet=[]
        for name in names:
            item=self.plan.actors[name]
            fleet.append(dict(size=item['size'],base=item['base'],category=category(name,item)))
        moves=measure(world,job,fleet,poses)
        if job['split']=='train':
            path=trace([row[0].get_matrix() for row in moves])
            if not self.plan.registry[job['town']].free(path,.27):
                raise Unsuitable('actor-origin overlap')
        ref=template(job['town'])
        rig=dict(ref.rig,fleet=fleet[:1])
        # Only the ego and its static occluders. The full audit still covers every actor at 10 Hz.
        renderer.last={}
        for t in [0,99,*range(5,99,5)]:
            sr,_,view=snapshot(dict(poses=[moves[t][0].get_matrix()],ids=[1],frame=t,ns=t*10**8),rig)
            _,_,_,ids,_,attr=renderer.draw(sr,view)
            lamps=attr[:,:,0][ids==1]
            if not ((lamps==5).any() and (lamps==6).any()):
                raise Unsuitable(('hidden anchor',t))

    def options(self,task,town,limit,short=False):
        kind,j=task['kind'],task['index']
        rows=self.plan.rows[town]
        registry=self.plan.registry[town]
        reserved=self.plan.reserved[town]
        held=task['split']!='train'
        rng=self.plan.rng
        attempts=0
        for index in rng.sample(range(len(rows)),min(limit,len(rows))):
            road=rows[index]
            if short:
                # Independent unused stretches only. All prior traces, including longer
                # passes through these points, are still registered below.
                if road[4]<9.35:
                    continue
                road=[*road[:4],9.35 if task.get('layout',{}).get('type')=='merge' else 7.65]
            x,y,z,yaw,length=road
            if (town,*road) in self.used or (kind=='change' and not task.get('layout') and j%4<2 and length<11):
                continue
            pts=track(*road)
            if not registry.free(pts,.27,5.5 if held else 0) or not reserved.free(pts,margin=9.):
                continue
            sign=task.get('preferred_sign',1-2*((j//8+j)%2))
            for direction in ((sign,) if task.get('strict_sign') else (sign,-sign)):
                key=(kind,j,direction,length,str(task.get('layout')))
                if key not in self.plan.cache:
                    names,poses=pattern(kind,j,direction,length,task.get('layout'))
                    corners,basis=footprint(poses,[self.plan.actors[n]['size'] for n in names])
                    self.plan.cache[key]=corners[::3].reshape(-1,2) if separated(corners,basis) else None
                if self.plan.cache[key] is None:
                    continue
                xy=self.plan.cache[key]@axis(yaw).T+[x,y]
                if town=='Town04' and np.linalg.norm(xy-[285.,-210.],axis=1).min()<48:
                    continue
                if not np.all(np.abs(self.plan.roads[town].height(xy)-z)<.12):
                    continue
                yield dict(task,road=road,sign=direction,town=town,
                           weather=[rng.choice([19,28,45,57,70]),rng.randrange(360),
                                    rng.choice([15,40,75]),rng.choice([0,0,20,45])])
                attempts+=1
                if attempts>=(32 if town=='Town04' else 9):
                    return

    def alternatives(self,base,town):
        yield from self.options(base,town,3400 if town=='Town04' else 360)
        if base['split']!='train':
            return
        # A transverse crossing or two staggered vehicles can require three open lanes.
        # A cut-in and a two-lane convoy keep the same quota on narrower roads.
        layout={'change':'merge','far':'convoy'}.get(base['kind'])
        if layout:
            fallback=dict(base,layout=dict(type=layout))
            yield from self.options(fallback,town,3800 if town=='Town04' else 650)
        else:
            fallback=base
        yield from self.options(fallback,town,4500 if town=='Town04' else 700,short=True)

    def find(self,client,tasks,towns):
        pending=tasks.copy()
        for town in towns:
            allowed=[job for job in pending if town in job['maps']]
            if not allowed:
                continue
            w=setup(client,town)
            renderer=SurveyRenderer(template(town),ASSETS)
            try:
                for item in allowed:
                    base={k:v for k,v in item.items() if k!='maps'}
                    if 'fixed' in base:
                        options=[base['fixed']]
                    else:
                        options=self.alternatives(base,town)
                    for job in options:
                        try:
                            self.test(w,renderer,job)
                        except Unsuitable as exc:
                            self.rejected.append(dict(job=job,reason=str(exc)))
                            self.used.add((town,*job['road']))
                            continue
                        self.selected.append(job)
                        if job.get('variant'):
                            self.selected.append(variant(job))
                        self.remember(job,job['split']!='train')
                        pending.remove(item)
                        print(town,job['name'],len(self.selected),'accepted',len(self.rejected),'rejected',flush=True)
                        break
            finally:
                renderer.ctx.release()
        return pending


def variant(job):
    other=dict(job,group=job['name'],name=job['name']+'v')
    if job['variant']=='lamp':
        other.update(lamp='off',paired_with=job['name'])
    elif job['variant']=='empty':
        other['vacant']=True
    elif job['variant']=='sun':
        other['weather']=[68 if job['weather'][0]<40 else 19,*job['weather'][1:]]
    else:
        raise ValueError(job)
    return other


def save(screen,pending):
    write(out/'rejected.json',screen.rejected)
    write(out/'unfilled.json',pending)
    write(out/'jobs.json',screen.selected)
    write(out/'plan.json',dict(seed=SEED,config=CONFIG_SHA,vehicles=digest(VEHICLES),lights=digest(LIGHTS),
          roads=digest(SURVEY/'roads.json'),source=digest(Path(__file__)),request=digest(out/'request.json'),
          jobs=digest(out/'jobs.json'),pending=len(pending),skipped=len(screen.rejected)))


def main():
    meta=read(out/'request.json')
    client=c.Client('127.0.0.1',2200,worker_threads=3)
    client.set_timeout(90)
    screen=Screen()
    screen.plan.rng.seed(SEED+meta['round'])
    for j in meta['reserved']:
        screen.remember(j,True)
    for j in meta['old']:
        screen.remember(j)
    pending=screen.find(client,meta['tasks'],meta['order'])
    save(screen,pending)


def pilot(previous):
    old=[]
    passed=set()
    for d in previous:
        receipt=read(d/'receipt.json')
        for root in read(d/'plan.json')['batches']:
            for j in read(Path(root)/'batch.json')['jobs']:
                old.append(j)
                if j['name'] in receipt['passed']:
                    passed.add((j['kind'],j['index']))
    tasks=[]
    for kind,n in FIRST.items():
        for j in range(n):
            if (kind,j) not in passed:
                name=f'e27{kind}{j:03}r{len(previous)}'
                tasks.append(dict(name=name,kind=kind,index=j,split='train',maps=['Town04','Town03','Town01']))
    assert len(tasks)+len(passed)==40 and tasks
    return dict(tasks=tasks,reserved=read(ORIGINAL/'held.json'),old=old,round=len(previous),
                order=['Town04','Town03','Town01'])


def start(request):
    guard(4*10**9)
    from expand.adjust import rebalance
    rebalance(request,out)
    write(out/'request.json',request)
    os.environ['SCREEN27_CHILD']='1'
    launch(out,Path(__file__).resolve(),4*10**9)


if __name__=='__main__':
    if os.getenv('SCREEN27_CHILD'):
        main()
    elif sys.argv[1]=='pilot':
        start(pilot(list(map(Path,sys.argv[2:]))))
    else:
        start(read(Path(sys.argv[1])))
