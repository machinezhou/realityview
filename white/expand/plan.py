"""Arrange scripted trajectories on measured road surfaces, before any RGB capture."""
from collections import Counter
from pathlib import Path
import random
import sys

import numpy as np

from collect23 import models
from collect24 import read, write, digest
from expand.roads import TOWNS, SEED, Registry, Roads, axis, track, CONFIG_SHA

TOTAL = dict(traffic=160,parking=140,change=100,far=80,vru=20,large=20)
FIRST = dict(traffic=12,parking=10,change=8,far=4,vru=3,large=3)
HELD = dict(traffic=2,parking=2,change=2,far=2,vru=1,large=1)
VEHICLES = Path('runs/s27cars01/catalog.json')
LIGHTS = Path('runs/s27lights01/lamps.json')
SURVEY = Path('runs/s27roads02')
CARS = ('audi.a2','audi.etron','chevrolet.impala','dodge.charger_police','ford.crown',
        'ford.mustang','jeep.wrangler_rubicon','lincoln.mkz_2017','mercedes.coupe_2020',
        'mini.cooper_s_2021','nissan.patrol','nissan.patrol_2021','seat.leon','toyota.prius',
        'volkswagen.t2','volkswagen.t2_2021','nissan.micra','dodge.charger_police_2020',
        'mini.cooper_s','citroen.c3',*models)
HEAVY = ('carlamotors.european_hgv','mitsubishi.fusorosa','ford.ambulance',
         'tesla.cybertruck','mercedes.sprinter','carlamotors.firetruck')
RIDERS = ('bh.crossbike','kawasaki.ninja','diamondback.century','harley-davidson.low_rider',
          'gazelle.omafiets','yamaha.yzf')
EGO = 'tesla.model3'


def category(model,info):
    if model.startswith('walker.'):
        return 'pedestrian'
    if model in RIDERS:
        return 'rider' if info['attributes']['base_type']=='bicycle' else 'motorcycle_rider'
    if model=='tesla.cybertruck':
        return 'pickup'
    kind = info['attributes']['base_type'].lower()
    if kind in ('van','truck','bus'):
        return kind
    if model in ('audi.a2','mini.cooper_s','mini.cooper_s_2021','seat.leon','citroen.c3','nissan.micra'):
        return 'hatchback'
    if model in ('audi.tt','ford.mustang','mercedes.coupe_2020'):
        return 'coupe'
    return 'suv' if info['size'][2]>1.65 else 'sedan'


def pattern(kind,j,sign,length,layout=None):
    """Return local x,y,yaw [m,m,degrees], with +y to CARLA right."""
    u = np.linspace(0.,1.,100)
    x = length*u
    def path(a,b,yaw=0.):
        return np.stack(np.broadcast_arrays(a,b,yaw,u)[:3],axis=-1)
    ego = path(x,0.)
    lane = sign*(3.30+.15*(j%4))
    first,second = models[j%4],CARS[(7*j+list(TOTAL).index(kind))%len(CARS)]
    if kind=='traffic':
        a = path(x+5.85+.4*(j%4)+.25*np.sin(2*np.pi*u),0)
        mode = j%5
        if mode==4:
            b = path(length*.70+2.-.64*length*u,lane,180.)
        else:
            slide = (u-.5)*[1.,8.,-7.,3.][mode]
            b = path(x+slide+.35+(j%3)*.32,lane)
    elif kind=='parking':
        angle = [90,45,135,0,-45,180,-90,-135][j%8]
        offset = sign*((4.70+.2*(j%3)) if angle%180 else 3.45)
        a = path(.26*length,offset,angle)
        b = path(.26*length+6.55,offset,angle+180*(j%2))
        first = CARS[(j*5+6)%len(CARS)]
    elif kind=='change':
        # A gentle lane change alongside another car, or a slow transverse pass.
        f = .5-.5*np.cos(np.pi*u)
        if j%4 in (0,1):
            phase = f if j%4 else 1-f
            y = lane*phase
            a = path(x+6.65,y,np.degrees(np.arctan2(np.gradient(y),np.gradient(x))))
            b = path(x+.35,lane)
        else:
            angle = [45.,90.,135.,-45.,-90.,-135.][(j//4*2+j%2)%6]
            dy = 6.8*(u-.5)*np.sign(np.sin(np.deg2rad(angle)))
            a = path(length+5.5+dy/np.tan(np.deg2rad(angle)),dy,angle)
            b = path(x+.45,lane)
    elif kind=='far':
        angle = (j//3%8)*45
        long = 24.+(j*7%16)+(6 if j%11==9 else 0)
        lateral = (j%3-1)*3.55
        a = path(11.25+j%5+.31*length, -sign*3.35 if not lateral else 0., (j//6%8)*45)
        b = path(long+.31*length,lateral,angle)
    elif kind=='large':
        second = HEAVY[j%len(HEAVY)]
        a = path(x+7.25,0.)
        b = path(x+1.8+2*u,sign*(4.25 if j%len(HEAVY)==1 else 3.85))
    elif kind=='vru':
        first = RIDERS[j%len(RIDERS)]
        second = 'walker.pedestrian.'+['0001','0002','0004','0005'][j%4]
        a = path(x-1.25+4.5*u,sign*2.6)
        b = path(length+5.6,sign*(3.4-4.45*u),-sign*90.)
    else:
        raise ValueError(kind)
    paths=np.stack([ego,a,b],axis=1)
    if layout:
        from expand.arrange import arrange
        paths=arrange(layout,length,sign,paths)
    return [EGO,first,second],paths


def footprint(poses,sizes):
    a = np.radians(poses[:,:,2])
    ex = np.stack([np.cos(a),np.sin(a)],axis=-1)
    basis = np.stack([ex,ex[:,:,[1,0]]*[-1.,1.]],axis=2)
    vectors = basis*(np.asarray(sizes)[None,:,:2,None]*.5)
    grid = np.array([[i,j] for i in (-1,0,1) for j in (-1,0,1)])
    return poses[:,:,None,:2]+grid@vectors,basis


def separated(boxes,basis,margin=.3):
    for i in range(boxes.shape[1]):
        for j in range(i):
            axes = np.concatenate([basis[:,i],basis[:,j]],axis=1).swapaxes(1,2)
            a = boxes[:,i]@axes
            b = boxes[:,j]@axes
            gap = np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1))
            if np.any(gap.max(1)<margin):
                return False
    return True


def scenario(job):
    x,y,_,yaw,length = job['road']
    names,poses = pattern(job['kind'],job['index'],job['sign'],length,job.get('layout'))
    poses[:,:,:2] = poses[:,:,:2]@axis(yaw).T+[x,y]
    poses[:,:,2] += yaw
    return names,poses


class Planner:
    def __init__(self):
        self.actors=read(VEHICLES)['vehicles']
        assert digest(VEHICLES)==read(LIGHTS)['catalog']
        self.rng=random.Random(SEED)
        self.rows={}
        self.roads={}
        self.registry={}
        self.reserved={}
        files=read(SURVEY/'roads.json')
        assert files['parent']==CONFIG_SHA
        for town in TOWNS:
            path = SURVEY/(town+'.json')
            assert digest(path)==files['files'][town]
            raw = read(path)
            self.registry[town]=Registry(raw['previous'])
            self.reserved[town]=Registry()
            self.roads[town]=Roads(town)
            self.rows[town]=raw['rows']
        self.cache={}

    def select(self,name,split,kind,j,preferred=None):
        order = self.rng.sample(TOWNS,len(TOWNS))
        if preferred:
            order = [preferred]+[a for a in order if a!=preferred]
        for town in order:
            rows=self.rows[town]
            # Reserve large open sections for crossings, angled parking and heavy vehicles.
            trials = 1500 if town=='Town04' else 220
            for idx in self.rng.sample(range(len(rows)),min(trials,len(rows))):
                road=rows[idx]
                x,y,z,yaw,length=road
                if kind=='change' and j%4<2 and length<11:
                    continue
                pts=track(*road)
                if not self.registry[town].free(pts,.27,5.5 if split!='train' else 0):
                    continue
                if not self.reserved[town].free(pts,margin=9.):
                    continue
                for sign in [1-2*(j%2),2*(j%2)-1]:
                    key=(kind,j,sign,length)
                    if key not in self.cache:
                        actors,poses=pattern(*key)
                        sizes=[self.actors[n]['size'] for n in actors]
                        corners,basis=footprint(poses,sizes)
                        self.cache[key]=corners[::4].reshape(-1,2) if separated(corners,basis) else None
                    test=self.cache[key]
                    if test is None:
                        continue
                    coords=test@axis(yaw).T+[x,y]
                    if town=='Town04' and np.linalg.norm(coords-[285.,-210.],axis=1).min()<48:
                        continue
                    h=self.roads[town].height(coords)
                    if not np.all(np.abs(h-z)<.12):
                        continue
                    self.registry[town].add(pts)
                    if split!='train':
                        self.reserved[town].add(pts)
                    return dict(name=name,town=town,split=split,kind=kind,index=j,sign=sign,road=road,
                                weather=[self.rng.choice([19,28,45,57,70]),self.rng.randrange(360),
                                self.rng.choice([15,40,75]),self.rng.choice([0,0,20,45])])
        raise RuntimeError(('no road',name,kind,j))


def make(out):
    planner=Planner()
    held=[]
    for split,start in [('dev',36),('blind',59)]:
        for kind,n in HELD.items():
            for i in range(n):
                held.append(planner.select('e27'+split+str(len(held)).zfill(2),split,kind,start+i))
    write(out/'held.json',held)
    jobs=[]
    for kind,n in FIRST.items():
        for i in range(n):
            town = ['Town04','Town03','Town01','Town04','Town03','Town02'][i%6]
            jobs.append(planner.select(f'e27{kind}{i:03}','train',kind,i,town))
    print('held',Counter(r['town'] for r in held),'first',Counter(r['town'] for r in jobs))
    write(out/'jobs.json',jobs)
    write(out/'plan.json',dict(seed=SEED,config=CONFIG_SHA,vehicles=digest(VEHICLES),lights=digest(LIGHTS),
          roads=digest(SURVEY/'roads.json'),source=digest(Path(__file__)),held=digest(out/'held.json'),
          jobs=digest(out/'jobs.json')))


if __name__=='__main__':
    make(Path(sys.argv[1]))
