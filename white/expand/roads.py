"""Road candidates in four training towns only. Uses survey heights, never target images."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from collect24 import digest, read, write
from coverage23 import overlap, trace
from rebuild.replay import clips, CONFIG_SHA

TOWNS = ['Town01','Town02','Town03','Town04']
SEED = 4127


def axis(yaw):
    a = np.deg2rad(yaw)
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])


class Registry:
    def __init__(self,tracks=()):
        self.paths = []
        for path in tracks:
            self.add(path)

    def add(self,path):
        self.paths.append(np.array(path))
        self.origins = np.stack([p[0] for p in self.paths])
        self.lengths = np.array(list(map(len,self.paths)))

    def free(self,points,limit=.3,margin=0.):
        if not self.paths:
            return True
        nearby = np.linalg.norm(self.origins-points[0],axis=1)<self.lengths+len(points)+4+margin
        for i in np.flatnonzero(nearby):
            p = self.paths[i]
            if margin and np.linalg.norm(points[:,None]-p,axis=2).min()<margin:
                return False
            if overlap(points,p)>=limit:
                return False
        return True


class Roads:
    def __init__(self,town):
        self.path = Path('runs/s26survey01')/(town+'.npz')
        ref = read(self.path.with_suffix('.json'))
        assert ref['town']==town and digest(self.path)==ref['sha256']
        with np.load(self.path) as f:
            self.origin,self.step = f['origin'],float(f['spacing'])
            self.z = np.full(f['shape'],np.nan,'f4')
            p = f['points']
            assert f['labels'][0]=='Roads'
            road = p[p['kind']==1]
            # Drop the simulator-wide collision floor, as in surfaces.levels.
            heights = np.rint(road['z']*100)
            values,n = np.unique(heights,return_counts=True)
            road = road[~np.isin(heights,values[n>self.z.size*.5])]
            self.z.fill(-np.inf)
            np.maximum.at(self.z.ravel(),road['cell'],road['z'])
            self.z[~np.isfinite(self.z)] = np.nan

    def height(self,xy):
        ix,iy = np.moveaxis(np.rint((xy-self.origin)/self.step).astype(int),-1,0)
        return self.z[iy.clip(0,len(self.z)-1),ix.clip(0,self.z.shape[1]-1)]


def track(x,y,z,yaw,length):
    return [x,y]+axis(yaw)[:,0]*np.arange(0.,length)[:,None]


def old_routes(town):
    return [trace([read(Path(c['src'])/f'{i:03}.json')['poses'][0] for i in range(100)])
            for c in clips() if c['map']==town]


def candidates(town,roads,previous):
    import carla as c
    path = Path('upstream/carla-0.9.15/CarlaUE4/Content/Carla/Maps/OpenDrive')/(town+'.xodr')
    m = c.Map(town,path.read_text())
    rng = np.random.default_rng(SEED+int(town[-1]))
    rows = []
    starts = sorted(m.generate_waypoints(2.0),key=lambda w:w.id)
    rng.shuffle(starts)
    for w in starts:
        tr = w.transform
        pt = tr.location
        yaw = tr.rotation.yaw
        origin = np.array([pt.x,pt.y])
        if abs(tr.rotation.pitch)>1.1:
            continue
        rot = axis(yaw)
        length = float(rng.choice([7.65,9.35,11.45,13.25,15.35,17.15]))
        for shift in [0.,.42,-.42]:
            start = origin+rot[:,1]*shift
            if town=='Town04' and np.linalg.norm(start-[285.,-210.])<48+length:
                continue
            row = [*start,pt.z,yaw,length]
            if not previous.free(track(*row),.27):
                continue
            xy = start+np.stack(np.meshgrid(np.linspace(-2.38,length+2.38,32),
                                              [-1.06,0.,1.06]),axis=-1)@rot.T
            h = roads.height(xy)
            if np.all(np.abs(h-pt.z)<.36) and np.ptp(h)<.125:
                row[2] = float(np.median(h))
                rows.append(row)
    return rows,digest(path)


def main(out):
    files = {}
    for town in TOWNS:
        prev = old_routes(town)
        reg = Registry(prev)
        roads = Roads(town)
        rows,xodr = candidates(town,roads,reg)
        independent = []
        for r in rows:
            pts = track(*r)
            if reg.free(pts,.27):
                independent.append(r)
                reg.add(pts)
        path = out/(town+'.json')
        write(path,dict(previous=[p.tolist() for p in prev],rows=rows,xodr=xodr,survey=digest(roads.path)))
        files[town] = digest(path)
        print(town,len(prev),len(rows),len(independent),Counter(r[-1] for r in independent),flush=True)
    write(out/'roads.json',dict(parent=CONFIG_SHA,seed=SEED,source=digest(Path(__file__)),files=files))


if __name__=='__main__':
    main(Path(sys.argv[1]))
