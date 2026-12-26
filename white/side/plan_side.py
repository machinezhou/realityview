"""Plan independent slow passes using map geometry only. Never query RGB or test maps."""
from pathlib import Path
import json
import random
import sys

import numpy as np

from collect24 import digest, read, write
from coverage23 import overlap, trace

BASE = Path('runs/m24train01/config.json')
BASE_HASH = '5cbefcc1c7610232c164ed755400c07e6d7e4728eaeda8b450c494f4aead6023'
SEED = 4127
TOWNS = ['Town02', 'Town03', 'Town04', 'Town01']
CACHE = dict(zip(TOWNS, ['multi06_Town02', 'multi07_Town03', 'multi05_Town04', 'multi02_Town01']))


def independent(points, previous):
    return all(overlap(points, p) < .25 for p in previous
               if np.linalg.norm(p[0]-points[0]) < len(p)+len(points)+4)


def lot(town):
    # Usable aisles surveyed in the simulator, excluding entrances and loading bays.
    if town == 'Town02':
        for y, lane in [(220., 226.), (216., 212.6)]:
            for x, direction in [(151., 1), (176., -1)]:
                yield [x, y, .321, 0. if direction == 1 else 180., 22.,
                       (lane-y)*direction if y == 220 else -4.5*direction, 90 if y == 220 else 50, 'Ground']
    if town == 'Town03':
        for x, direction in [(-124., 1), (-100., -1)]:
            yield [x, -100., .35, 0. if direction == 1 else 180., 18., 4.9*direction, 90, 'Sidewalks']


def axis(yaw):
    a = np.deg2rad(yaw)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def roads(town, rng, previous):
    import carla as c
    xodr = Path('upstream/carla-0.9.15/CarlaUE4/Content/Carla/Maps/OpenDrive')/(town+'.xodr')
    m = c.Map(town, xodr.read_text())
    candidates = sorted(m.generate_waypoints(3.), key=lambda w:w.id)
    rng.shuffle(candidates)
    for waypoint in candidates:
        t = waypoint.transform
        length = rng.choice([15.6, 17.6, 19.6, 21.6])
        end = waypoint.next(length)
        if (waypoint.is_junction or abs(t.rotation.pitch) > .2 or len(end) != 1 or
            end[0].is_junction or end[0].road_id != waypoint.road_id or
            abs(end[0].transform.rotation.yaw-t.rotation.yaw) > .45):
            continue
        yaw, z = t.rotation.yaw, t.location.z
        rot = axis(yaw)
        p = np.array([t.location.x, t.location.y])
        if town == 'Town04' and np.linalg.norm(p-[285., -210.]) < 48 + length:
            continue
        def on_road(start, forward, lateral):
            x, y = start + rot @ [forward, lateral]
            w = m.get_waypoint(c.Location(float(x), float(y), z), False)
            return w and abs(w.transform.location.z-z) < .18
        for sign in rng.sample([-1, 1], 2):
            start = p-rot[:,1]*sign*.45
            pts = start+np.arange(0., length)[:,None]*rot[:,0]
            if not independent(pts, previous):
                continue
            if not all(on_road(start, x, -sign*1.05) for x in [0, 8, length]):
                continue
            for d, angle, extent in [(rng.uniform(5.7,6.8), 90, 2.6), (4.65, 80, 2.7),
                                     (4.3, 40, 2.45), (4.05, 0, 1.15)]:
                if all(on_road(start, x, sign*y) for x in [4., 11., 7., 14., 1.5]
                       for y in [d+extent, d, *np.arange(.75, d+extent, 1.25)]):
                    yield [*start, z, yaw, length, sign*d, angle, 'Roads']
                    break


def route(town, candidate, rng):
    x, y, z, yaw, length, lateral, angle, surface = candidate
    rot = axis(yaw)
    distance = rng.uniform(3.2,4.8)
    facing = rng.choice([-1,1])
    if surface == 'Roads' and angle == 90 and rng.random() < .25:
        angle = 55
    parked = []
    for f in (distance, distance+rng.uniform(6.4,7.8)):
        relative = -np.sign(lateral)*angle + (180 if facing < 0 else 0)
        if angle:
            relative += rng.uniform(-6.,6.)
        parked.append([*([x,y]+rot@[f,lateral]), yaw+relative])
        if rng.random() < .5:
            facing *= -1
    return dict(town=town, start=[x,y,yaw], step=length/99, elevation=z, surface=surface,
                parked=parked, offset=lateral, angle=angle,
                weather=[rng.choice([30,45,55,70]),rng.randrange(360),rng.choice([15,40,75]),rng.choice([0,0,15])])


def plan(folder):
    assert digest(BASE)==BASE_HASH
    folder.mkdir()
    rng = random.Random(SEED)
    for town in TOWNS:
        old = [trace([read(Path(c['src'])/f'{i:03}.json')['poses'][0] for i in range(100)])
               for c in read(BASE)['clips'] if c['map']==town]
        write(folder/(town+'_old.json'), [p.tolist() for p in old])
        choices = [*lot(town), *roads(town,rng,old)]
        items = []
        for candidate in sorted(choices,key=lambda p:(p[-1]=='Roads',-p[-2])):
            x,y,z,yaw,length = candidate[:5]
            points = [x,y]+np.arange(0.,length)[:,None]*axis(yaw)[:,0]
            if independent(points,old):
                item = route(town,candidate,rng)
                item['name'] = f'side{town[-1]}p{len(items):03}'
                items.append(item)
                old.append(points)
        from collections import Counter
        print(town, len(items),Counter(p['angle'] for p in items),flush=True)
        write(folder/(town+'.json'), items)
    write(folder/'plan.json',dict(parent=BASE_HASH,seed=SEED,source=digest(Path(__file__)),
          files={p.name:digest(p) for p in folder.glob('*.json')}))


if __name__ == '__main__':
    plan(Path(sys.argv[1]))
