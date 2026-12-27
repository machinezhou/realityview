"""Independent static map survey. No training sequences, target cameras or RGB."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

TOWNS = ('Town01','Town02','Town03','Town04','Town05')
STEP = .35
MARGIN = 32
# Only collision surfaces are queried. These IDs are local to the survey.
LABELS = ('Roads','Sidewalks','Terrain','Ground','Bridge','RailTrack','Vegetation',
          'GuardRail','Walls','Fences','Buildings','Water','RoadLines','Car','Truck')


def scan(client, town, out):
    import carla as c
    world = client.load_world(town)
    cfg = world.get_settings()
    cfg.synchronous_mode = True
    cfg.fixed_delta_seconds = .1
    cfg.no_rendering_mode = True
    world.apply_settings(cfg)
    world.tick()
    m = world.get_map()
    assert m.name.split('/')[-1] == town and not world.get_actors().filter('vehicle.*')
    xyz = np.array([[w.transform.location.x,w.transform.location.y,w.transform.location.z]
                    for w in m.generate_waypoints(2.)])
    lo = np.floor(xyz.min(0)[:2]-MARGIN)
    nx,ny = np.ceil((xyz.max(0)[:2]+MARGIN-lo)/STEP).astype(int)
    top,bottom = xyz[:,2].max()+45.,xyz[:,2].min()-18.
    assert nx*ny < 10_000_000
    # Save variable length columns so stacked roads and terrain never collapse.
    tags = {s:i+1 for i,s in enumerate(LABELS)}
    counts = Counter()
    rows = []
    started = time.monotonic()
    for j in range(ny):
        y = float(lo[1]+j*STEP)
        hits = []
        for i in range(nx):
            x = float(lo[0]+i*STEP)
            for hit in world.cast_ray(c.Location(x,y,top),c.Location(x,y,bottom)):
                label = str(hit.label)
                counts[label] += 1
                if label in tags:
                    hits.append((j*nx+i,tags[label],hit.location.z))
        if hits:
            rows.append(np.array(hits,dtype=[('cell','<u4'),('kind','u1'),('z','<f4')]))
    path = out/(town+'.npz')
    with path.open('xb') as f:
        np.savez(f,origin=lo,shape=[ny,nx],spacing=STEP,labels=LABELS,points=np.concatenate(rows))
    desc = dict(town=town,version=client.get_server_version(),shape=[int(ny),int(nx)],
                step=STEP,labels=counts,elapsed=time.monotonic()-started,
                opendrive=hashlib.sha256(m.to_opendrive().encode()).hexdigest(),
                script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with path.with_suffix('.json').open('x') as f:
        json.dump(desc,f,indent=2)
    print(town,desc['shape'],counts,desc['elapsed'],flush=True)


def main():
    import carla as c
    if 'RV_SURVEY_CHILD' in os.environ:
        out = Path(os.environ['RV_SURVEY_CHILD'])
        client = c.Client('127.0.0.1',2200,worker_threads=2)
        client.set_timeout(90)
        assert client.get_server_version().startswith('0.9.15')
        for town in TOWNS:
            scan(client,town,out)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument('out',type=Path)
        out = parser.parse_args().out.resolve()
        if out.parent != Path.cwd()/'runs':
            raise ValueError(out)
        out.mkdir()
        sys.path.insert(0,str(Path.cwd()/'work/scripts'))
        from space.truth_capture import launch
        os.environ['RV_SURVEY_CHILD'] = str(out)
        launch(out,Path(__file__).resolve(),3_000_000_000)


if __name__ == '__main__':
    main()
