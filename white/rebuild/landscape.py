"""Check for terrain surfaces with a missing collision tag via object interventions."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from rebuild.replay import Clip, clips, digest
from rebuild.survey import TOWNS


def sample(world,xy):
    import carla
    for x,y in xy:
        hits = world.cast_ray(carla.Location(x,y,60.),carla.Location(x,y,-45.))
        yield max((h.location.z for h in hits if h.label==carla.CityObjectLabel.NONE),default=np.nan)


def main(out,root):
    import carla
    client = carla.Client('127.0.0.1',2200,worker_threads=2)
    client.set_timeout(90)
    cfg = clips()
    for town in TOWNS:
        clip = Clip(next(s for s in cfg if s['map']==town))
        terrain = [int(o['id']) for o in clip.resource('inventory')['objects']
                   if o['label']=='Vegetation' and 'terrain' in o['name'].lower()
                   and min(np.abs(o['half'][:2]))>100]
        if not terrain:
            continue
        world = client.load_world(town)
        mode = world.get_settings()
        mode.synchronous_mode = mode.no_rendering_mode = True
        mode.fixed_delta_seconds = .1
        world.apply_settings(mode)
        world.tick()
        src = root/(town+'.npz')
        with np.load(src) as survey:
            shape = survey['shape']
            step = float(survey['spacing'])
            origin = survey['origin']
        def grid():
            for j in range(shape[0]):
                for i in range(shape[1]):
                    yield float(origin[0]+i*step),float(origin[1]+j*step)
        first = np.fromiter(sample(world,grid()),'f4').reshape(shape)
        print(town,'untagged',np.nanpercentile(first,[1,10,25,50,90,99]),flush=True)
        world.enable_environment_objects(terrain,False)
        world.tick()
        other = np.fromiter(sample(world,grid()),'f4').reshape(shape)
        identified = np.isfinite(first)&(~np.isfinite(other)|(first>other+.02))
        print('identified',identified.sum(),flush=True)
        path = out/(town+'.npz')
        with path.open('xb') as file:
            np.savez(file,before=first,after=other,identified=identified)
        with path.with_suffix('.json').open('x') as f:
            json.dump(dict(town=town,source=digest(src.read_bytes()),objects=terrain,
                           script=digest(Path(__file__).read_bytes()),sha256=digest(path.read_bytes())),f)


if __name__=='__main__':
    if 'LANDSCAPE_JOB' in os.environ:
        main(*map(Path,json.loads(os.environ['LANDSCAPE_JOB'])))
    else:
        p = argparse.ArgumentParser()
        p.add_argument('out',type=Path)
        p.add_argument('root',type=Path)
        args = p.parse_args()
        if args.out.resolve().parent!=Path.cwd()/'runs':
            raise ValueError(args.out)
        args.out.mkdir()
        sys.path.insert(0,str(Path.cwd()/'work/scripts'))
        from space.truth_capture import launch
        os.environ['LANDSCAPE_JOB'] = json.dumps([str(args.out),str(args.root)])
        launch(args.out.resolve(),Path(__file__).resolve(),1_000_000_000)
