"""Sample horizontal sections of static roadside objects in the empty CARLA map."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from rebuild.survey import TOWNS
from rebuild.replay import Clip, clips, digest

LEVELS = 24
ALONG = (-.8,-.4,0.,.4,.8)


def section(world, obj):
    import carla as c
    h = np.abs(obj['half'])
    u = int(h[1]>h[0])
    axes = np.array(obj['axes'])[:3,:3]
    along = axes[:,u]*h[u]
    lateral = axes[:,1-u]
    r = h[1-u]+.08
    origin = np.array(obj['center'])
    samples = np.full((LEVELS,len(ALONG)),np.nan,'f4')
    for i,x in enumerate((np.arange(LEVELS)+.5)*2/LEVELS-1):
        for j,y in enumerate(ALONG):
            p = origin+along*y+axes[:,2]*(h[2]*x)
            for hit in world.cast_ray(c.Location(*(p+lateral*r)),c.Location(*(p-lateral*r))):
                if str(hit.label)==obj['label']:
                    v = hit.location
                    samples[i,j] = (np.array([v.x,v.y,v.z])-p)@lateral
                    break
    return samples


def run(out):
    import carla as c
    client = c.Client('127.0.0.1',2200,worker_threads=2)
    client.set_timeout(90)
    specs = clips()
    for town in TOWNS:
        ref = Clip(next(c for c in specs if c['map']==town))
        world = client.load_world(town)
        cfg = world.get_settings()
        cfg.synchronous_mode = True
        cfg.fixed_delta_seconds = .1
        cfg.no_rendering_mode = True
        world.apply_settings(cfg)
        world.tick()
        assert world.get_map().name.split('/')[-1]==town and not world.get_actors().filter('vehicle.*')
        objects = [o for o in ref.resource('inventory')['objects']
                   if o['label'] in ('GuardRail','Fences','Walls') and min(np.abs(o['half'][:2]))<1.5
                   and abs(o['half'][2])>.08]
        ids = [o['id'] for o in objects]
        path = out/(town+'.npz')
        with path.open('xb') as f:
            np.savez(f,ids=ids,samples=np.array([section(world,o) for o in objects]))
        with path.with_suffix('.json').open('x') as f:
            json.dump(dict(town=town,objects=len(ids),inventory=ref.manifest['inventory'],
                           script=digest(Path(__file__).read_bytes()),sha256=digest(path.read_bytes())),f)
        print(town,len(objects),flush=True)


if __name__=='__main__':
    if 'RV_SECTION_CHILD' in os.environ:
        run(Path(os.environ['RV_SECTION_CHILD']))
    else:
        out = Path(sys.argv[1]).resolve()
        if out.parent!=Path.cwd()/'runs':
            raise ValueError(out)
        out.mkdir()
        sys.path.insert(0,str(Path.cwd()/'work/scripts'))
        from space.truth_capture import launch
        os.environ['RV_SECTION_CHILD'] = str(out)
        launch(out,Path(__file__).resolve(),2_000_000_000)
