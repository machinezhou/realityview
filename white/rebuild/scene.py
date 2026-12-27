"""Build versioned static map tiles, replay with the original six render targets."""
import argparse
from collections import Counter, defaultdict, deque
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from geometry import Renderer, W, H, F
from rebuild.actors import actor_mesh, body_class
from rebuild.objects import object_tiles
from rebuild.replay import Clip, Replay, checked, clips, digest, require
from rebuild.surfaces import surface_tiles
from rebuild.survey import TOWNS

VERSION = 'static-v3'
SOURCES = ('scene','actors','surfaces','objects','replay','survey','sections','landscape')


def sources():
    return {key:digest(Path(__file__).with_name(key+'.py').read_bytes()) for key in SOURCES}


def hidden_props(spec):
    # CARLA prop IDs explicitly disabled when preparing parking aisles.
    if Path(spec['dst']).parent==Path('runs/sideCap01/pairs'):
        path = Path(spec['src']).parent.parent/'props.json'
        return sorted(map(str,json.loads(path.read_bytes())))
    return []


def variant(spec):
    return spec['map']+('-parking' if hidden_props(spec) else '')


def bundle(folder,town):
    path = folder/(town+'.npz')
    meta = json.loads(path.with_suffix('.json').read_bytes())
    require(meta['town']==town and digest(path.read_bytes())==meta['sha256'],path)
    with np.load(path,allow_pickle=False) as f:
        return dict(f),meta


def pack(spec,out,survey,profiles,terrain):
    clip = Clip(spec)
    town = spec['map']
    key = variant(spec)
    data,sm = bundle(survey,town)
    cross,cm = bundle(profiles,town)
    require(sm['script']==sources()['survey'] and cm['script']==sources()['sections'],town)
    sections = dict(zip(cross['ids'],cross['samples'],strict=True))
    hidden = set(hidden_props(spec))
    land_hash = None
    if (terrain/(town+'.json')).is_file():
        land,lm = bundle(terrain,town)
        require(lm['script']==sources()['landscape'] and lm['source']==sm['sha256'],town)
        land_hash = lm['sha256']
        data['landscape'] = land
    counts = Counter()
    tiles = []
    h = hashlib.sha256()
    with (out/(key+'.bin')).open('xb') as f:
        for parts in (surface_tiles(data),object_tiles(clip,data,sections,hidden,counts)):
            for v in parts:
                require(len(v)%3==0 and v.dtype==np.float32 and np.isfinite(v).all(),key)
                require((v[:,3]<=0).all(),'invalid geometry tag')
                xyz = v[:,:3]
                tiles.append([f.tell()//16,len(v),xyz.min(0).tolist(),xyz.max(0).tolist()])
                h.update(v)
                f.write(v)
    summary = dict(map=town,hidden=sorted(hidden),tiles=tiles,version=VERSION,
                   static=clip.manifest['static'],survey=sm['sha256'],sections=cm['sha256'],land=land_hash,
                   sha256=h.hexdigest(),counts=dict(counts),sources=sources())
    with (out/(key+'.json')).open('x') as f:
        json.dump(summary,f)
    print(key,len(tiles),sum(t[1] for t in tiles),counts,flush=True)


class SurveyClip(Clip):
    def __init__(self,spec):
        super().__init__(spec)
        self.hidden = hidden_props(spec)
        self.scene_key += (tuple(self.hidden),)


def frustum(view,centers,radii):
    """Conservative test of world AABBs against the production projection."""
    x,y,z = view[:3]
    near,far = z.copy(),-z.copy()
    near[3] -= .1
    far[3] += 100.
    planes = np.array([near,far,z*(W/2/F)+x,z*(W/2/F)-x,z*(H/2/F)+y,z*(H/2/F)-y])
    maximum = centers@planes[:,:3].T+planes[:,3]+radii@np.abs(planes[:,:3]).T
    return np.flatnonzero(np.all(maximum>=-.005,axis=1))


class Tiles:
    def __init__(self,renderer,clip,assets):
        key = variant(clip.spec)
        meta = json.loads((assets/(key+'.json')).read_bytes())
        require(meta['static']==clip.manifest['static'] and meta['map']==clip.spec['map']
                and meta['hidden']==clip.hidden and meta['version']==VERSION
                and meta['sources']==sources(),'incompatible map pack')
        verts = checked(assets/(key+'.bin'),meta['sha256'])
        self.road = renderer.mesh[0]
        self.vao = renderer.ctx.simple_vertex_array(renderer.program,renderer.ctx.buffer(verts),'vertex')
        self.tiles = meta['tiles']
        lower,upper = np.array([t[2:] for t in self.tiles]).transpose(1,0,2)
        self.centers,self.radii = (lower+upper)*.5,(upper-lower)*.5

    def render(self):
        self.road.render()
        for i in frustum(self.view,self.centers,self.radii):
            first,count,_,_ = self.tiles[i]
            self.vao.render(vertices=count,first=first)


class ActorQueue(defaultdict):
    """The frozen renderer indexes by size. Keep coincident sizes in actor order."""
    def __getitem__(self,size):
        return super().__getitem__(size).popleft()


class SurveyRenderer(Renderer):
    def __init__(self,clip,assets):
        marks = clip.resource('markings')
        super().__init__(clip.rig,clip.resource('roads'),
                         None if marks.get('method')=='OpenDRIVE' else marks)
        self.mesh[0] = Tiles(self,clip,assets)
        self.models = {('sedan',tuple(clip.rig['size'])):(self.mesh[1],2)}

    def draw(self,sr,view):
        self.mesh[0].view = view
        order = defaultdict(deque)
        extra = {}
        require(len({a['track'] for a in sr['actors']})==len(sr['actors'])<1024,'actor IDs')
        for idx,actor in enumerate(sr['actors'],1):
            key = body_class(actor),tuple(actor['size'])
            if key not in self.models:
                vertices,tag = actor_mesh(*key)
                vao = self.ctx.simple_vertex_array(self.program,self.ctx.buffer(vertices.tobytes()),'vertex')
                self.models[key] = vao,tag
            vao,tag = self.models[key]
            order[key[1]].append(vao)
            if tag!=2:
                extra[idx] = tag
        self.vehicles = ActorQueue(None,order)
        arrays = super().draw(sr,view)
        if extra:
            arrays[2] = arrays[2].copy()
            for idx,tag in extra.items():
                arrays[2][arrays[3]==idx] = tag
        return arrays


def survey_reader(assets):
    return Replay(partial(SurveyRenderer,assets=Path(assets)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('survey',type=Path)
    p.add_argument('profiles',type=Path)
    p.add_argument('terrain',type=Path)
    args = p.parse_args()
    args.out.mkdir()
    specs = {}
    for c in clips():
        require(c['map'] in TOWNS,c['map'])
        specs.setdefault(variant(c),c)
    for spec in specs.values():
        pack(spec,args.out,args.survey,args.profiles,args.terrain)


if __name__=='__main__':
    main()
