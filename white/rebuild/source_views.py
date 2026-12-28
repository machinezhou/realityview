"""Source-view white geometry using the same CARLA cube pixels as the RGB loader.

Run with white11. The only clip inputs are the surveyed map, the rig and the
current SR snapshot. Distances are from the optical centre, not forward Z.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

import moderngl as gl
import numpy as np

from expand.inputs import ASSETS, ExpandedClip
from geometry import FLIP, OPT, VS, roads
from rebuild.actors import actor_mesh, body_class
from rebuild.replay import checked, require
from rebuild.scene import Tiles

FS = """#version 330
in vec3 pos;
flat in int zone;
uniform int idx;
layout(location=0) out vec2 surface;
void main() {
    int owner = zone < 0 ? ((-zone) & 65535) : idx;
    surface = vec2(length(pos), float(owner));
}
"""


def visible_tiles(view, tiles, tangent):
    # Conservative bounds for a square perspective face, using the same Z clip as VS.
    x, y, z = view[:3]
    near, far = z.copy(), -z.copy()
    near[3] -= .1
    far[3] += 100.
    planes = np.array([near, far, tangent*z+x, tangent*z-x, tangent*z+y, tangent*z-y])
    normals = planes[:, :3].T
    reach = tiles.centers @ normals + planes[:, 3] + tiles.radii @ np.abs(normals)
    return np.flatnonzero(np.all(reach >= -.005, 1))


class SourceRenderer:
    def __init__(self, clip, faces, lut):
        self.ctx = ctx = gl.create_standalone_context(backend="egl")
        ctx.enable(gl.DEPTH_TEST)
        self.program = ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.tangent = np.tan(np.deg2rad(46.5))
        self.program["scale"].value = (1/self.tangent,)*2
        self.fbo = ctx.framebuffer([ctx.texture((480,480),2,dtype="f4")],
                                   ctx.depth_renderbuffer((480,480)))
        marks = clip.resource("markings")
        verts = roads(clip.resource("roads"), None if marks.get("method")=="OpenDRIVE" else marks)
        self.mesh = [ctx.simple_vertex_array(self.program,ctx.buffer(verts.tobytes()),"vertex")]
        self.tiles = Tiles(self,clip,ASSETS)
        self.actors = {}
        self.views = []
        base = np.eye(4)
        base[:3,3] = clip.rig["base"]
        for name,x,y,z,_ in clip.rig["rig"]:
            cams = []
            for face,_,_ in faces:
                matrix, settings = clip.rig["sensors"][name+face]
                require([float(settings[k]) for k in ("image_size_x","image_size_y","fov")]==[480,480,93],
                        "Source LUT and face calibration disagree")
                pose = FLIP @ np.linalg.inv(base) @ matrix @ FLIP
                np.testing.assert_allclose(pose[:3,3],[x,-y,z],atol=1e-5,rtol=0)
                cams.append(OPT @ np.linalg.inv(pose))
            self.views.append(cams)
        k,row,col,invalid = lut
        self.lookup = []
        for i in range(len(faces)):
            dst = np.nonzero((k==i)&~invalid)
            self.lookup.append((dst,(row[dst],col[dst])))

    def actor(self, actor):
        key = body_class(actor),tuple(actor["size"])
        if key not in self.actors:
            verts,_ = actor_mesh(*key)
            self.actors[key] = self.ctx.simple_vertex_array(
                self.program,self.ctx.buffer(verts.tobytes()),"vertex")
        transform = np.eye(4)
        transform[:3,:3] = actor["rotation"]
        transform[:3,3] = actor["bottom"]
        return self.actors[key],transform

    def draw(self,sr):
        self.fbo.use()
        packed = np.zeros((4,640,640,2),"f4")
        actors = [self.actor(a) for a in sr["actors"]]
        world = np.linalg.inv(sr["ego"])
        for cam,views in enumerate(self.views):
            for view,(dst,src) in zip(views,self.lookup,strict=True):
                self.fbo.clear()
                fixed = view @ world
                self.program["idx"].value = 0
                self.program["now"].write(fixed.T.astype("f4").tobytes())
                self.tiles.road.render()
                for i in visible_tiles(fixed,self.tiles,self.tangent):
                    first,n,_,_ = self.tiles.tiles[i]
                    self.tiles.vao.render(vertices=n,first=first)
                for idx,(vao,local) in enumerate(actors,1):
                    self.program["idx"].value = idx
                    self.program["now"].write((view @ local).T.astype("f4").tobytes())
                    vao.render()
                data = np.frombuffer(self.fbo.color_attachments[0].read(),"f4").reshape(480,480,2)
                packed[cam][dst] = data[src]
        require(self.ctx.error=="GL_NO_ERROR" and np.isfinite(packed).all(),"Source raster failed")
        return packed


def run(catalog,catalog_hash,name,out):
    os.environ["RV_CAPTURE_PATH"] = str(out)
    from capture import FACES,lut
    from collect24 import guard,write,digest
    guard(4_000_000_000)
    spec = next(s for s in json.loads(checked(catalog,catalog_hash)) if s["name"]==name)
    clip = ExpandedClip(spec)
    renderer = SourceRenderer(clip,FACES,lut())
    records = []
    try:
        for t,row in enumerate(clip.frames):
            sr,_ = clip.snapshot(t)
            data = renderer.draw(sr)
            path = out/f"{t:03}.npy"
            with path.open("xb") as f:
                np.save(f,data)
            records.append(dict(ns=sr["ns"],sr=row["sr_sha"],sha=digest(path)))
    finally:
        renderer.ctx.release()
    write(out/"sources.json",dict(catalog=catalog_hash,clip=name,inputs=spec["input_sha"],
        frames=records,script=digest(Path(__file__)),asset=clip.manifest["asset"],
        rig=digest(clip.src/"rig.json"),lut=digest(Path("white/capture.py"))))
    print("verified source views",len(records))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],Path(sys.argv[4]))
