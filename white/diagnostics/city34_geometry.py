"""Rasterize the existing display map white mesh. No RGB reference or CARLA labels."""
import os
from pathlib import Path
import sys

import numpy as np
from collect24 import digest, guard, read, write
from expand.inputs import ASSETS
from geometry import OPT
from rebuild.replay import clips
from rebuild.scene import SurveyClip, survey_reader
from rebuild.source_views import SourceRenderer


def render(out, take):
    guard(15_000_000_000)
    os.environ["RV_CAPTURE_PATH"] = str(out)
    from capture import FACES, lut
    assert read(take/"execution.json")["exit_code"] == 0
    meta = read(take/"take.json")
    assert len(meta["frames"]) == 201 and meta["rig"] == digest(take/"rig.json")
    rig = read(take/"rig.json")
    town = rig["map"]
    assert rig["split"]=="display" and town in ("Town01","Town03","Town05")
    template = next(c for c in clips() if c["map"] == town and "sideCap01" not in c["dst"])
    clip = SurveyClip(template)
    assert rig["rig"] == clip.rig["rig"] and rig["version"] == clip.rig["version"]
    for name,(matrix,attrs) in rig["sensors"].items():
        old,settings = clip.rig["sensors"][name]
        np.testing.assert_allclose(matrix,old,atol=1e-5,rtol=0)
        for key in ("image_size_x","image_size_y","fov"):
            assert abs(float(attrs[key])-float(settings[key])) < 1e-10
    np.testing.assert_allclose(rig["base"],clip.rig["base"],atol=1e-5,rtol=0)
    clip.rig = rig
    clip.root = take
    clip.frames = meta["frames"]

    def snapshot(i):
        p = take/f"{i:03}.json"
        assert digest(p)==meta["frames"][i]["sr"]
        sr = read(p)
        assert sr["ns"]==meta["frames"][i]["ns"]
        return sr,OPT@np.linalg.inv(sr["ego"]@clip.camera)

    clip.snapshot = snapshot
    records = []
    source = SourceRenderer(clip,FACES,lut())
    try:
        for t in range(len(clip.frames)):
            sr,_ = clip.snapshot(t)
            path = out/f"src{t:03}.npy"
            with path.open("xb") as f:
                np.save(f,source.draw(sr))
            records.append(dict(ns=sr["ns"],src=digest(path)))
    finally:
        source.ctx.release()
    reader = survey_reader(ASSETS)
    try:
        for t,row in enumerate(records):
            z,n,c,k,m,a = reader.read(clip,t)
            target = out/f"rt{t:03}.npz"
            assert np.isfinite(z).all() and (k==1).any()
            with target.open("xb") as f:
                np.savez(f,z=z,n=n[...,:3],c=c.astype("u1"),k=k.astype("i4"),m=m,a=a)
            row["rt"] = digest(target)
    finally:
        reader.close()
    write(out/"geometry.json",dict(take=str(take),input_sha=digest(take/"take.json"),
          template=template["audit"],assets=digest(ASSETS/(town+".json")),script=digest(Path(__file__)),
          source=digest(Path("white/rebuild/source_views.py")),records=records))
    print("geometry sealed",len(records))


if __name__=="__main__":
    render(*map(Path,sys.argv[1:]))
