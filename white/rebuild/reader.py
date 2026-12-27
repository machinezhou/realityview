"""Read sealed V2 or surveyed V3 geometry in white_fit via a lazy white11 worker.

Each worker holds one active map. Batch neighbouring windows on the same map.
No output files, CARLA process, target images, masks or optimizer are needed.
"""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

SCHEMA = (((4,640,640,3),'u1'),((720,1280),'f4'),((720,1280,3),'f2'),
          ((720,1280),'u1'),((720,1280),'i4'),((720,1280,2),'f2'),
          ((720,1280,4),'u1'),((6,),'f4'))
# The frozen network consumes c==1, c==2 and c/11. Keep all existing IDs.
# Intermediate values preserve distinct new IDs without setting either mask.
VALUES = np.array([*range(12),1.25,7.25,1.5,3.25,1.75,2.25,2.5,2.75,2.875,7.5,1.625],'f4')


def model_tuple(inputs):
    """Use at the model boundary only. Original semantic IDs remain in RT2."""
    c = inputs[3]
    if c.dtype!=np.uint8 or c.max()>=len(VALUES):
        raise ValueError('Invalid RT2 code')
    return (*inputs[:3],VALUES[c],*inputs[4:])


def stream(assets):
    from rebuild.replay import Clip, Replay, clips
    from rebuild.scene import SurveyClip, survey_reader
    reader = Replay() if assets is None else survey_reader(assets)
    make = Clip if assets is None else SurveyClip
    specs = {s['name']:s for s in clips()}

    @lru_cache(maxsize=32)
    def get_clip(name):
        return make(specs[name])

    try:
        for request in sys.stdin:
            name,t = json.loads(request)
            example = reader.inputs(get_clip(name),t)
            for array,(shape,dtype) in zip(example,SCHEMA,strict=True):
                if array.shape!=shape or array.dtype!=np.dtype(dtype):
                    raise ValueError((array.shape,array.dtype))
                sys.stdout.buffer.write(np.ascontiguousarray(array).data)
            sys.stdout.buffer.flush()
    finally:
        reader.close()


class FrameReader:
    """Process-local reader. Explicit 'legacy' or a versioned survey asset folder."""
    def __init__(self,version):
        if version!='legacy' and not Path(version).is_dir():
            raise ValueError('Missing map assets')
        self.version = str(version)
        self.child = None
        self.owner = None

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def close(self):
        if self.child is not None and self.owner==os.getpid():
            p,self.child = self.child,None
            p.stdin.close()
            p.stdout.close()
            try:
                rc = p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                raise
            if rc:
                raise RuntimeError(f'Geometry worker exit {rc}')

    def command(self,root):
        return [str(root/'.conda/envs/white11/bin/python'),'-B','-m','rebuild.reader',self.version]

    def read(self,name,t):
        if not isinstance(t,int) or not 0<=t<100:
            raise IndexError(t)
        if self.child is None:
            root = Path(__file__).resolve().parents[2]
            if root!=Path.cwd():
                raise ValueError('Run at the project root')
            env = dict(os.environ,HOME=str(root/'work/tmp/v11'),TMPDIR=str(root/'work/tmp/v11'),
                       XDG_CACHE_HOME=str(root/'work/tmp/v11/cache'),PYTHONPATH=str(root/'white'),
                       PYTHONNOUSERSITE='1',OPENBLAS_NUM_THREADS='1',__GL_SHADER_DISK_CACHE='0')
            self.owner = os.getpid()
            self.child = subprocess.Popen(self.command(root),env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        if self.owner!=os.getpid():
            raise RuntimeError('Open a separate reader per worker')
        self.child.stdin.write((json.dumps([name,t])+'\n').encode())
        self.child.stdin.flush()
        result = []
        for shape,dtype in SCHEMA:
            arr = np.empty(shape,dtype=dtype)
            if self.child.stdout.readinto(arr.data)!=arr.nbytes:
                raise EOFError('Incomplete geometry frame')
            result.append(arr)
        return tuple(result)

    def window(self,name,start,length=4):
        if length<1 or start<0 or start+length>100:
            raise ValueError('Window crosses a clip boundary')
        frames = [model_tuple(self.read(name,t)) for t in range(start,start+length)]
        return tuple(np.stack(group) for group in zip(*frames))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('version')
    a = p.parse_args()
    stream(None if a.version=='legacy' else Path(a.version))
