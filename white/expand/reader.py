"""Mixed NPY and lossless PNG input service. Runs in white11, without PyTorch."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from rebuild.reader import FrameReader, SCHEMA


class MixedReader(FrameReader):
    def __init__(self,index):
        super().__init__('legacy')
        self.version=str(index)
        self.catalog_hash=hashlib.sha256(Path(index).read_bytes()).hexdigest()

    def command(self,root):
        return [str(root/'.conda/envs/white11/bin/python'),'-B','-m','expand.reader',
                self.version,self.catalog_hash]


def stream(path,checksum):
    from expand.inputs import ASSETS, ExpandedClip
    from rebuild.replay import clips, checked, require
    from rebuild.scene import SurveyClip, survey_reader
    data=json.loads(checked(path,checksum))
    specs={s['name']:s for s in data}
    require(len(data)==len(specs),'duplicate sequence')
    sealed={s['name']:s for s in clips()}
    reader=survey_reader(ASSETS)

    @lru_cache(maxsize=48)
    def get(name):
        if name in sealed:
            require(sealed[name]==specs[name],'unsealed old clip')
            return SurveyClip(sealed[name])
        return ExpandedClip(specs[name])

    try:
        for line in sys.stdin:
            name,t=json.loads(line)
            clip=get(name)
            inputs=reader.inputs(clip,t) if name in sealed else clip.inputs(reader,t)
            for array,(shape,dtype) in zip(inputs,SCHEMA,strict=True):
                require(array.dtype==np.dtype(dtype) and array.shape==shape,'input schema')
                sys.stdout.buffer.write(np.ascontiguousarray(array).data)
            sys.stdout.buffer.flush()
    finally:
        reader.close()


if __name__=='__main__':
    stream(Path(sys.argv[1]),sys.argv[2])
