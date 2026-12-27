"""Identical four-frame windows for all maps and both storage formats."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import random

import numpy as np
import torch

from collect24 import digest,read
from expand.reader import MixedReader
from fit_data import supervision
from multi_data import PAIRS
from rebuild.codec import decode_rgb
from rebuild.reader import model_tuple
from rebuild.windows import frame_indices,stack


def read_png(src,path,t,row):
    rgb=decode_rgb((src/f'{t:03}_gt.png').read_bytes(),(720,1280,3),row['gt'])
    with np.load(path,allow_pickle=False) as data:
        instance,sem=data['target'],data['semantic']
    r,g,b=rgb.astype('i2').transpose(2,0,1)
    line=(sem==24)&(r>100)&(g>75)&(g-b>45)
    lamp=np.zeros_like(instance,dtype='i2')
    obs=row['optical']
    for entry in row['labels']:
        i=entry['actor']
        k='BLR'.index(entry['channel'])
        states=obs['actors'][i]['state']
        state=states[k]
        if k and states[1]!=states[2] and all(obs['request'][i][1:]):
            state=None
        bits=(1+(2 if state is not None else 0)+(4 if state else 0))<<(3*k)
        for part in entry['regions']['target'].values():
            if part['status']!='visible':
                continue
            x,y,r,b=part['box']
            area=np.s_[int(y):int(np.ceil(b)),int(x):int(np.ceil(r))]
            lamp[area]|=(instance[area]==i+1).astype('i2')*bits
    eligible=np.zeros(4,bool)
    for region in row['labels']:
        eligible[region['actor']+1]=True
    unknown=(instance>0)&~eligible[instance]
    return rgb,instance,line,lamp,sem,unknown


class Windows:
    def __init__(self,clips,index):
        self.clips=clips
        self.reader=MixedReader(index)
        names={s['name']:j for j,s in enumerate(clips)}
        if len(names)!=len(clips):
            raise ValueError('Duplicate clip')
        self.pairs={}
        partners=dict(PAIRS)
        for spec in clips:
            if 'paired_with' in spec:
                base=spec['paired_with']
                if base in partners and partners[base]!=spec['name']:
                    raise ValueError('More than one matched lamp variant')
                partners[base]=spec['name']
        for a,b in partners.items():
            if a in names and b in names:
                i,j=names[a],names[b]
                assert i!=j and i not in self.pairs and j not in self.pairs
                assert clips[i]['map']==clips[j]['map'] and clips[i]['split']==clips[j]['split']=='train'
                self.pairs[i]=self.pairs[j]=(i,j)

    def __len__(self):
        return len(self.clips)*25

    @lru_cache(maxsize=64)
    def regions(self,j):
        spec=self.clips[j]
        path=Path(spec['dst'])/'supervision.json'
        if digest(path)!=spec['labels']:
            raise ValueError(path)
        return read(path)

    def __getitem__(self,index):
        paired,items=frame_indices(index,len(self),self.pairs)
        inputs,targets=[],[]
        for j,t in items:
            spec=self.clips[j]
            src,dst=Path(spec['src']),Path(spec['dst']).resolve()
            inputs.append(model_tuple(self.reader.read(spec['name'],t)))
            row=self.regions(j)[t]
            path=dst/f'{t:03}.npz'
            if digest(path)!=row['mask']:
                raise ValueError(path)
            if 'input_sha' in spec:
                item=read_png(src,path,t,row)
            else:
                target=supervision(src,dst,t,row['labels'])
                with np.load(path,allow_pickle=False) as data:
                    item=(*target,data['semantic'],np.zeros_like(target[1],dtype=bool))
            targets.append(item)
        return paired,stack(inputs),stack(targets)


def order(clips,epoch,seed=4127):
    # Windows are shuffled inside a town. Map order changes on each pass.
    rng=random.Random(seed+epoch)
    groups=defaultdict(list)
    for j,c in enumerate(clips):
        # A parking tile with disabled props needs a distinct render context.
        parking=Path(c.get('dst','')).parent==Path('runs/sideCap01/pairs')
        groups[(c['map'],parking)].extend(range(j*25,j*25+25))
    names=sorted(groups)
    rng.shuffle(names)
    ids=[]
    for town in names:
        rng.shuffle(groups[town])
        ids.extend(groups[town])
    assert sorted(ids)==list(range(len(clips)*25))
    return [epoch*len(ids)+i for i in ids]


def loader(clips,index,workers,sampler=None):
    return torch.utils.data.DataLoader(Windows(clips,index),batch_size=None,sampler=sampler,
        num_workers=workers,pin_memory=True,persistent_workers=True,prefetch_factor=2)
