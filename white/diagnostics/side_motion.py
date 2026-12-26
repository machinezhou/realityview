"""Post-hoc frame change on the same valid surfaces in two sealed real replays."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from diagnostics.real24_camera import local, read, save, sha


def regions(data):
    visible = (data['attributes'][...,3]&2)!=0
    sem = data['semantic']
    inst = data['instance']
    return dict(valid=visible, road=visible&(sem==1), parked=visible&(sem==2)&(inst>1))


def compare(root,parent,child,out):
    cv2.setNumThreads(1)
    assert read(out/'execution.json')['kind']=='setup'
    cfg = read(root/'sealed.json')
    seal = sha(root/'sealed.json')
    assert cfg['causal'] and cfg['reset'][0]
    runs = [parent,child]
    specs = [read(folder/'config.json') for folder in runs]
    for key in ('source','input_sha','torch','cuda','seed','precision','rig','reset'):
        assert specs[0][key]==specs[1][key]
    assert specs[0]['reset']==cfg['reset'] and specs[0]['input_sha']==seal
    assert all(spec['updates']==0 for spec in specs)
    seq = []
    outputs = []
    for folder in runs:
        file = folder/'full.npy'
        outputs.append(sha(file))
        assert read(folder/'result.json')['full_sha']==outputs[-1]
        seq.append(np.load(file,mmap_mode='r',allow_pickle=False))
        assert seq[-1].shape==(len(cfg['times']),720,1280,3)
    y,x = np.mgrid[:720,:1280].astype('f4')
    grid = np.stack([x,y],-1)
    records = []
    for t,reset in enumerate(cfg['reset']):
        if reset:
            continue
        name = f'{t:03}.npz'
        assert sha(root/name)==cfg['files'][name]
        with np.load(root/name) as data:
            masks = regions(data)
            uv = grid+data['backward'].astype('f4')
        elapsed = int(cfg['times'][t]-cfg['times'][t-1])
        assert elapsed>0
        delta = []
        for frames in seq:
            warped = cv2.remap(frames[t-1],uv,None,cv2.INTER_LINEAR)
            delta.append(np.abs(warped.astype('f4')-frames[t]).mean(-1))
        row = dict(frame=t,elapsed_ns=elapsed)
        for key,mask in masks.items():
            row[key] = dict(pixels=int(mask.sum()),
                            sums=[float(change[mask].sum(dtype='f8')) for change in delta])
        records.append(row)
    summary = {}
    for key in ['valid','road','parked']:
        n = sum(r[key]['pixels'] for r in records)
        if not n:
            summary[key] = None
            continue
        total = np.sum([r[key]['sums'] for r in records],axis=0)
        summary[key] = dict(pixels=n,pairs=sum(r[key]['pixels']>0 for r in records),
                            mean=(total/n).tolist())
    save(out/'motion.json',dict(source=sha(Path(__file__)),input_sha=seal,outputs=outputs,
          weights=[s['checkpoint'] for s in specs],summary=summary,rows=records,
          scope='RGB change per matched pixel under proxy motion. No third-person ground truth.'))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ['root','parent','child','out']:
        parser.add_argument(key)
    args = parser.parse_args()
    compare(*(local(path) for path in vars(args).values()))
