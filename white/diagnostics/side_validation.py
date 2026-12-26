"""Recheck side-training regressions on Town05 and both development sequences.

Read the same paired pixels once for two frozen models. Keep losses, comparisons
and reference masks strictly downstream of the checkpoint forwards.
"""
from collections import defaultdict
import argparse
from pathlib import Path
import subprocess

import numpy as np
import torch

from collect24 import digest, guard, read, write
from diagnostics.compare24 import checkpoint, measures, ratios
from fit_data import to_device
from fit_review import write_video
from multi_train import loader
from overfit import pixels, truth


def verify(clip):
    dst,src = (Path(clip[k]) for k in ['dst','src'])
    assert digest(dst/'audit.json')==clip['audit']
    audit = read(dst/'audit.json')
    for key,name in [('manifest','manifest'),('review','review'),('optical','optical_hashes')]:
        assert digest(dst/(name+'.json'))==audit[key]
    assert digest(dst/'supervision.json')==clip['labels']
    masks = read(dst/'supervision.json')
    frames = read(dst/'manifest.json')['frames']
    files = read(dst/'review.json')
    optical = read(dst/'optical_hashes.json')
    assert len(masks)==len(frames)==len(files)==len(optical)==len(clip['times'])==100
    for t,frame in enumerate(frames):
        assert [frame['frame'],frame['ns']]==clip['times'][t]
        assert digest(dst/'input'/f'{t:03}.npz')==frame['geometry']
        assert digest(dst/f'{t:03}.npz')==masks[t]['mask']
        for field,suffix in [('gt','npy'),('fish','npy'),('labels','json'),
                             ('optical2','json'),('ego2','json')]:
            hashes = optical[t] if field in ('optical2','ego2') else files[t]
            assert digest(src/f'{t:03}_{field}.{suffix}')==hashes[field]
        light = read(src/f'{t:03}_ego2.json')
        assert [float(v or 0) for v in light['state']]+light['valid']==clip['signals'][t]


def verify_movie(path):
    meta = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
        '-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','csv=p=0',str(path)])
    assert meta.strip()==b'3840,720,10/1,100'
    return digest(path)


@torch.inference_mode()
def compare(stage,out):
    assert read(out/'execution.json')['kind']=='model'
    guard(5_000_000_000)
    torch.set_num_threads(2)
    torch.manual_seed(4127)
    paths = {'parent':Path('runs/m24train01'),'supplement':stage}
    base,cfg = [read(d/'config.json') for d in paths.values()]
    assert cfg['parent']==digest(paths['parent']/'config.json')
    assert base['clips']==cfg['clips'][:410] and base['rig']==cfg['rig']
    assert base['seed']==cfg['seed']==4127 and cfg['torch']==torch.__version__
    assert all(digest(Path(name))==value for name,value in cfg['source'].items())
    clips = [c for c in cfg['clips'] if c['split'] in ('validation','development')]
    assert [c['split'] for c in clips]==['validation']*10+['development']*2
    assert all(c['map']=='Town05' for c in clips[:10])
    for clip in clips:
        verify(clip)
    nets,records = {},{}
    for tag,folder in paths.items():
        nets[tag],records[tag] = checkpoint(folder,cfg['rig'])
    assert records['supplement']['config']==digest(stage/'config.json')
    assert cfg['checkpoint']==records['parent']['best_sha']
    sources = {str(f):digest(f) for f in [Path(__file__),Path('white/diagnostics/compare24.py')]}
    write(out/'config.json',dict(source=sources,seed=4127,precision='BF16 autocast',
          weights=[r['best_sha'] for r in records.values()],updates=0,model_source=cfg['source'],
          configs=[digest(d/'config.json') for d in paths.values()],clips=clips))
    rows = {}
    for j,(paired,inputs,target) in enumerate(loader(clips,2)):
        assert not paired
        idx,step = divmod(j,25)
        clip = clips[idx]
        name = clip['name']
        if step==0:
            movie = write_video(out,name,'3840x720')
            history,prev = {},{}
            sums = {tag:defaultdict(float) for tag in nets}
        batch = to_device(inputs)
        images = {}
        with torch.autocast('cuda',torch.bfloat16):
            for tag,net in nets.items():
                images[tag],_,history[tag],grid,valid = net(batch,history.get(tag))
        # grid and valid depend only on the common geometry.
        gt = truth([target[0].cuda()])
        instance,line,bits,sem = [a.cuda() for a in target[1:]]
        for tag,image in images.items():
            counts,prev[tag] = measures(image,gt,grid,valid,instance,line,bits>0,sem,prev.get(tag))
            for field,value in counts.items():
                sums[tag][field] += value
        stack = pixels(torch.cat([gt,*images.values()],dim=3))
        movie.stdin.write(stack.tobytes())
        if step in (7,14,21):
            np.save(out/f'{name}_{step:02}.npy',stack)
        if step==24:
            movie.stdin.close()
            assert movie.wait()==0
            row = dict(split=clip['split'],video=verify_movie(out/(name+'.mp4')))
            for tag,total in sums.items():
                row[tag] = {k:float(v) for k,v in total.items()}
                if name in records[tag]['best']:
                    assert abs(ratios(row[tag])['rgb']-records[tag]['best'][name]['mae'])<.005
            rows[name] = row
    assert len(rows)==12
    result = {}
    for group in ['validation','development']:
        result[group] = {}
        for tag in nets:
            values = [row[tag] for row in rows.values() if row['split']==group]
            result[group][tag] = ratios({k:sum(v[k] for v in values) for k in values[0]})
    write(out/'report.json',dict(config=digest(out/'config.json'),groups=result,rows=rows,
          peak=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    compare(args.stage,args.out)
