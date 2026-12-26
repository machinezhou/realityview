"""Check both sealed simulator inputs and replay the selected M without target access."""
import argparse
from pathlib import Path

import numpy as np
import torch

from diagnostics.channel_audit import channels, disk, total
from diagnostics.real24_camera import local, read, save, sha
from diagnostics.selected24 import selection
from fit_data import model_input, to_device
from generator import Generator


def frames(src, pair, key, clip):
    directory = pair/key
    manifest = read(directory/'manifest.json')
    raw = read(src/key/'capture.json')
    assert sha(directory/'manifest.json')==clip['manifest'] and sha(src/key/'capture.json')==clip['capture']
    assert len(raw)==len(manifest['frames'])==len(clip['frames'])==100
    for t,record in enumerate(clip['frames']):
        stem = f'{t:03}'
        row = manifest['frames'][t]
        geo = directory/'input'
        assert sha(geo/(stem+'.npz'))==row['geometry']==record['geometry']
        assert sha(src/key/(stem+'_fish.npy'))==record['fish']==raw[t]['files'][stem+'_fish.npy']
        assert sha(src/key/(stem+'.json'))==row['source']==raw[t]['files'][stem+'.json']
        assert sha(src/key/(stem+'_ego2.json'))==raw[t]['files'][stem+'_ego2.json']
        light = read(src/key/(stem+'_ego2.json'))
        assert [float(v or 0) for v in light['state']]+light['valid']==record['signal']
        assert row['ns']==record['time'] and max(abs(s-row['ns']) for s in raw[t]['times'])<1000
        assert row['frame']==raw[t]['frame']==light['frame']
        if t:
            assert row['frame']==previous['frame']+1 and abs(row['ns']-previous['ns']-10**8)<1000
        previous = row
        yield model_input(src/key,geo,t,record['signal'])


@torch.inference_mode()
def replay(src, pair, out, supplement=None):
    assert read(out/'execution.json')['kind']=='model'
    inputs = read(pair/'inputs.json')
    assert all(sha(Path(f))==h for f,h in inputs['sources'].items())
    if supplement is None:
        stage = Path('runs/m24train01')
        choice = selection(stage)
        assert choice['best_epoch']==10
    else:
        from diagnostics.side_replay import selected
        stage = supplement
        choice = selected(stage)
    cfg = read(stage/'config.json')
    assert cfg['seed']==4127 and cfg['rig']==inputs['rig']
    assert all(sha(Path(f))==h for f,h in cfg['source'].items())
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(2)
    domain = np.broadcast_to(disk(),(4,640,640))
    spec = dict(checkpoint=choice,inputs=sha(pair/'inputs.json'),rig=inputs['rig'],seed=cfg['seed'],
        amp='BF16',torch=torch.__version__,updates=0,script=sha(Path(__file__)),
        checks={f:sha(Path(f)) for f in ['white/diagnostics/channel_audit.py','white/diagnostics/input_parity.py',
                'white/diagnostics/selected24.py']})
    save(out/'config.json',spec)
    net = Generator(cfg['rig'],mode='full',width=48)
    net.load_state_dict(torch.load(stage/choice['checkpoint'],map_location='cpu',weights_only=True)['net'],strict=True)
    assert sum(p.numel() for p in net.parameters())==cfg['parameters']==21060913
    net = net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
    results = {}
    assert set(inputs['clips'])=={'parked','empty_slot'}
    for key,clip in inputs['clips'].items():
        rows = []
        history = previous = None
        path = out/(key+'.npy')
        array = np.lib.format.open_memmap(path,mode='w+',dtype='u1',shape=(100,720,1280,3))
        for t,data in enumerate(frames(src,pair,key,clip)):
            rows.append(channels(data,t==0,domain,previous))
            previous = data[4],data[3]
            x = to_device([torch.from_numpy(a[None]) for a in data])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                rgb,_,history,_,_ = net(x,history)
            assert torch.isfinite(rgb).all()
            array[t] = (rgb[0].permute(1,2,0)*255).round().byte().cpu().numpy()
        array.flush()
        results[key] = dict(frames=len(rows),input_totals=total(rows),raw=sha(path))
    assert sha(stage/choice['checkpoint'])==choice['best_sha'] and sha(pair/'inputs.json')==spec['inputs']
    save(out/'result.json',dict(config=sha(out/'config.json'),peak=torch.cuda.max_memory_allocated(),results=results))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ['capture','pair','out']:
        p.add_argument(arg)
    opt = p.parse_args()
    replay(*(local(a) for a in vars(opt).values()))
