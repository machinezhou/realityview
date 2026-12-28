"""Verify the ParkOcc input chain against the two archived M25 runs. Use bounded_run --private."""
from pathlib import Path
import argparse
import subprocess

import cv2
import numpy as np
import torch

from collect24 import guard
from diagnostics.input_parity import check, disk
from diagnostics.real24_camera import local, read, save, sha
from diagnostics.real24_infer import calibrated_model
from diagnostics.street_lens import Peripheral, cameras
from fit_data import model_input, to_device


def lens_maps(base, cfg):
    obs = read(base/'roadobs03/observations.json')
    assert sha(base/'roadobs03/observations.json')==cfg['observations']
    assert sha(base/'calibration.json')==cfg['calibration']==obs['calibration']
    assert sha(base/'lens08a/lens.json')==cfg['aperture']
    assert sha(base/'aperture08.json')==read(base/'lens08a/lens.json')['body']
    masks = read(base/'aperture08.json')['masks']
    _,axes,_ = cameras(base/'calibration.json')
    grids = []
    for i,spec in enumerate(read(base/'calibration.json')['cameras']):
        camera = Peripheral(spec,axes)
        assert camera.rig==cfg['rig'][i]
        uv,valid,_ = camera.lookup()
        item = masks[camera.name]
        keep = np.ones((camera.height,camera.width),np.uint8)
        for polygon in [item['polygon'],*item.get('extra',[])]:
            cv2.fillPoly(keep,[np.asarray(polygon,np.int32)],0)
        keep = cv2.erode(keep,np.ones((5,5),np.uint8))
        valid &= cv2.remap(keep,uv,None,cv2.INTER_NEAREST)>0
        uv[~valid] = -1.
        grids.append((uv,valid))
    return grids


def watch(net, taps):
    def lens(module,args,packed):
        taps['rgb'] = torch.pixel_shuffle(packed,2)
    def stem(module,args,out):
        taps['planes']=args[0]
    net.surround.encoder[0].register_forward_hook(lens)
    net.stem[0].register_forward_hook(stem)


def audit(base, run, weights, out):
    root = base/'road08'
    cfg = read(root/'sealed.json')
    meta = read(run/'config.json')
    assert cfg['causal'] and cfg['lights']=='unknown' and cfg['reset']==meta['reset']
    assert sha(root/'sealed.json')==meta['input_sha']
    assert all(sha(local(root/f))==h for f,h in cfg['files'].items())
    assert all(sha(Path(f))==h for f,h in {**cfg['sources'],**meta['source']}.items())
    assert meta['seed']==4127 and meta['torch']==torch.__version__ and meta['updates']==0
    assert meta['checkpoint']==sha(weights) and cfg['rig']==meta['rig']
    assert sha(base/'scene03/scene.json')==cfg['scene']
    assert sha(base/'fit08a/fit.json')==cfg['registration']
    scenes = read(base/'scene03/scene.json')['records']
    fit = read(base/'fit08a/fit.json')['records']
    obs = read(base/'roadobs03/observations.json')['records']
    maps = lens_maps(base,cfg)
    domain = np.load(root/'domain.npy')
    assert np.array_equal(domain,np.stack([v for uv,v in maps]))
    state = torch.load(weights,map_location='cpu',weights_only=True)['net']
    net = calibrated_model(cfg['rig'],torch.from_numpy(domain),state).cuda().to(memory_format=torch.channels_last)
    taps = {}
    watch(net,taps)
    archive = read(run/'result.json')
    assert sha(run/'full.npy')==archive['full_sha'] and sha(run/'raw.mp4')==archive['video_sha']
    saved = np.load(run/'full.npy',mmap_mode='r')
    assert len(saved)==len(obs)==len(cfg['times'])==100
    rows = []
    for i,(rec,f,s,reset) in enumerate(zip(obs,fit,scenes,cfg['reset'],strict=True)):
        sr = read(root/f'{i:03}.json')
        ns = sr['ns']
        assert ns==rec['ns']==f['ns']==cfg['times'][i] and ns>f['latest']>=s['time']
        assert sr['previous_scan']==s['scan']==f['digest']
        assert sr['surface']==s['file']==sha(base/'scene03'/f'{i:03}.npz')
        inputs = model_input(root,root,i,[0.]*6)
        row = check(inputs,reset,domain)
        row['ageMs'] = (ns-s['time'])*1e-6
        row['geometricPixels'] = int((inputs[1]>0).sum())
        for k,(uv,valid) in enumerate(maps):
            path = local(base/rec['files'][k])
            assert sha(path)==rec['hashes'][k]
            raw = cv2.imread(str(path))
            remap = cv2.remap(raw,uv,None,cv2.INTER_LINEAR)[:,:,::-1]
            assert np.array_equal(remap,inputs[0][k])
        if reset:
            history = None
        x = to_device([torch.from_numpy(v[None]) for v in inputs])
        with torch.autocast('cuda',torch.bfloat16):
            rgb,_,history,_,_ = net(x,history)
        assert torch.equal(taps['rgb'],x[0][0])
        assert np.array_equal(((taps['rgb']+1)*127.5).round().byte().permute(0,2,3,1).cpu().numpy(),inputs[0])
        assert taps['planes'].shape==(1,24,720,1280) and torch.isfinite(taps['planes']).all()
        assert torch.equal(taps['planes'][:,13:16],x[2])
        for k in range(1,8):
            v = x[k][0].permute(1,2,0) if k in (2,5,6) else x[k][0]
            assert np.array_equal(v.cpu().numpy(),inputs[k])
        assert torch.isfinite(rgb).all()
        assert np.array_equal((rgb[0].permute(1,2,0)*255).round().byte().cpu().numpy(), saved[i])
        rows.append(row)
    # Confirm the actual lossless video, starting at the first frame, without seeking.
    cmd = ['ffmpeg','-v','error','-nostdin','-i',str(run/'raw.mp4'),'-f','rawvideo','-pix_fmt','rgb24','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as ff:
        for image in saved:
            assert ff.stdout.read(image.nbytes)==image.tobytes()
        assert not ff.stdout.read(1) and ff.wait()==0
    save(out/(base.name+'.json'),dict(rows=rows,domain=(domain.sum((1,2))/disk().sum()).tolist(),
          sealed=meta['input_sha'],model=meta['checkpoint'],replay=archive['full_sha'],
          video=archive['video_sha'],inputs=sha(run/'config.json'),updates=0,seed=4127))


@torch.inference_mode()
def main(folder,out):
    assert read(out/'execution.json')['kind']=='model'
    guard(250_000_000)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    torch.manual_seed(4127)
    weights = Path('runs/m25train01/best15.pt')
    assert sha(weights)==read(weights.parent/'result.json')['best_sha']
    save(out/'plan.json',dict(clips=[14,19],weights=sha(weights),
         source={p.name:sha(p) for p in [Path(__file__),*[Path('white/diagnostics')/(f+'.py')
             for f in ['input_parity','street_lens','real24_infer','park24','real24_camera']]]}))
    for key in ('park14','park19'):
        audit(folder/key,folder/'side'/key/'model',weights,out)
        print(key,'PASS',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    main(local(args.folder),local(args.out))
