"""Zero-training extra source stream via frozen AnyView block inputs."""
from av_camera_probe import ROOT, VAL, Replay, inputs, get_input, read, camera, sha, infer
from av32_eval import frames_for
from anyview.logistics import build_dvs_entries, pack_streams_from_entries
import numpy as np
import torch
import time
import json

PAIR = ROOT/'runs/av_pair_v3'
NAMES = ['val_scale'+s for s in ('015','020','022','025','026')]


def side_cams(m,n,follow):
    traj = np.array(read(VAL/n/'qc.json')['poses'][:41])
    ego = np.column_stack([traj[:,:2]-traj[0,:2], np.zeros(41),traj[:,2]])
    _,x,y,z,yaw,pitch = next(r for r in m['rig'] if r[0]=='rear_left')
    assert yaw==-120 and pitch==0
    a = np.deg2rad(ego[:,3])
    body = ego.copy()
    body[:,0] += x*np.cos(a)-y*np.sin(a)
    body[:,1] += x*np.sin(a)+y*np.cos(a)
    body[:,3] += yaw
    k,side = camera(['rear_left',0,0,z,0,0],m['fov'],body)
    _,front = camera(next(r for r in m['rig'] if r[0]=='front'),m['fov'],ego)
    W = side.double() @ torch.linalg.inv(front.double()) @ follow['world2cam'][1].double()
    rel = (follow['world2cam'][1].double() @ torch.linalg.inv(W)).numpy()
    assert np.allclose(rel[:,:3,3],[-.7,0,-2.7],atol=1e-5)
    assert np.allclose(rel[:,:3,2],[-np.sqrt(.75),0,-.5],atol=1e-5)
    return k,W.float()


@torch.no_grad()
def paired(model,frames,cams,side,sideK,sideW):
    device = model.device
    vae,dit = model.vae,model.pipe.dit
    hw = (384,576)
    rgb = vae.encode_rgb(infer.resize_video(side,hw).unsqueeze(0).to(device))
    rays = infer.prepare_cams_latent(vae,sideK,sideW,(256,384),hw,1/16,device)
    streams,masks = pack_streams_from_entries(build_dvs_entries(None,rgb,rays,rays))
    assert torch.all(masks['input']['v1']==1)
    proj = dit.x_embedder_newviews[0](streams['v1'].to(torch.bfloat16)) + dit.view_embs_newviews[0]
    # Same grid and diffusion timestep as front. All blocks accept variable list length.
    # Metadata lists are shared across blocks in the official forward, but not across steps.
    calls = []
    def add_source(module,args,kw):
        assert kw['x_B_T_H_W_D'][1].shape == proj.shape
        for key in ('x_B_T_H_W_D','emb_B_T_D','rope_emb_L_1_1_D','adaln_lora_B_T_3D'):
            seq = kw[key]
            assert len(seq)==2
            seq.append(proj if key=='x_B_T_H_W_D' else seq[1])
        calls.append(1)
    def check(module,args,out):
        assert len(out)==3 and out[2].shape==proj.shape
        calls.append(2)
        return out[:2]
    h = dit.blocks[0].register_forward_pre_hook(add_source,with_kwargs=True)
    last = dit.blocks[-1].register_forward_hook(check)
    try:
        pred = model.predict(0,frames,cams)
        assert calls==[1,2]*(len(model.pipe.scheduler.timesteps)+1)  # includes final clean pass
        return pred
    finally:
        h.remove()
        last.remove()


def main():
    m,routes = inputs()
    batch = {n:get_input(m,n,routes[n]) for n in NAMES}
    ref = read(ROOT/'reports/av32/confirm.json')['records']
    model = Replay()
    with (PAIR/'records.jsonl').open('x') as log:
        for i,n in enumerate(NAMES):
            rows,frames,cams = batch[n]
            dest = PAIR/n
            dest.mkdir()
            k,w = side_cams(m,n,cams)
            assert sha(ROOT/'runs/av32_confirm'/n/'0.npy')==ref[n]['0']['sha']
            for tag,src in [('correct',n),('wrong',NAMES[(i+1)%len(NAMES)])]:
                start = time.monotonic()
                side = frames_for(batch[src][0],'rear_left')
                pred = paired(model,frames,cams,side,k,w)
                path = dest/(tag+'.npy')
                np.save(path,(pred.permute(0,2,3,1).numpy()*255.).round().astype('uint8'))
                infer.save_video(pred,str(dest/(tag+'.mp4')),10)
                print(json.dumps(dict(scene=n,source=src,tag=tag,sha=sha(path),
                                      seconds=time.monotonic()-start)),file=log,flush=True)


if __name__=='__main__':
    main()
