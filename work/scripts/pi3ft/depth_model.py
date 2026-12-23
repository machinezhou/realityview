"""Frozen Pi3X with supervised optical-axis depth readout, no LiDAR depth prior."""
import random, sys, time, math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from core import ROOT,DATA,SEED,PAIRS,read,sha
sys.path[:0]=[str(ROOT/'upstream/pi3x_control'),str(ROOT/'upstream/driverender_161')]
from realityview.preprocessing import pi3x
from safetensors.torch import load_file
from pi3.models.pi3x import Pi3X
MODEL=ROOT/'data/models/pi3x'
def build():
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    for row in read(MODEL/'verified.json'):
        assert sha(MODEL/row['file'])==row['sha256']
    model=Pi3X(**read(MODEL/'config.json'))
    model.load_state_dict(load_file(MODEL/'model.safetensors'),strict=True)
    model.requires_grad_(False).eval().cuda()
    return model
def thaw(model):
    head=model.point_head
    head.upsample_blocks.requires_grad_(True)
    head.output_block[1].requires_grad_(True)
    params=[p for p in model.parameters() if p.requires_grad]
    assert all(k.startswith(('point_head.upsample_blocks.','point_head.output_block.1.'))
               for k,p in model.named_parameters() if p.requires_grad)
    return params

def sample(name,idx):
    now,then=PAIRS[idx]
    d=DATA/'packs'/name
    with np.load(d/f'{now:02d}.npz') as a,np.load(d/f'{then:02d}.npz') as b:
        rgb,pose,k=[np.concatenate([a[x],b[x]]) for x in ('rgb','poses','k')]
        z=a['z'].astype('f')
    # Relative poses in local coordinates, never a global map reference.
    pose=np.linalg.inv(pose[0])@pose
    return rgb,pose,k,z

def inputs(rgb,pose,k):
    K=pi3x.resized_intrinsics(k,504,294)
    images=torch.from_numpy(rgb).permute(0,3,1,2).unsqueeze(0).cuda().float()/255
    return images,dict(intrinsics=torch.from_numpy(K[None]).cuda(),
                poses=torch.from_numpy(pose[None].astype('f')).cuda(),with_prior=True)

def frozen_readout(m,hidden,pos,B,N,H,W,patch_h,patch_w):
    # Same point/pose/metric branches as upstream forward_head. No confidence loss.
    assert B==1 and N in (14,16) and (patch_h,patch_w)==(21,36)
    hw=patch_h*patch_w+m.patch_start_idx
    point=m.point_decoder(hidden,xpos=pos)
    cam=m.camera_decoder(hidden,xpos=pos)
    pos_hw=pos.reshape(B,N*hw,-1)
    metric_feats=m.metric_decoder(m.metric_token.repeat(B,1,1),hidden.reshape(B,N*hw,-1),
                                    xpos=pos_hw[:,:1],ypos=pos_hw)
    with torch.autocast('cuda',enabled=False):
        poses=m.camera_head(cam[:,m.patch_start_idx:].float(),patch_h,patch_w).reshape(N,4,4)
        metric=m.metric_head(metric_feats.float()).exp().reshape(())
        poses[:,:3,3]*=metric
        return point[:,m.patch_start_idx:].float().contiguous(),poses,metric

@torch.no_grad()
def features(m,s):
    rgb,pose,k,z=s
    imgs,kw=inputs(rgb,pose,k)
    assert 'forward_head' not in m.__dict__
    m.forward_head=frozen_readout.__get__(m)
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            feat,cams,metric=m(imgs,**kw)
    finally:del m.forward_head
    scale=pi3x.pose_scale(pose,cams.float().cpu().numpy())
    return feat,metric,scale,torch.from_numpy(z).cuda()
def prediction(head,feat,metric,scale):
    raw=head(feat,patch_h=21,patch_w=36)[1][:,0]
    return (raw.clamp(max=15.).exp()*metric)*scale

def backward(head,pack):
    feat,metric,scale,z=pack
    # Match the frozen adapter's convolution batch shape, even for context views.
    pred=prediction(head,feat,metric,scale)[:len(z)]
    ok=z>0
    val=F.smooth_l1_loss(pred.clamp_min(1e-5).log(),z.clamp_min(1e-5).log(),beta=.05,reduction='none')
    v=(val*ok).sum()/ok.sum().clamp_min(1)
    (v*.5).backward()
    return v.detach()

def probe():
    m=build()
    s=sample('Town03_00',0)
    with torch.no_grad():
        ref=pi3x.predict(m,*s[:3])[0][:len(s[3])]
        f,metric,sc,z=features(m,s)
        pred=prediction(m.point_head,f,metric,sc)[:len(z)].cpu().numpy()
        np.testing.assert_allclose(pred,ref,rtol=1e-6,atol=1e-6)
        print('max discrepancy',abs(pred-ref).max())
    params=thaw(m)
    print('trainable',sum(p.numel() for p in params))
    torch.cuda.synchronize()
    t=time.monotonic()
    for i in [0,1,2,3]:
        m.zero_grad(set_to_none=True)
        pack=features(m,sample('Town03_00',i))
        loss=backward(m.point_head,pack)
        print('probe',i,loss.item(),torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item())
    torch.cuda.synchronize()
    print('seconds/window',(time.monotonic()-t)/4,'peak',torch.cuda.max_memory_allocated(),'reserved',torch.cuda.max_memory_reserved())
if __name__=='__main__':probe()
