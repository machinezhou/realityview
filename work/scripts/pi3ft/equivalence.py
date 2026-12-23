"""Localize any difference from the frozen inference path before training."""
from depth_model import *
m=build()
s=sample('Town03_00',0)
saved={}
def hook(mod,inp,out):
    saved['feat']=inp[0].clone()
    saved['z']=out[1].clone()
def post(mod,inp,out):
    saved['pose']=out['camera_poses'][0].clone()
    saved['m']=out['metric'].clone()
hooks=[m.point_head.register_forward_hook(hook),m.register_forward_hook(post)]
ref=pi3x.predict(m,*s[:3])[0][:8]
for h in hooks:h.remove()
def cmp(tag,a,b):
    d=abs(a-b)
    print(tag,d.max().item(),d.float().mean().item(),(d>0).sum().item())
with torch.no_grad():
    for mode in [False,True]:
        with torch.inference_mode(mode):
            imgs,kw=inputs(*s[:3])
            m.forward_head=frozen_readout.__get__(m)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                f,p,metric=m(imgs,**kw)
            del m.forward_head
            print('inference_mode',mode)
            cmp('features',f,saved['feat'])
            cmp('pose',p,saved['pose'])
            cmp('metric',metric,saved['m'])
    for chunk in (16,8,4,2):
        out=m.point_head(saved['feat'][:chunk],patch_h=21,patch_w=36)[1]
        cmp('readout'+str(chunk),out,saved['z'][:chunk])
    for i in range(2):
        other=pi3x.predict(m,*s[:3])[0][:8]
        print('original repeat',abs(other-ref).max())

