"""Counterfactual transport with the original frozen M. No references in this process."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from bearing_recall import ContactGenerator
from collect24 import digest,read,write
from diagnostics.corr32 import module_hashes
from diagnostics.echo31_trace import alter,decode
from diagnostics.layer_readout import Recorder
from diagnostics.trail30 import load,pixels,save,setup,windows
from diagnostics.trail30_score import load_frame
from motion_visibility import MotionGenerator


def tracked(key):
    return (key>1)&(key<1024)


def static(z,key):
    return (z>0)&((key==0)|(key>=1024))


def abstain(coarse,fine,k,width):
    """Force the null observation on non-ego actors, retaining shape, context and self."""
    hidden = coarse.clone()
    mask = tracked(k[:,None,4::8,4::8])
    hidden[:,:width].masked_fill_(mask,0)
    hidden[:,-1:].masked_fill_(mask,0)
    return hidden,fine.masked_fill(tracked(k[:,None,2::4,2::4]),0)


class NullGenerator(ContactGenerator):
    def observe(self,fish,q,z,k):
        return abstain(*self.inputs,k,self.width)


def null_features(net,inputs,v,state,src,sr):
    values = {}
    def tap(key):
        def save_feature(module,args,out):
            values[key] = out
        return save_feature
    taps = [layer.register_forward_hook(tap(k)) for k,layer in
            (("F6",net.up16),("G1",net.up8),("G4",net.up4))]
    net.inputs = v["E3"],v["D6"]
    try:
        with torch.autocast("cuda",torch.bfloat16):
            result = net(inputs,state,source=src,snapshots=sr)
        return values,result[2]
    finally:
        for hook in taps:
            hook.remove()
        del net.inputs


def record(rec,x,state,src,sr):
    hook = rec.net.register_forward_pre_hook(
        lambda m,args,kw:(args,dict(kw,source=src,snapshots=sr)),with_kwargs=True)
    try:
        values,h = rec(x,state)
        return {k:values[k] for k in ("B5","B6","D6","E3","E4","E5","F2","F3","F6","G1","G3","G4","H2")},h
    finally:
        rec.data = {}
        hook.remove()


def compare(net,v,n,z,k):
    """F6, G1 and G4 swaps are separate experiments. Never splice output RGB."""
    assert torch.equal(decode(net,v,g1=v["G1"]),v["H2"])
    assert torch.equal(net.rgb(v["G4"]).float().sigmoid(),v["H2"])
    mask8 = static(z,k)[:,None,4::8,4::8]
    mask4 = static(z,k)[:,None,2::4,2::4]
    mask16 = F.avg_pool2d(mask8.float(),2,2)==1
    yield "F6",decode(net,v,f6=torch.where(mask16,n["F6"],v["F6"]))
    mixed = torch.where(mask8,n["G1"],v["G1"])
    yield "G1",decode(net,v,g1=mixed)
    final = torch.where(mask4,n["G4"],v["G4"])
    yield "G4",net.rgb(final).float().sigmoid()
    # Independent diagnostic removal of the final detail or history input.
    yield "noD6",decode(net,v,d6=torch.zeros_like(v["D6"]))
    yield "noE5",decode(net,v,e5=torch.zeros_like(v["E5"]))


@torch.inference_mode()
def replay(out,base,mode="clean"):
    ref = read(base/"audit.json")
    cfg,weights,info = setup(out,Path(ref["views"]))
    assert all(ref[k]==info[k] for k in ("spec","sources","weights","config"))
    info["source"].update(module_hashes(MotionGenerator))
    info["source"][str(Path(__file__).relative_to(Path.cwd()))] = digest(Path(__file__))
    assert all(digest(Path(p))==sha for p,sha in ref["source"].items())
    streams = [("",0)]
    if mode=="probe":
        streams += [("car2",2),("car3",3)]
    else:
        assert mode=="clean"
    frames = [dict(ns=ns,png={}) for _,ns in info["spec"]["times"]]
    variants = ["F6","G1","G4","noD6","noE5"]
    for prefix,actor in streams:
        main = Recorder(load(MotionGenerator,cfg,weights))
        empty = load(NullGenerator,cfg,weights)
        h = aux = None
        for start,x,src,sr in windows(cfg,info):
            inputs = alter(x,src,actor,"body") if actor else x
            v,h = record(main,inputs,h,src,sr)
            n,aux = null_features(empty,inputs,v,aux,src,sr)
            if not actor:
                for i,im in enumerate(pixels(v["H2"])):
                    assert np.array_equal(im,load_frame(base,ref["variant"],start+i,ref))
            with torch.autocast("cuda",torch.bfloat16):
                for name,images in compare(main.net,v,n,x[1],x[4]):
                    key = prefix+name
                    for i,im in enumerate(pixels(images)):
                        t = start+i
                        frames[t]["png"][key] = save(out,key,t,im)
            del v,n
    write(out/"audit.json",dict(**info,frames=frames,variants=variants,base=digest(base/"audit.json"),
                                peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    replay(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
