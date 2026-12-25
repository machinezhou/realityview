"""Evaluation of real, frozen forward calls. No depth or labels in forward()."""
from trace_inputs import *
from fit_review import write_video
import math

def depth_visibility(archive,rig,rays,z,cubes):
    # Exact cube face convention of capture.lut. Reject occluded and out-of-FOV.
    vis=[]
    for name,ox,oy,oz,yaw in rig:
        x,y,h=(rays*z).unbind()
        x=x-8-ox
        y=y+oy
        h=h+6-oz
        a=math.radians(yaw)
        fr=x*math.cos(a)-y*math.sin(a)
        rt=-x*math.sin(a)-y*math.cos(a)
        dep,idx=torch.stack([fr,-rt,rt,h,-h]).max(0)
        du=torch.stack([rt,fr,-fr,rt,rt]).gather(0,idx[None])[0]
        dv=torch.stack([-h,-h,-h,fr,-fr]).gather(0,idx[None])[0]
        fd=240/math.tan(math.radians(46.5))
        ix=(240+fd*du/dep).long().clamp(0,479)
        iy=(240+fd*dv/dep).long().clamp(0,479)
        if name not in cubes:
            cubes[name]=torch.as_tensor(np.stack([archive[name+k] for k in ['forward','left','right','sky','ground']]).astype('f4'),device=z.device)*.01
        data=cubes[name]
        vis.append((fr>0)&((data[idx,iy,ix]-dep).abs()<(.10+.01*dep)))
    return torch.stack(vis)

def sample(x,uv):
    return F.grid_sample(x.float(),uv.float(),align_corners=False)

def strongest(a,view):
    return a.gather(0,view[None,None].expand(1,a.shape[1],-1,-1))[0]

def dx(a):return a[...,1:]-a[...,:-1]
def both(m):return m[...,1:]&m[...,:-1]
def norm(a):return dx(a.float()).square().mean(0).sqrt()
def read_depth(net,clip,t):
    with np.load(DEPTH/clip['name']/f'{t:03}.npz') as db:
        raw=read(Path(clip['src'])/f'{t:03}.json')
        assert int(db['frame'])==raw['frame'] and np.array_equal(db['poses'],raw['poses'])
        z=torch.tensor(db['target'][2::4,2::4].astype('f4'),device='cuda')*.01
        gtgrid,ok=net.surround.project_depth(z[None,None],net.fine_rays)
        uv=gtgrid[0,:,0]
        cubes={}
        visible=depth_visibility(db,RIG,net.fine_rays,z,cubes)
        visible &=ok[0,:,0]&(uv.square().sum(-1)<.99)
        cz=torch.tensor(db['target'][4::8,4::8].astype('f4'),device='cuda')*.01
        crays=net.fine_rays.new_tensor(CRAYS)
        cuv,cok=net.surround.project_depth(cz[None,None],crays)
        cv=depth_visibility(db,RIG,crays,cz,cubes)&cok[0,:,0]&(cuv[0,:,0].square().sum(-1)<.99)
        return z,uv,visible,cz,cuv[0,:,0],cv

def capture(net):
    cache={}
    def hook(name):
        def observe(mod,x,y):
            cache[name]=y.detach()
        return observe
    for key,mod in [('enc',net.surround.encoder[1]),('low',net.surround.encoder[3]),('inject',net.inject),
                    ('up4',net.up4),('rgb2',net.rgb.up),('gate',net.gate),('fusion',net.fuse)]:
        mod.register_forward_hook(hook(key))
    obs=net.observe.__func__.__code__
    agg=net.surround.aggregate.__func__.__code__
    ref=net.refine.__func__.__code__
    def log(frame,event,arg):
        if event!='return':return
        code=frame.f_code
        if code is obs:
            for k in ['high','mass','grid','uv','pick','detail','valid']:cache[k]=frame.f_locals[k]
        elif code is agg:
            for k in ['grid','weights','uv','fused']:cache['coarse_'+k]=frame.f_locals[k]
        elif code is ref:cache['near_plus']=arg
    return cache,log

def scoring(net,x,clip,i,t,ca,y,acc,hist,vid):
    # One target site per fine cell. The adjacent endpoint is four RGB pixels away.
    z,uv,vis,cz,cuv,cv=read_depth(net,clip,t)
    gt=torch.from_numpy(np.load(Path(clip['src'])/f'{t:03}_gt.npy')).cuda()[2::4,2::4].permute(2,0,1).float()
    pred=y[i,:,2::4,2::4]*255
    fish=(x[0][i]+1)*127.5
    with np.load(Path(clip['src'])/f'{t:03}_seg.npz') as seg:
        sem=torch.tensor(seg['semantic'][2::4,2::4],device='cuda')
        csem=torch.tensor(seg['semantic'][4::8,4::8],device='cuda')
    cw=ca['coarse_weights'][i]
    cg=ca['coarse_grid'][i].flatten(0,1)
    assert cg.shape==(16,90,160,2)
    cp=cw.argmax(0)
    cdist=(cg-cuv.repeat_interleave(4,0)).norm(dim=-1)*320
    reachable=cv.repeat_interleave(4,0)&(cdist<=2)
    domain=((csem==3)|(csem==9))&cv.any(0)&(cz<60)
    null=(1-cw.sum(0))>=cw.amax(0)
    for key,mask in [('num',domain),('null',null),('match',(~null)&reachable.gather(0,cp[None])[0]),
                     ('any',reachable.any(0)),('weight',(cw*reachable).sum(0))]:
        acc['coarse.'+key]+=(mask*domain).sum().double()
    with np.load(Path(clip['dst'])/f'{t:03}.npz') as seg:
        lead=torch.tensor(seg['target'][2::4,2::4],device='cuda')==2
    grid=ca['grid'][i]
    mass=ca['mass'][i]
    total=mass.sum(0)
    maxmass,best=mass.max(0)
    ndx=best[None]
    base=ca['uv'][i,:,0]
    selected=ca['uv'][i].gather(1,ca['pick'][i,...,None].expand(-1,-1,-1,-1,2)).squeeze(1)
    white=x[1][i,2::4,2::4]>0
    valid=vis.any(0)&(z>0)&(z<60)
    active=maxmass>1e-5
    def offset(g):return (g-uv).norm(dim=-1)*320
    def top(a):return a.gather(0,ndx)[0]
    chosen_visible=top(vis)&active
    errors=offset(grid)
    correct=chosen_visible&(top(errors)<=2)
    trusted=correct&(maxmass>.5)
    # Directly check the tensor tapped in the actual model.
    sampled=sample(ca['high'][i],grid)
    check=(sampled.to(ca['high'].dtype)*mass[:,None].to(ca['high'].dtype))
    assert (sum(check.unbind(0)).float()-ca['detail'][i].float()).abs().amax()<.001
    oracle=sample(fish,uv)
    source=strongest(oracle,best)
    native=sample(fish,grid)
    raw=strongest(native,best)
    weighted=(native*mass[:,None]).sum(0)/total.clamp_min(1e-8)
    # Evaluate raw RGB only as an offline proxy for site choice, never feed to net.
    reference=(vis.float()*(1-uv.square().sum(-1)).clamp_min(0)).argmax(0)
    projected=strongest(oracle,reference)
    shared=dx(best)==0
    same_ref=dx(reference)==0
    static=(sem==3)|(sem==9)
    wall=(sem==3)
    road=sem==1
    for name,mask in [('environment',static),('building',wall),('lead',lead),('road',road)]:
        v=mask&valid
        a=v&chosen_visible
        pre=top(offset(base))
        prior=top(offset(selected))
        post=top(errors)
        okbase=top(vis)&white
        def count(m):return (v&m).sum()
        values=dict(num=v.sum(),all=(mask&(z<60)).sum(),white=count(white),active=count(active),visible=count(chosen_visible),
          correct=count(correct),good4=count(chosen_visible&(post<=4)),good8=count(chosen_visible&(post<=8)),
          any2=count(((errors<=2)&vis&(mass>1e-5)).any(0)),trust=count(trusted),
          base2=(a&(pre<=2)).sum(),pick2=(a&(prior<=2)).sum(),post2=(a&(post<=2)).sum(),
          improved=(a&(post+.5<prior)).sum(),worse=(a&(post>prior+.5)).sum(),
          mass=(total*v).sum(),right_mass=((mass*vis*(errors<=2)).sum(0)*v).sum(),
          bestbase=count(((offset(base)<=2)&vis).any(0)&white),
          passed=count(white&~active),gate=(ca['gate'][i,0].float().sigmoid()*v).sum())
        for k,u in values.items():acc[name+'.'+k]+=u.double()
    edge=dx(gt.mean(0))
    direction=edge.sign()
    scene=both(valid&static)&(dx(sem.int())==0)
    align=scene&both(correct)&shared
    hit=scene&both(chosen_visible)&shared
    rgb={'gt':gt,'oracle':source,'raw':raw,'mixed':weighted,'out':pred,'ref':projected}
    signs={key:dx(val.mean(0))*direction for key,val in rgb.items()}
    areas={'all':scene&same_ref,'hit':hit,'aligned':align,'strict':align&both(trusted),
           'evidence':align&(signs['oracle']>15)&(signs['raw']>15),
           'lead':both(valid&lead)&same_ref,'road':both(valid&road)&same_ref}
    for px in [1,2,4,8]:
        areas['px'+str(px)]=hit&both(top(errors)<=px)
    for k,m in areas.items():
        strong=m&(edge.abs()>20)
        acc[k+'.edges']+=strong.sum().double()
        for field,sig in signs.items():
            acc[k+'.'+field]+=(sig*strong).sum().double()
        acc[k+'.retained']+=((signs['out']>10)&strong).sum().double()
    # Scale-independent edge vs flat discrimination on identical site pairs.
    features={'src':raw,'enc':strongest(sample(ca['enc'][i*4:i*4+4],grid),best),
       'low':strongest(sample(ca['low'][i*4:i*4+4],grid),best),'reduced':strongest(sampled,best),'merged':ca['detail'][i],'injected':ca['inject'][i],
       'near_plus':ca['near_plus'][i],'up4':ca['up4'][i],'rgb2':ca['rgb2'][i,:,1::2,1::2],'out':pred}
    for k,v in features.items():
        val=norm(v)
        # Compare local distances without equating the numeric scales of different layers.
        pos=align&(edge.abs()>20)&(signs['raw']>15)&(signs['oracle']>15)
        neg=align&(edge.abs()<4)&(dx(raw.mean(0)).abs()<4)&(dx(source.mean(0)).abs()<4)
        idx=((val.clamp_min(1e-9).log2()+30)*32).long().clamp(0,1535)
        for j,mask in enumerate([neg,pos]):
            hist[k][j].scatter_add_(0,idx.flatten(),mask.flatten().float())
    if vid:
        def show(p,mask):return p*mask[None]
        rgbmap=[gt,show(projected,valid),show(raw,active),pred]
        line=torch.cat(rgbmap,2)
        vid.stdin.write(pixels(line[None]).tobytes())
        if t in (30,48,70):
            from PIL import Image
            Image.fromarray(pixels(line[None])[0]).save(OUT/f'{SIZE}_{clip["name"]}_{t}.png')

@torch.inference_mode()
def run(out):
    global RIG,OUT,SIZE,CRAYS
    yy,xx=np.mgrid[4:720:8,4:1280:8]+.5
    a=math.radians(21)
    v=(yy-360)/(640/math.tan(math.radians(55)))
    CRAYS=np.stack([math.cos(a)-v*math.sin(a),(640-xx)/(640/math.tan(math.radians(55))),-math.sin(a)-v*math.cos(a)])
    OUT=out
    from collections import defaultdict
    torch.set_num_threads(2)
    for size in ('s','m'):
        SIZE=size
        net,cfg=load(size)
        RIG=cfg['rig']
        ca,log=capture(net)
        for clip in cfg['clips']:
            name=clip['name']
            if name not in CASES:continue
            hist=defaultdict(lambda:torch.zeros(2,1536,device='cuda'))
            acc=defaultdict(lambda:torch.zeros((),device='cuda',dtype=torch.double))
            history=None
            vid=write_video(out,size+'_'+name,'1280x180')
            for t in range(0,100,4):
                x=batch(clip,t,4)
                sys.setprofile(log)
                try:
                    with torch.autocast('cuda',torch.bfloat16):
                        y,_,history,_,_=net(x,history)
                finally:sys.setprofile(None)
                for i in range(4):scoring(net,x,clip,i,i+t,ca,y,acc,hist,vid)
                ca.clear()
            vid.stdin.close()
            assert vid.wait()==0
            np.savez(out/(size+'_'+name+'.npz'),**{k:v.cpu().numpy() for k,v in hist.items()})
            (out/(size+'_'+name+'.json')).write_text(json.dumps({k:v.item() for k,v in acc.items()},indent=1))
            print(size,name,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
