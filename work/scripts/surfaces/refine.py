"""Use the sealed photometric search as sparse seeds. Compile the same fisheye
projection with a separate, visibility-tolerant score for occluded surfaces."""
from pathlib import Path
here=Path(__file__).parent
original=(here/'sweep.py').read_text()
cuda_text=(here/'sweep.cu').read_text()
head=cuda_text.split('extern "C" __global__ void fit')[0]
head=head[:head.index('        float power=')]+"""
        float support=fmaxf(0.f,1.f-e/14.f);
        sum+=support*support*fminf(1.f,8.f*sqrtf(par));
        if(e<11 && par>.0064f)good++;
    }
    field[i*D+l]=good>=3 ? sum : 0.f;
}
"""
kernel=(head+(here/'consensus.cu').read_text()).encode()
init=original[:original.index('def correct(')]
assert init.count("(here/'sweep.cu').read_bytes()")==1
init=init.replace("(here/'sweep.cu').read_bytes()","kernel")
init=init.replace("lags=meta(here/'protocol.json')['lags']","lags=meta(here/'validation.json')['ages']")
exec(compile(init,'sweep_shared','exec'))
for p in (Path(__file__),here/'validation.json',here/'consensus.cu',here/'validated.py'):
    code[str(p.relative_to(ROOT))]=digest(p)
prev=root/'search'
manifest=meta(prev/'freeze.json')
assert manifest['inputs']==source.pins
assert all(digest(ROOT/k)==h for k,h in manifest['code'].items())
past=deque(maxlen=max(lags))
active[:,:7]=False;active[:,-7:]=False;active[:,:,:7]=False;active[:,:,-7:]=False
def correct(t,d,now):
    ages=[h for h in lags if h<=t]
    prior=gpu(d)
    if len(ages)<6:
        past.append(prior)
        return np.zeros_like(d)
    cams=gpu(((np.linalg.inv(poses[t])@poses[t-np.array(ages)])[:,None]@mounts).astype('f'))
    height=mounts[:,None,None,2,3]+vec[...,2]*d-ground
    result=torch.zeros_like(prior)
    pics=torch.stack([history[-k] for k in ages])
    ranges=torch.stack([past[-k] for k in ages])
    past.append(prior)
    def keys(mask):
        q=np.flatnonzero(mask).astype('i')
        return len(q),gpu(q),gpu(np.array([len(ages),FC,len(q),ground],'f'))
    alt=apply(d.copy(),prev,manifest,t,'patch')
    n,idx,opt=keys((d!=alt)&active)
    delta=torch.zeros_like(prior)
    if n:run('anchors',(n+255)//256,256,idx,gvec,rig4,cams,now,pics,ranges,prior,gpu(alt),delta,opt)
    n,idx,opt=keys(active&(d>=4)&(d<68)&(height>.22)&(height<6))
    if n:run('plane',(n+255)//256,256,idx,gvec,rig4,prior,delta,result,opt)
    # Intermittently visible layer among earlier frames, preserving ground.
    n,idx,opt=keys(active&(d>=5)&(d<46)&(np.abs(height)>.065)&(height>-.8)&(height<3.5))
    if n:
        field=torch.empty((n,192),device='cuda')
        hyp=torch.zeros((d.size,4),device='cuda')
        run('match',n,192,idx,gvec,rig4,cams,now,pics,field,opt)
        run('farfit',n,192,idx,prior,now,field,hyp,opt)
        run('farvote',(n+255)//256,256,idx,prior,now,hyp,gvec,rig4,result,opt)
    return result.cpu().numpy()
tail=original[original.index('for t in range(N):'):]
tail=tail.replace('inputs=source.pins,code=code','inputs=source.pins,parent=digest(prev/"freeze.json"),code=code')
exec(compile(tail,'sweep_freeze','exec'))
